import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm  # 👈 新增：进度条
from transformers import AutoTokenizer, CLIPImageProcessor

from model.LISA import LISAForCausalLM
from model.llava.conversation import conv_templates
from model.llava.mm_utils import tokenizer_image_token
from utils.utils import (DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IMAGE_TOKEN_INDEX)
from utils.cmcLoveDa.LoveDADatasetForEval import LoveDADatasetForEval


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="/root/autodl-tmp/LISA/weight/lisa_model_finetuned_loveDA")
    parser.add_argument("--vision-tower", default="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336")
    parser.add_argument("--data_root", default="/root/autodl-tmp/data/LoveDA/Val")
    parser.add_argument("--split", default="Urban", choices=["Urban", "Rural", "Val"])
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--conv_type", default="llava_v1")
    return parser.parse_args()


# ================== 评估指标 ==================
def binary_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """计算二值 mask 的 IoU"""
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return float(intersection / union) if union > 0 else 1.0

def binary_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """计算二值 mask 的 Dice"""
    intersection = np.logical_and(pred, target).sum()
    return float(2. * intersection / (pred.sum() + target.sum() + 1e-8))


def custom_collate_fn(batch):
    elem = batch[0]
    return {
        "image_tensor": torch.stack([elem["image_tensor"]]),
        "image_clip": torch.stack([elem["image_clip"]]),
        "prompts": [elem["prompts"]],
        "gt_masks": [elem["gt_masks"]],
        "present_classes": [elem["present_classes"]],
        "resize": [elem["resize"]],
        "original_size": [elem["original_size"]],
        "image_path": [elem["image_path"]],
    }


def main():
    args = parse_args()
    device = "cuda"

    # ====== Tokenizer & Model ======
    tokenizer = AutoTokenizer.from_pretrained(args.version, use_fast=False)
    tokenizer.pad_token = tokenizer.unk_token
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.half}[args.precision]
    model = LISAForCausalLM.from_pretrained(
        args.version,
        vision_tower=args.vision_tower,
        seg_token_idx=seg_token_idx,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    ).cuda().eval()



    vision_tower = model.get_vision_tower()

    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # >>> 插入 RS-ACA 模块（兼容 DeepSpeed + LoRA） <<<
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # from utils.rs_aca import RS_ACA
    #
    # # 获取 ViT 输出维度
    # embed_dim = vision_tower.config.hidden_size
    # model.rs_aca = RS_ACA(in_channels=embed_dim)
    # model.rs_aca.eval()  # 冻结 BN，禁用 dropout
    # # 将 rs_aca 移到正确设备（不要用 .cuda()，用 .to()）
    # model.rs_aca = model.rs_aca.to(dtype=torch_dtype, device="cuda")
    #
    # # 定义 hook：通过闭包捕获 model（此时 model 还未被 DeepSpeed 包装）
    # def make_rs_aca_hook(rs_aca_module):
    #     def hook(module, input, output):
    #         # output 是 (B, L, D) tensor
    #         return rs_aca_module(output, hw=(24, 24))
    #
    #     return hook
    #
    # # 注册 hook
    # vision_tower.register_forward_hook(make_rs_aca_hook(model.rs_aca))
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    if not hasattr(vision_tower, 'vision_tower') or vision_tower.vision_tower is None:
        vision_tower.load_model()
    vision_tower.to(device=device, dtype=torch_dtype)

    # ====== Dataset ======
    dataset = LoveDADatasetForEval(
        root=args.data_root,
        vision_tower=args.vision_tower,
        image_size=args.image_size,
        split=args.split
    )
    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=custom_collate_fn
    )

    # ====== 类别定义 ======
    class_id_to_name = {
        2: "building",
        3: "road",
        4: "water",
        5: "barren",
        6: "forest",
        7: "agriculture"
    }
    class_ids = [2, 3, 4, 5, 6, 7]
    class_names = [class_id_to_name[i] for i in class_ids]

    # 初始化全局指标
    metrics = {name: {"IoU": [], "Dice": []} for name in class_names}
    class_counts = {name: 0 for name in class_names}

    # 初始化中间统计（用于每10张图打印）
    running_iou_sum = {name: 0.0 for name in class_names}
    running_dice_sum = {name: 0.0 for name in class_names}
    running_count = {name: 0 for name in class_names}

    print(f"🚀 Starting evaluation on LoveDA {args.split} split...")
    print(f"📊 Total images: {len(dataset)}")
    print(f"🧠 Model precision: {args.precision}")
    print("-" * 60)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating", ncols=100)):
            # === 数据解包与预处理（同前）===
            image_tensor = batch["image_tensor"].to(device)
            image_clip = batch["image_clip"].to(device)
            prompts = batch["prompts"][0]
            gt_masks = batch["gt_masks"][0]
            present_classes = set(batch["present_classes"][0])
            resize = batch["resize"][0]
            original_size = batch["original_size"][0]

            def to_tuple(x):
                if torch.is_tensor(x):
                    x = x.tolist()
                return tuple(x) if isinstance(x, list) else (int(x), int(x)) if np.isscalar(x) else x

            resize = to_tuple(resize)
            original_size = to_tuple(original_size)

            if args.precision != "fp32":
                image_tensor = image_tensor.to(torch_dtype)
                image_clip = image_clip.to(torch_dtype)

            # === 生成预测 ===
            pred_masks = []
            for prompt in prompts:
                input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).to(device)
                _, pred_mask_list = model.evaluate(
                    images_clip=image_clip,
                    images=image_tensor,
                    input_ids=input_ids,
                    resize_list=[resize],
                    original_size_list=[original_size],
                    max_new_tokens=64,
                    tokenizer=tokenizer,
                )
                if pred_mask_list:
                    pred_mask = (pred_mask_list[0].detach().cpu().numpy() > 0)
                else:
                    h, w = original_size
                    pred_mask = np.zeros((h, w), dtype=bool)
                pred_masks.append(pred_mask)

            # === 评估并累积指标 ===
            for i, cls_id in enumerate(class_ids):
                cls_name = class_id_to_name[cls_id]
                if cls_id not in present_classes:
                    continue

                class_counts[cls_name] += 1
                pred = pred_masks[i]
                gt = gt_masks[i].numpy().astype(bool)

                iou = binary_iou(pred, gt)
                dice = binary_dice(pred, gt)

                # 全局累积
                metrics[cls_name]["IoU"].append(iou)
                metrics[cls_name]["Dice"].append(dice)

                # 中间累积（用于每10张打印）
                running_iou_sum[cls_name] += iou
                running_dice_sum[cls_name] += dice
                running_count[cls_name] += 1

            # === 每10张图输出中间平均指标 ===
            if (batch_idx + 1) % 10 == 0:
                print(f"\n[Intermediate Results after {batch_idx + 1} images]")
                print("-" * 50)
                valid_inter_ious = []
                for cls_name in class_names:
                    cnt = running_count[cls_name]
                    if cnt > 0:
                        avg_iou = running_iou_sum[cls_name] / cnt
                        avg_dice = running_dice_sum[cls_name] / cnt
                        valid_inter_ious.append(avg_iou)
                        print(f"{cls_name:>12}: IoU={avg_iou:.4f}, Dice={avg_dice:.4f} (n={cnt})")
                    else:
                        print(f"{cls_name:>12}: No samples yet")

                if valid_inter_ious:
                    print(f"{'Mean IoU':>12}: {np.mean(valid_inter_ious):.4f}")
                print("-" * 50)

    # ====== 最终结果 ======
    print("\n" + "=" * 70)
    print(f"✅ FINAL Evaluation Results: LoveDA {args.split}")
    print("=" * 70)
    print(f"{'Class':<12} | {'Count':>6} | {'IoU':>8} | {'Dice':>8}")
    print("-" * 70)

    valid_ious = []
    for cls_name in class_names:
        count = class_counts[cls_name]
        if count == 0:
            print(f"{cls_name:<12} | {'N/A':>6} | {'N/A':>8} | {'N/A':>8}")
            continue
        iou_mean = np.mean(metrics[cls_name]["IoU"])
        dice_mean = np.mean(metrics[cls_name]["Dice"])
        valid_ious.append(iou_mean)
        print(f"{cls_name:<12} | {count:>6} | {iou_mean:>8.4f} | {dice_mean:>8.4f}")

    if valid_ious:
        miou = np.mean(valid_ious)
        print("-" * 70)
        print(f"{'Mean IoU':<12} | {len(valid_ious):>6} | {miou:>8.4f} | {'-':>8}")
    else:
        print("⚠️  No valid classes found!")

    print("\n💡 Note: Only classes present in images are evaluated.")


if __name__ == "__main__":
    main()