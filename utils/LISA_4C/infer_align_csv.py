"""
LISA 系列模型 测试集推理 + 对齐 CSV 生成（对比实验用）
=====================================================

用同一个脚本跑 「LISA 最基础模型 (LISAbaseline4ch)」 和 「LISA_4C」 两个
checkpoint，输出**格式一致**的预测掩码 + CSV 映射表，便于直接对比。

CSV 列尽量对齐参考脚本 align_predictions.py：
    tif_filename   预测掩码文件名（扁平 .tif）
    image_path     原图路径
    image_name     原图文件名
    instruction    分割指令（从 conversations 人类提问提取）
    answer         ★模型推理生成的回答（含 [SEG] token），不是 GT
    id             数据 ID（取样本在 JSON 中的索引）
    mask_id        该回答中第几个 [SEG] / mask
    split_name     JSON 文件名（去掉 .json）

用法：
    cd /root/autodl-tmp/LISA_4C_Adapter/utils/LISA_4C

    # 1) baseline 4ch
    python infer_align_csv.py \
        --model_type baseline_4ch \
        --ckpt_path /root/autodl-tmp/runs/lisa-baseline-4ch/ckpt_model/global_stepXXXX/mp_rank_00_model_states.pt \
        --test_json /root/autodl-tmp/data/SegImage_Output/test.json \
        --test_base_dir /root/autodl-tmp/data/SegImage_Output/ \
        --out_dir /root/autodl-tmp/compare_results \
        --model_name LISA-Baseline-4CH

    # 2) LISA_4C
    python infer_align_csv.py \
        --model_type lisa_4c \
        --ckpt_path /root/autodl-tmp/runs/abl-full-spca/ckpt_model/global_stepXXXX/mp_rank_00_model_states.pt \
        --test_json /root/autodl-tmp/data/SegImage_Output/test.json \
        --test_base_dir /root/autodl-tmp/data/SegImage_Output/ \
        --out_dir /root/autodl-tmp/compare_results \
        --model_name Spectral-LISA

Author: LISA_4C Project
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import transformers
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

# ── 路径设置 ────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from Npy4CJsonDataset import JsonPotsdamReasoningDataset
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN


# ── 模型类型注册 ────────────────────────────────────────
# model_type -> (模块路径, 类名, sam_in_channels(None=不传), 是否有 SPCA, SAM 实际输入通道数)
MODEL_REGISTRY = {
    "baseline_3ch": {
        "module": "model.LISA",
        "class": "LISAForCausalLM",
        "sam_in_channels": None,   # 原版 3ch LISA，SAM 用标准 3 通道
        "has_spca": False,
        "sam_channels": 3,
    },
    "baseline_4ch": {
        "module": "model.LISAbaseline4ch",
        "class": "LISAForCausalLM",
        "sam_in_channels": None,   # baseline 在 initialize_lisa_modules 内部自行扩展 4ch
        "has_spca": False,
        "sam_channels": 4,
    },
    "lisa_4c": {
        "module": "model.LISA_4C",
        "class": "LISAForCausalLM",
        "sam_in_channels": 4,
        "has_spca": True,
        "sam_channels": 4,
    },
}


def build_tokenizer(base_version, model_max_length=512):
    tok = transformers.AutoTokenizer.from_pretrained(
        base_version,
        cache_dir=None,
        model_max_length=model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tok.pad_token = tok.unk_token
    tok.add_tokens("[SEG]")
    tok.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
    return tok


def load_model(model_type, base_version, vision_tower, sam_weight, ckpt_path, tokenizer, device="cuda"):
    """加载指定类型的 LISA 模型并载入 checkpoint。"""
    cfg = MODEL_REGISTRY[model_type]
    print(f"=> 加载基础模型: {base_version}  (type={model_type}, class={cfg['module']}.{cfg['class']})")

    # 动态导入对应模型类
    import importlib
    mod = importlib.import_module(cfg["module"])
    LISAForCausalLM = getattr(mod, cfg["class"])

    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    model_args = dict(
        train_mask_decoder=True,
        out_dim=256,
        seg_token_idx=seg_token_idx,
        vision_pretrained=sam_weight,
        vision_tower=vision_tower,
        use_mm_start_end=True,
    )
    if cfg["sam_in_channels"] is not None:
        model_args["sam_in_channels"] = cfg["sam_in_channels"]

    model = LISAForCausalLM.from_pretrained(
        base_version,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        **model_args,
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.get_model().initialize_vision_modules(model.get_model().config)
    model.get_model().initialize_lisa_modules(model.get_model().config)

    # LoRA（与训练时一致）
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.resize_token_embeddings(len(tokenizer))

    # ── 加载 checkpoint ──────────────────────────────────
    print(f"=> 加载 checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "module" in state:
        state = state["module"]
    if isinstance(state, dict) and "model" in state and not any(
        k.startswith(("base_model", "model.")) for k in state.keys()
    ):
        state = state["model"]

    # ── 自动对齐 PEFT 包装前缀 ──────────────────────────
    # 用一个两种模型都存在的 key 做探针：text_hidden_fcs.0.0.weight
    model_keys = set(model.state_dict().keys())
    ckpt_keys = list(state.keys())
    probe_substr = "text_hidden_fcs.0.0.weight"
    model_probe = [k for k in model_keys if probe_substr in k]
    ckpt_probe = [k for k in ckpt_keys if probe_substr in k]

    if model_probe and ckpt_probe and model_probe[0] != ckpt_probe[0]:
        m_key, c_key = model_probe[0], ckpt_probe[0]
        if m_key.endswith(c_key):
            prefix = m_key[: -len(c_key)]
            print(f"   ⚠ 前缀不一致 → 给所有 ckpt key 加前缀: '{prefix}'")
            state = {prefix + k: v for k, v in state.items()}
        elif c_key.endswith(m_key):
            prefix = c_key[: -len(m_key)]
            print(f"   ⚠ 前缀不一致 → 从所有 ckpt key 去除前缀: '{prefix}'")
            state = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"   load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")

    # ── 仅 LISA_4C 验证 SPCA 是否正确加载 ────────────────
    if cfg["has_spca"]:
        try:
            base_model = model.base_model.model
            spca = base_model.model.visual_model.image_encoder.side_network.spectral_attn
            w0 = spca.mlp[0].weight.detach().float().cpu()
            print(f"   ★ SPCA mlp[0] weight abs.mean={w0.abs().mean().item():.5f}  std={w0.std().item():.5f}")
            if w0.abs().mean().item() < 1e-3:
                print(f"   ⚠ WARNING: SPCA 权重接近零，checkpoint 可能加载不完整！")
        except Exception as e:
            print(f"   ⚠ 无法验证 SPCA 权重: {e}")

    model = model.to(device).bfloat16().eval()
    print(f"   ✅ 模型加载完成，参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    return model


def prepare_inference_input(item, tokenizer, sam_channels=4):
    conversations_raw = item[3][0]
    replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    conv_text = conversations_raw.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
    conv = conversation_lib.default_conversation.copy()
    parts = conv_text.split(conv.roles[1] + ": ")
    prompt = parts[0] + conv.roles[1] + ": "

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()
    # 3ch 模型只取前 3 通道（与 train_base_lisa.py 的 images[:3,:,:] 对齐）
    sam_tensor = item[1][:sam_channels]
    images = sam_tensor.unsqueeze(0).bfloat16().cuda()
    images_clip = item[2].unsqueeze(0).bfloat16().cuda()
    resize_list = [item[6]]
    original_size_list = [item[5].shape]

    return images, images_clip, input_ids, resize_list, original_size_list, prompt


@torch.no_grad()
def run_inference(model, item, tokenizer, sam_channels=4):
    """
    对单张图片执行推理。
    返回:
        answer_text: 模型生成的回答文本（含 [SEG]），已清理特殊 token
        pred_masks_np: list[np.ndarray], 每个 [H, W] float, 已 sigmoid; 若无 [SEG] 返回 []
    """
    images, images_clip, input_ids, resize_list, orig_size_list, prompt = \
        prepare_inference_input(item, tokenizer, sam_channels=sam_channels)

    output_ids, pred_masks = model.evaluate(
        images_clip=images_clip,
        images=images,
        input_ids=input_ids,
        resize_list=resize_list,
        original_size_list=orig_size_list,
        max_new_tokens=32,
        tokenizer=tokenizer,
    )

    # ── 解码生成回答（只取生成部分，去掉 prompt） ─────────
    gen_ids = output_ids[0, input_ids.shape[1]:]
    # skip_special_tokens=True 会去掉 <image>/<im_start>/<im_end>，但保留 [SEG]（普通 token）
    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    # ── 整理预测 mask ────────────────────────────────────
    pred_masks_np = []
    if pred_masks and len(pred_masks) > 0:
        m = pred_masks[0].float().cpu().numpy()  # [N, H, W] 或 [H, W]
        if m.ndim == 2:
            m = m[None]
        for i in range(m.shape[0]):
            pred_masks_np.append(m[i])

    return answer_text, pred_masks_np


def extract_rgb(item):
    """从 SAM tensor 反归一化出 RGB（用于把预测 mask resize 到一致尺寸并存 .tif）。"""
    sam_mean = torch.tensor([0.485, 0.456, 0.406, 0.449]).view(4, 1, 1)
    sam_std = torch.tensor([0.229, 0.224, 0.225, 0.226]).view(4, 1, 1)
    img = item[1].float().cpu() * sam_std + sam_mean
    img = img.clamp(0, 1)
    rgb = (img[:3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return rgb


def extract_instruction(item):
    """从 conversations 中提取人类提问作为 instruction。"""
    conv_raw = item[3][0]
    instruction = ""
    if "USER:" in conv_raw:
        try:
            instruction = conv_raw.split("USER: ")[1].split("\nASSISTANT")[0]
        except IndexError:
            instruction = ""
    instruction = instruction.replace("<image>\n", "").replace("<image>", "").strip()
    return instruction


def save_tif(mask_uint8, path):
    """保存单通道二值掩码为 .tif（0/255）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # cv2 支持单通道 .tif 写入
    cv2.imwrite(path, mask_uint8)


RED = (255, 0, 0)  # 统一红色掩模（与 spectral_LISA 一致）


def create_overlay(rgb, mask, color=RED, alpha=0.55):
    """
    将二值 mask 半透明叠加到 RGB 原图上（spectral_LISA 风格）。

    Args:
        rgb:  RGB 原图 [H, W, 3] uint8
        mask: 二值 mask [H, W] (0/1 或 0/255)
        color: 叠加颜色 (R, G, B)
        alpha: 透明度，0=透明, 1=不透明
    """
    base = rgb.copy()
    if mask is None:
        return base
    mask_b = (mask > 0).astype(np.uint8)
    if mask_b.shape != base.shape[:2]:
        mask_b = cv2.resize(mask_b, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
    if mask_b.sum() == 0:
        return base
    overlay = base.copy()
    overlay[mask_b == 1] = color
    blended = (alpha * overlay + (1 - alpha) * base).astype(np.uint8)
    return blended


def save_overlay_png(rgb, mask, path, color=RED, alpha=0.55):
    """保存一张半透明叠加图（RGB→BGR 给 cv2）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vis = create_overlay(rgb, mask, color=color, alpha=alpha)
    cv2.imwrite(path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def extract_gt_mask(item, target_shape):
    """从 dataset item 取当前类别的二值 GT mask，resize 到 target_shape (H, W)。"""
    gt = (item[4][0].numpy() > 0.5).astype(np.uint8)
    if gt.shape != target_shape:
        gt = cv2.resize(gt, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return gt


def main():
    parser = argparse.ArgumentParser(description="LISA 系列测试集推理 + 对齐 CSV 生成")
    parser.add_argument("--model_type", required=True, choices=list(MODEL_REGISTRY.keys()),
                        help="模型类型: baseline_4ch (LISAbaseline4ch) 或 lisa_4c (LISA_4C)")
    parser.add_argument("--base_version", default="/root/autodl-tmp/LISA/weight/LISA-7B-v1")
    parser.add_argument("--vision_tower", default="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336")
    parser.add_argument("--sam_weight", default="/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth")
    parser.add_argument("--ckpt_path", required=True,
                        help="训练好的 checkpoint (mp_rank_00_model_states.pt 或 pytorch_model.bin)")

    parser.add_argument("--test_json", required=True, help="测试集 JSON 路径")
    parser.add_argument("--test_base_dir", required=True, help="测试集图片根目录")

    parser.add_argument("--out_dir", default="/root/autodl-tmp/compare_results", help="输出根目录")
    parser.add_argument("--model_name", default=None,
                        help="模型名称，用于输出子目录；默认用 model_type")

    parser.add_argument("--target_classes", default="",
                        help="只推理指定类别（逗号分隔），留空=全部样本")
    parser.add_argument("--max_samples", default=0, type=int,
                        help="最多推理多少条样本（0=全部），调试用")

    # ── 可视化选项 ──
    parser.add_argument("--save_overlay", action="store_true", default=True,
                        help="保存预测掩膜半透明叠加图（红色，spectral_LISA 风格）")
    parser.add_argument("--save_gt_overlay", action="store_true", default=True,
                        help="保存 GT 掩膜半透明叠加图（绿色）")
    parser.add_argument("--save_comparison", action="store_true", default=False,
                        help="保存 GT vs Pred 左右对比图（含 IoU）")
    parser.add_argument("--overlay_alpha", default=0.55, type=float,
                        help="叠加透明度 0~1")

    args = parser.parse_args()
    if args.model_name is None:
        args.model_name = args.model_type

    target_classes = [c.strip().lower() for c in args.target_classes.split(",") if c.strip()]
    split_name = os.path.splitext(os.path.basename(args.test_json))[0]

    # ── 输出目录 ──────────────────────────────────────────
    out_root = os.path.join(args.out_dir, args.model_name)
    predictions_dir = os.path.join(out_root, "predictions")
    metrics_dir = os.path.join(out_root, "metrics")
    overlay_dir = os.path.join(out_root, "overlay")
    comparison_dir = os.path.join(out_root, "comparison")
    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    if args.save_overlay or args.save_gt_overlay:
        os.makedirs(overlay_dir, exist_ok=True)
    if args.save_comparison:
        os.makedirs(comparison_dir, exist_ok=True)

    print("=" * 70)
    print(f"  LISA 对比推理  model_type={args.model_type}  name={args.model_name}")
    print(f"  Checkpoint: {args.ckpt_path}")
    print(f"  Test JSON:  {args.test_json}")
    print(f"  Base Dir:   {args.test_base_dir}")
    print(f"  Output:     {out_root}")
    print(f"  Split:      {split_name}")
    print("=" * 70)

    # ── 1. 初始化 ─────────────────────────────────────────
    tokenizer = build_tokenizer(args.base_version)
    model = load_model(
        args.model_type, args.base_version, args.vision_tower, args.sam_weight,
        args.ckpt_path, tokenizer,
    )
    sam_channels = MODEL_REGISTRY[args.model_type]["sam_channels"]

    # ── 2. 加载测试集 ─────────────────────────────────────
    print(f"\n=> 加载测试集: {args.test_json}")
    test_dataset = JsonPotsdamReasoningDataset(
        json_path=args.test_json,
        base_dir=args.test_base_dir,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        image_size=1024,
        clip_image_size=336,
        rgb_indices=[0, 1, 2],
    )
    print(f"   测试集大小: {len(test_dataset)} 样本")

    # ── 3. 推理循环 ───────────────────────────────────────
    csv_rows = []
    n_empty_mask = 0
    n_total = 0

    indices = range(len(test_dataset))
    if args.max_samples > 0:
        indices = list(indices)[:args.max_samples]

    pbar = tqdm(indices, desc="Inference", unit="sample")
    for data_id in pbar:
        item = test_dataset[data_id]
        img_path = item[0]
        img_stem = os.path.splitext(os.path.basename(img_path))[0]
        img_name = os.path.basename(img_path)

        # 类别（用于过滤）
        cls_name = str(item[7][0] if isinstance(item[7], list) else item[7]).lower()
        if target_classes:
            conv = item[3][0].lower()
            if cls_name not in target_classes or cls_name not in conv:
                continue

        instruction = extract_instruction(item)
        rgb = extract_rgb(item)  # 用于把 mask resize 到统一尺寸

        torch.cuda.empty_cache()
        answer_text, pred_masks_np = run_inference(model, item, tokenizer, sam_channels=sam_channels)

        mask_num = answer_text.count("[SEG]")
        n_total += 1
        if mask_num == 0:
            n_empty_mask += 1

        # GT mask（仅可视化时需要）
        gt_mask = None
        if args.save_gt_overlay or args.save_comparison:
            gt_mask = extract_gt_mask(item, rgb.shape[:2])

        # 一条 CSV 行 / 一个 mask；模型未出 [SEG] 时也存一张全零掩码 + 一行
        n_rows = max(mask_num, 1)
        for mask_id in range(n_rows):
            if mask_id < len(pred_masks_np):
                m = pred_masks_np[mask_id]
                if m.shape != rgb.shape[:2]:
                    m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask_uint8 = (m > 0.5).astype(np.uint8) * 255
                pred_bin = (m > 0.5).astype(np.uint8)
            else:
                mask_uint8 = np.zeros(rgb.shape[:2], dtype=np.uint8)
                pred_bin = np.zeros(rgb.shape[:2], dtype=np.uint8)

            tif_name = f"{img_stem}_{data_id}_{split_name}_{mask_id}.tif"
            save_tif(mask_uint8, os.path.join(predictions_dir, tif_name))

            # ★ overlap 可视化（统一红色半透明叠加，spectral_LISA 风格）
            stem = f"{img_stem}_{data_id}_{split_name}_{mask_id}"
            if args.save_overlay:
                save_overlay_png(rgb, pred_bin,
                                 os.path.join(overlay_dir, f"{stem}_pred.png"),
                                 color=RED, alpha=args.overlay_alpha)
            if args.save_gt_overlay and gt_mask is not None:
                save_overlay_png(rgb, gt_mask,
                                 os.path.join(overlay_dir, f"{stem}_gt.png"),
                                 color=RED, alpha=args.overlay_alpha)
            if args.save_comparison and gt_mask is not None:
                tp = int(np.logical_and(pred_bin, gt_mask).sum())
                fp = int(np.logical_and(pred_bin, np.logical_not(gt_mask)).sum())
                fn = int(np.logical_and(np.logical_not(pred_bin), gt_mask).sum())
                iou = tp / (tp + fp + fn + 1e-6)
                pred_vis = create_overlay(rgb, pred_bin, RED, args.overlay_alpha)
                gt_vis = create_overlay(rgb, gt_mask, RED, args.overlay_alpha)
                sep = np.ones((rgb.shape[0], 4, 3), dtype=np.uint8) * 255
                cmp = np.concatenate([gt_vis, sep, pred_vis], axis=1)
                cmp_path = os.path.join(comparison_dir, f"{stem}_cmp_iou{iou:.3f}.png")
                cv2.imwrite(cmp_path, cv2.cvtColor(cmp, cv2.COLOR_RGB2BGR))

            csv_rows.append({
                "tif_filename": tif_name,
                "image_path": img_path,
                "image_name": img_name,
                "instruction": instruction,
                "answer": answer_text,
                "id": data_id,
                "mask_id": mask_id,
                "split_name": split_name,
            })

        pbar.set_postfix({"segs": mask_num, "ans": answer_text[:20]})

    pbar.close()

    # ── 4. 写 CSV ─────────────────────────────────────────
    csv_path = os.path.join(metrics_dir, "predictions_mapping.csv")
    fieldnames = ["tif_filename", "image_path", "image_name", "instruction",
                  "answer", "id", "mask_id", "split_name"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + "=" * 70)
    print(f"  ✅ CSV 已保存: {csv_path}  ({len(csv_rows)} 行)")
    print(f"  📁 预测 .tif:  {predictions_dir}/")
    if args.save_overlay or args.save_gt_overlay:
        print(f"  🖼  叠加图:    {overlay_dir}/  (按类别上色)")
    if args.save_comparison:
        print(f"  🖼  对比图:    {comparison_dir}/  (左GT 右Pred, 含IoU)")
    print(f"  📊 样本数: {n_total}  |  未生成 [SEG] 的样本: {n_empty_mask}")
    print("=" * 70)


if __name__ == "__main__":
    main()
