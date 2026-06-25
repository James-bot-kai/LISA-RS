"""
固定样本推理脚本
================
用法：每训练完一个模型，用它对同一批手动指定的样本跑推理，把 mask 存到磁盘。
全部模型跑完后，再用 compose_vis.py 拼图。

示例：
    python infer_fixed_samples.py \
        --model_cls   model.LISA_4C.LISAForCausalLM \
        --ckpt        /root/autodl-tmp/runs/abl-full/ckpt_model/global_step20000/pytorch_model.bin \
        --model_name  "Spectral-LISA" \
        --sample_ids  42,117,305,812,1024,2048 \
        --n_channels  4 \
        --out_dir     /root/autodl-tmp/vis_cache

支持的 model_cls（与 model/ 目录对应）：
    model.LISA.LISAForCausalLM                      ← Baseline RGB (n_channels=3)
    model.LISA_4C_abl_ssn.LISAForCausalLMSSNOnly    ← +SSN
    model.LISA_4C_abl_spca.LISAForCausalLMSPCA      ← +SPCA
    model.LISA_4C_abl_mssb.LISAForCausalLMMSSB      ← +MSSB
    model.LISA_4C_abl_zgfm.LISAForCausalLMZGFM      ← +ZGFM
    model.LISA_4C.LISAForCausalLM                   ← Full Spectral-LISA

输出目录结构：
    <out_dir>/
        _inputs/                  ← RGB / NIR / GT（只在第一次运行时写入）
            42_rgb.npy
            42_nir.npy
            42_gt.npy
            ...
        Spectral-LISA/            ← 每个 model_name 一个子目录
            42_mask.npy           ← 二值 mask uint8
            42_preview.png        ← RGB + mask 叠加预览图（方便人工核查）
            ...
"""

import argparse
import importlib
import os
import sys

import cv2
import numpy as np
import torch
import transformers
from peft import LoraConfig, get_peft_model

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))   # 项目根目录（含 model/ 包）
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Npy4CJsonDataset import JsonPotsdamReasoningDataset
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN

# ──────────────────────────────────────────────────────────
# 路径配置（按实际修改）
# ──────────────────────────────────────────────────────────
BASE_VERSION  = "/root/autodl-tmp/LISA/weight/LISA-7B-v1"
SAM_WEIGHT    = "/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth"
VISION_TOWER  = "/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336"
VAL_JSON      = "/root/autodl-tmp/data/SegImage_Output/step2_dataset_qwen_single_turn.json"
VAL_BASE_DIR  = "/root/autodl-tmp/data/SegImage_Output/"
# ──────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_cls",   required=True,
                   help="点分路径，如 model.LISA_4C.LISAForCausalLM")
    p.add_argument("--ckpt",        required=True,
                   help="pytorch_model.bin 完整路径")
    p.add_argument("--model_name",  required=True,
                   help="模型显示名（用作子目录名），如 'Spectral-LISA'")
    p.add_argument("--sample_ids",  required=True,
                   help="英文逗号分隔的样本 index，如 42,117,305")
    p.add_argument("--n_channels",  type=int, default=4, choices=[3, 4],
                   help="SAM 输入通道数：Baseline=3，其余=4")
    p.add_argument("--out_dir",     default="/root/autodl-tmp/vis_cache")
    return p.parse_args()


# ──────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────

def build_tokenizer():
    tok = transformers.AutoTokenizer.from_pretrained(
        BASE_VERSION, model_max_length=512,
        padding_side="right", use_fast=False,
    )
    tok.pad_token = tok.unk_token
    tok.add_tokens("[SEG]")
    tok.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
    return tok


def load_model(model_cls_path, ckpt_path, tokenizer, n_channels):
    module_path, cls_name = model_cls_path.rsplit(".", 1)
    model_cls = getattr(importlib.import_module(module_path), cls_name)

    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    model_args = dict(
        train_mask_decoder=True, out_dim=256,
        seg_token_idx=seg_token_idx,
        vision_pretrained=SAM_WEIGHT,
        vision_tower=VISION_TOWER,
        use_mm_start_end=True,
        sam_in_channels=n_channels,
    )
    model = model_cls.from_pretrained(
        BASE_VERSION, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, **model_args,
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.get_model().initialize_vision_modules(model.get_model().config)
    model.get_model().initialize_lisa_modules(model.get_model().config)

    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.resize_token_embeddings(len(tokenizer))

    state = torch.load(ckpt_path, map_location="cpu")
    if "module" in state:
        state = state["module"]
    model.load_state_dict(state, strict=False)
    return model.cuda().bfloat16().eval()


def prep_and_predict(model, item, tokenizer, n_channels):
    """返回二值 mask [H, W] uint8，失败返回 None。"""
    conversations_raw = item[3][0]
    replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    conv_text = conversations_raw.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
    conv  = conversation_lib.default_conversation.copy()
    parts = conv_text.split(conv.roles[1] + ": ")
    prompt = parts[0] + conv.roles[1] + ": "

    input_ids = tokenizer_image_token(
        prompt, tokenizer, return_tensors="pt"
    ).unsqueeze(0).cuda()

    img_4ch = item[1].unsqueeze(0).bfloat16().cuda()
    images  = img_4ch[:, :3, :, :] if n_channels == 3 else img_4ch
    images_clip = item[2].unsqueeze(0).bfloat16().cuda()

    with torch.no_grad():
        _, pred_masks = model.evaluate(
            images_clip=images_clip,
            images=images,
            input_ids=input_ids,
            resize_list=[item[6]],
            original_size_list=[item[5].shape],
            max_new_tokens=32,
            tokenizer=tokenizer,
            vis_save_path=None,
        )

    if pred_masks and len(pred_masks) > 0:
        m = pred_masks[0].float().cpu().numpy()
        return ((m[0] if m.ndim == 3 else m) > 0.5).astype(np.uint8)
    return None


def save_input_cache(item, idx, inputs_dir):
    """保存 RGB / NIR / GT（幂等：已存在则跳过）。"""
    rgb_p = os.path.join(inputs_dir, f"{idx}_rgb.npy")
    nir_p = os.path.join(inputs_dir, f"{idx}_nir.npy")
    gt_p  = os.path.join(inputs_dir, f"{idx}_gt.npy")

    if os.path.exists(rgb_p) and os.path.exists(nir_p) and os.path.exists(gt_p):
        return  # 已缓存

    img = item[1].float().cpu()

    def _norm(t):
        mn, mx = t.min(), t.max()
        return ((t - mn) / (mx - mn + 1e-8)).numpy()

    rgb = np.transpose(_norm(img[:3]), (1, 2, 0)).astype(np.float32)
    nir = _norm(img[3]).astype(np.float32)
    gt  = (item[4][0].numpy() > 0.5).astype(np.uint8)

    np.save(rgb_p, rgb)
    np.save(nir_p, nir)
    np.save(gt_p,  gt)


def save_preview(rgb, mask, save_path):
    """保存 RGB + mask 叠加预览图，方便人工核查。"""
    rgb_uint8 = (rgb * 255).astype(np.uint8)
    overlay   = rgb_uint8.copy()
    overlay[mask == 1] = [255, 80, 0]          # 橙色高亮前景
    blended   = (0.5 * overlay + 0.5 * rgb_uint8).astype(np.uint8)
    cv2.imwrite(save_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))


# ──────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────

def main():
    args = parse_args()

    sample_ids = [int(x.strip()) for x in args.sample_ids.split(",")]
    model_slug = args.model_name.replace(" ", "_").replace("/", "-")

    inputs_dir = os.path.join(args.out_dir, "_inputs")
    model_dir  = os.path.join(args.out_dir, model_slug)
    os.makedirs(inputs_dir, exist_ok=True)
    os.makedirs(model_dir,  exist_ok=True)

    print(f"\n模型  : {args.model_name}")
    print(f"Ckpt  : {args.ckpt}")
    print(f"样本  : {sample_ids}")
    print(f"输出  : {model_dir}\n")

    # ── 1. 加载 tokenizer & dataset ──────────────────────────
    print("=> 加载 Tokenizer ...")
    tokenizer = build_tokenizer()

    print("=> 加载 Dataset ...")
    dataset = JsonPotsdamReasoningDataset(
        json_path=VAL_JSON, base_dir=VAL_BASE_DIR,
        tokenizer=tokenizer, vision_tower=VISION_TOWER,
        image_size=1024, clip_image_size=336, rgb_indices=[0, 1, 2],
    )
    print(f"   验证集大小: {len(dataset)} 样本")

    # 检查所有 ID 是否合法
    invalid = [i for i in sample_ids if i >= len(dataset)]
    if invalid:
        print(f"[ERROR] 超出范围的 sample_id: {invalid}（数据集共 {len(dataset)} 条）")
        sys.exit(1)

    # ── 2. 缓存输入（RGB/NIR/GT）──────────────────────────────
    print("=> 缓存输入图像 ...")
    for idx in sample_ids:
        save_input_cache(dataset[idx], idx, inputs_dir)
        # 同时打印每张图对应的类别，方便确认选样是否合理
        item = dataset[idx]
        cls = item[8][0] if isinstance(item[8], list) else item[8]
        print(f"   idx={idx:5d}  类别={cls}")

    # ── 3. 加载模型 ───────────────────────────────────────────
    print(f"\n=> 加载模型 ({args.model_cls}) ...")
    model = load_model(args.model_cls, args.ckpt, tokenizer, args.n_channels)

    # ── 4. 推理 ───────────────────────────────────────────────
    print("\n=> 开始推理 ...")
    success, fail = 0, 0

    for idx in sample_ids:
        mask_path    = os.path.join(model_dir, f"{idx}_mask.npy")
        preview_path = os.path.join(model_dir, f"{idx}_preview.png")

        item = dataset[idx]
        mask = prep_and_predict(model, item, tokenizer, args.n_channels)

        if mask is not None:
            np.save(mask_path, mask)
            # 生成预览图
            rgb = np.load(os.path.join(inputs_dir, f"{idx}_rgb.npy"))
            save_preview(rgb, mask, preview_path)
            print(f"   idx={idx:5d}  ✓  saved")
            success += 1
        else:
            # 写入空白占位，compose 阶段不会报错
            np.save(mask_path, np.zeros((1024, 1024), dtype=np.uint8))
            print(f"   idx={idx:5d}  ✗  inference failed, saved blank mask")
            fail += 1

    del model
    torch.cuda.empty_cache()

    print(f"\n{'='*50}")
    print(f"完成！成功 {success} 张 / 失败 {fail} 张")
    print(f"mask 保存在: {model_dir}")
    print(f"预览图保存在: {model_dir}  (*_preview.png)")
    print(f"{'='*50}")
    print("\n现在可以安全删除该模型的 checkpoint。")
    print("全部模型跑完后，运行 compose_vis.py 拼图。\n")


if __name__ == "__main__":
    main()
