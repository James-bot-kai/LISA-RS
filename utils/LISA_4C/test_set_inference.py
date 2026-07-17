"""
LISA_4C 测试集推理 + 高质量分割可视化脚本
==========================================

专为论文对比实验设计，功能包括：

1. 加载最佳 checkpoint（SPCA 高 LR 版本）
2. 读取测试集 JSON，逐张推理
3. 生成半透明叠加图（Overlay Style）：预测 mask 叠加到 RGB 原图上
4. 计算完整指标：mIoU / mAcc / mF1 / per-class IoU
5. 按类别组织输出目录，方便论文选图

用法：
    cd /root/autodl-tmp/LISA_4C_Adapter/utils/LISA_4C
    python test_set_inference.py \
        --test_json /root/autodl-tmp/data/SegImage_Output/test.json \
        --test_base_dir /root/autodl-tmp/data/SegImage_Output/ \
        --ckpt_path /root/autodl-tmp/runs/xxx/ckpt_model/global_stepxxx/mp_rank_00_model_states.pt \
        --out_dir /root/autodl-tmp/test_results \
        --target_classes "tree,building,low vegetation,impervious surface,car"

Author: LISA_4C Project
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

# ── 路径设置 ────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from Npy4CJsonDataset import JsonPotsdamReasoningDataset
from model.LISA_4C import LISAForCausalLM
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN

# Potsdam 类别映射
POTSDAM_CLASSES = {
    'impervious surface': 0,
    'building': 1,
    'low vegetation': 2,
    'tree': 3,
    'car': 4,
    'background': 5,
}
CLASS_NAMES = {v: k for k, v in POTSDAM_CLASSES.items()}

# 可视化颜色（BGR 格式，用于 OpenCV）
CLASS_COLORS_BGR = {
    'impervious surface': (128, 128, 128),   # 灰色
    'building': (0, 0, 255),                 # 红色
    'low vegetation': (0, 255, 255),         # 青色
    'tree': (0, 255, 0),                     # 绿色
    'car': (255, 0, 0),                      # 蓝色
    'background': (0, 0, 0),                 # 黑色
}


def build_tokenizer(base_version, model_max_length=512):
    """初始化 tokenizer 并注册特殊 token"""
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


def load_model(base_version, vision_tower, sam_weight, ckpt_path, tokenizer, device="cuda"):
    """
    加载 LISA_4C 模型并载入训练好的 checkpoint。

    兼容：
    - DeepSpeed 原生 mp_rank_00_model_states.pt（推荐）
    - 标准 pytorch_model.bin
    """
    print(f"=> 加载基础模型: {base_version}")
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    model_args = dict(
        train_mask_decoder=True,
        out_dim=256,
        seg_token_idx=seg_token_idx,
        vision_pretrained=sam_weight,
        vision_tower=vision_tower,
        use_mm_start_end=True,
        sam_in_channels=4,
    )

    model = LISAForCausalLM.from_pretrained(
        base_version,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        **model_args,
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    # 初始化视觉模块和 LISA 侧调谐模块
    model.get_model().initialize_vision_modules(model.get_model().config)
    model.get_model().initialize_lisa_modules(model.get_model().config)

    # LoRA 配置（与训练时一致）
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

    # DeepSpeed mp_rank_00_model_states.pt 通常有 'module' 键
    if isinstance(state, dict) and "module" in state:
        state = state["module"]
    if isinstance(state, dict) and "model" in state and not any(
        k.startswith(("base_model", "model.")) for k in state.keys()
    ):
        state = state["model"]

    # ── 自动对齐 PEFT 包装前缀 ──────────────────────────
    model_keys = set(model.state_dict().keys())
    ckpt_keys = list(state.keys())

    # 用 SPCA 探针 key 检测前缀差异
    probe_substr = "side_network.spectral_attn.mlp.0.weight"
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

    # ── 验证 SPCA 是否被正确加载 ─────────────────────────
    try:
        # 通过 PEFT 包装拿到 image_encoder
        base_model = model.base_model.model
        spca = base_model.model.visual_model.image_encoder.side_network.spectral_attn
        w0 = spca.mlp[0].weight.detach().float().cpu()
        b0 = spca.mlp[0].bias.detach().float().cpu()
        print(f"   ★ SPCA mlp[0] weight abs.mean={w0.abs().mean().item():.5f}  std={w0.std().item():.5f}")
        print(f"   ★ SPCA mlp[0] bias   abs.mean={b0.abs().mean().item():.5f}")
        if w0.abs().mean().item() < 1e-3:
            print(f"   ⚠ WARNING: SPCA 权重接近零，checkpoint 可能加载不完整！")
    except Exception as e:
        print(f"   ⚠ 无法验证 SPCA 权重: {e}")

    model = model.to(device).bfloat16().eval()
    print(f"   ✅ 模型加载完成，参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    return model


def prepare_inference_input(item, tokenizer):
    """
    将 dataset __getitem__ 的输出组装为推理输入。
    """
    conversations_raw = item[3][0]
    replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    conv_text = conversations_raw.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
    conv = conversation_lib.default_conversation.copy()
    parts = conv_text.split(conv.roles[1] + ": ")
    prompt = parts[0] + conv.roles[1] + ": "

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()
    images = item[1].unsqueeze(0).bfloat16().cuda()
    images_clip = item[2].unsqueeze(0).bfloat16().cuda()
    resize_list = [item[6]]
    original_size_list = [item[5].shape]

    return images, images_clip, input_ids, resize_list, original_size_list, prompt


@torch.no_grad()
def run_inference(model, item, tokenizer):
    """对单张图片执行推理，返回预测 mask (numpy uint8)。"""
    images, images_clip, input_ids, resize_list, orig_size_list, prompt = \
        prepare_inference_input(item, tokenizer)

    _, pred_masks = model.evaluate(
        images_clip=images_clip,
        images=images,
        input_ids=input_ids,
        resize_list=resize_list,
        original_size_list=orig_size_list,
        max_new_tokens=32,
        tokenizer=tokenizer,
        vis_save_path=None,
    )

    if pred_masks and len(pred_masks) > 0:
        m = pred_masks[0].float().cpu().numpy()
        if m.ndim == 3:
            m = m[0]
        return (m > 0.5).astype(np.uint8)
    return None


def extract_rgb_nir(item):
    """
    从数据集的 SAM tensor 中提取反归一化后的 RGB 和 NIR。
    返回: rgb [H, W, 3] uint8,  nir [H, W] float32
    """
    sam_mean = torch.tensor([0.485, 0.456, 0.406, 0.449]).view(4, 1, 1)
    sam_std = torch.tensor([0.229, 0.224, 0.225, 0.226]).view(4, 1, 1)
    img = item[1].float().cpu()
    img = img * sam_std + sam_mean
    img = img.clamp(0, 1)
    rgb = (img[:3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    nir = img[3].numpy()
    return rgb, nir


def create_overlay(rgb: np.ndarray, mask: np.ndarray,
                   color: tuple = (255, 0, 0), alpha: float = 0.55) -> np.ndarray:
    """
    将二值 mask 半透明叠加到 RGB 原图上（默认红色掩模）。

    Args:
        rgb: RGB 原图 [H, W, 3] uint8
        mask: 二值 mask [H, W] uint8 (0 或 1)
        color: 叠加颜色 (R, G, B)，默认纯红色
        alpha: 透明度，0=完全透明, 1=完全不透明

    Returns:
        overlay [H, W, 3] uint8 RGB
    """
    base = rgb.copy()
    if mask is None or mask.sum() == 0:
        return base

    # 确保 mask 尺寸与 RGB 一致
    if mask.shape != base.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (base.shape[1], base.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    overlay = base.copy()
    overlay[mask == 1] = color
    blended = (alpha * overlay + (1 - alpha) * base).astype(np.uint8)
    return blended


def compute_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> dict:
    """
    计算单张图片的分割指标。

    Args:
        pred_bin: 二值预测 mask
        gt_bin: 二值 GT mask

    Returns:
        dict: tp, fp, fn, tn, iou, precision, recall, f1, pixel_acc
    """
    tp = int(np.logical_and(pred_bin, gt_bin).sum())
    fp = int(np.logical_and(pred_bin, np.logical_not(gt_bin)).sum())
    fn = int(np.logical_and(np.logical_not(pred_bin), gt_bin).sum())
    tn = int(np.logical_and(np.logical_not(pred_bin), np.logical_not(gt_bin)).sum())

    union = tp + fp + fn
    iou = tp / (union + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    pixel_acc = (tp + tn) / (tp + fp + fn + tn + 1e-6)

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "iou": iou, "precision": precision, "recall": recall,
        "f1": f1, "pixel_acc": pixel_acc,
    }


RED = (255, 0, 0)  # 统一红色掩模
JPEG_QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 85]  # JPEG 压缩质量，体积减少 ~80%


def imwrite_compressed(path, img):
    """cv2.imwrite + JPEG 压缩"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img, JPEG_QUALITY)


def save_overlay_image(rgb, pred_mask, gt_mask, cls_name, save_path, img_name=""):
    """
    保存对比图：左侧 GT（红） | 右侧 预测（红），统一红色掩模。
    """
    gt_overlay = create_overlay(rgb, gt_mask, color=RED, alpha=0.55)
    pred_overlay = create_overlay(rgb, pred_mask, color=RED, alpha=0.55)

    metrics = compute_metrics(
        pred_mask.astype(bool) if pred_mask is not None else np.zeros_like(gt_mask, dtype=bool),
        gt_mask.astype(bool),
    )
    iou = metrics["iou"]

    h, w = rgb.shape[:2]
    separator = np.ones((h, 4, 3), dtype=np.uint8) * 255
    combined = np.concatenate([gt_overlay, separator, pred_overlay], axis=1)

    title_bar_h = 40
    footer_h = 35
    combined_h = h + title_bar_h + footer_h
    combined_w = w * 2 + 4

    canvas = np.ones((combined_h, combined_w, 3), dtype=np.uint8) * 245
    canvas[title_bar_h:title_bar_h + h, :] = combined

    title_text = f"Class: {cls_name}  |  {img_name}"
    cv2.putText(canvas, title_text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    cv2.putText(canvas, "GT", (10, title_bar_h + h + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2)
    cv2.putText(canvas, f"Prediction  |  IoU: {iou:.4f}  |  F1: {metrics['f1']:.4f}",
                (w + 14, title_bar_h + h + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2)

    imwrite_compressed(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return metrics


def save_single_overlay(rgb, mask, save_path):
    """
    保存单张红色半透明叠加图。
    """
    overlay = create_overlay(rgb, mask, color=RED, alpha=0.55)
    imwrite_compressed(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def save_aligned_image(rgb, pred_mask, instruction, cls_name, save_path):
    """
    保存对齐图：原图 + 分割指令文字 + 红色掩模预测结果。

    布局：
        +------------------+------------------+
        |                  |                  |
        |   Original RGB   |  Red Mask Pred   |
        |                  |                  |
        +------------------+------------------+
        |  Instruction: "xxx"                 |
        +-------------------------------------+
    """
    pred_overlay = create_overlay(rgb, pred_mask, color=RED, alpha=0.55)

    h, w = rgb.shape[:2]
    sep_w = 4
    text_bar_h = 60

    combined_w = w * 2 + sep_w
    combined_h = h + text_bar_h

    # 拼接原图 + 预测叠加图
    separator = np.ones((h, sep_w, 3), dtype=np.uint8) * 255
    top_row = np.concatenate([rgb, separator, pred_overlay], axis=1)

    # 底部文字区域
    text_bar = np.ones((text_bar_h, combined_w, 3), dtype=np.uint8) * 245

    # 写 instruction 文字（自动换行）
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    color = (30, 30, 30)
    thickness = 2

    # 截断过长的 instruction
    max_chars = 120
    display_text = instruction if len(instruction) <= max_chars else instruction[:max_chars] + "..."
    cv2.putText(text_bar, f"Instruction: {display_text}",
                (10, 25), font, font_scale, color, thickness)
    cv2.putText(text_bar, f"Class: {cls_name}",
                (10, 50), font, 0.5, RED, 1)

    # 拼接
    canvas = np.concatenate([top_row, text_bar], axis=0)

    # 左侧标签
    cv2.putText(canvas, "Original", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(canvas, "Prediction", (w + sep_w + 10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    imwrite_compressed(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description="LISA_4C 测试集推理 + 可视化")
    # ── 模型路径 ──
    parser.add_argument("--base_version", default="/root/autodl-tmp/LISA/weight/LISA-7B-v1")
    parser.add_argument("--vision_tower", default="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336")
    parser.add_argument("--sam_weight", default="/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth")
    parser.add_argument("--ckpt_path", required=True,
                        help="训练好的 checkpoint 路径 (mp_rank_00_model_states.pt 或 pytorch_model.bin)")

    # ── 数据集路径 ──
    parser.add_argument("--test_json", required=True, help="测试集 JSON 文件路径")
    parser.add_argument("--test_base_dir", required=True, help="测试集图片根目录")

    # ── 输出 ──
    parser.add_argument("--out_dir", default="/root/autodl-tmp/test_results", help="输出根目录")
    parser.add_argument("--model_name", default="Spectral-LISA", help="模型名称，用于输出子目录")

    # ── 推理控制 ──
    parser.add_argument("--target_classes", default="low vegetation,tree,building,impervious surface,car",
                        help="要推理的目标类别，逗号分隔")
    parser.add_argument("--max_per_class", default=0, type=int,
                        help="每个类别最多推理多少张（0=全部）")
    parser.add_argument("--batch_size", default=1, type=int, help="批量大小（当前仅支持 1）")

    # ── 可视化选项 ──
    parser.add_argument("--save_overlay", action="store_true", default=True,
                        help="保存半透明叠加图")
    parser.add_argument("--save_comparison", action="store_true", default=True,
                        help="保存 GT vs Pred 对比图")
    parser.add_argument("--save_binary", action="store_true", default=False,
                        help="保存二值 mask")
    parser.add_argument("--save_rgb_nir", action="store_true", default=False,
                        help="保存 RGB 和 NIR 原图（调试用）")

    args = parser.parse_args()

    target_classes = [c.strip() for c in args.target_classes.split(",")]

    # ── 输出目录结构 ──────────────────────────────────────
    out_root = os.path.join(args.out_dir, args.model_name)
    overlay_dir = os.path.join(out_root, "overlay")
    comparison_dir = os.path.join(out_root, "comparison")
    aligned_dir = os.path.join(out_root, "aligned")
    predictions_dir = os.path.join(out_root, "predictions")
    binary_dir = os.path.join(out_root, "binary_mask")
    metrics_dir = os.path.join(out_root, "metrics")

    for cls_name in target_classes:
        os.makedirs(os.path.join(overlay_dir, cls_name.replace(" ", "_")), exist_ok=True)
        os.makedirs(os.path.join(comparison_dir, cls_name.replace(" ", "_")), exist_ok=True)
        os.makedirs(os.path.join(aligned_dir, cls_name.replace(" ", "_")), exist_ok=True)
        os.makedirs(os.path.join(predictions_dir, cls_name.replace(" ", "_")), exist_ok=True)
        os.makedirs(os.path.join(binary_dir, cls_name.replace(" ", "_")), exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    print("=" * 70)
    print(f"  LISA_4C 测试集推理")
    print(f"  Checkpoint: {args.ckpt_path}")
    print(f"  Test JSON:  {args.test_json}")
    print(f"  Base Dir:   {args.test_base_dir}")
    print(f"  Output:     {out_root}")
    print(f"  Classes:    {target_classes}")
    print("=" * 70)

    # ── 1. 初始化 ─────────────────────────────────────────
    tokenizer = build_tokenizer(args.base_version)
    model = load_model(
        args.base_version, args.vision_tower, args.sam_weight,
        args.ckpt_path, tokenizer,
    )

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

    # ── 3. 按类别筛选样本 ─────────────────────────────────
    class_to_indices = defaultdict(list)
    for idx in range(len(test_dataset)):
        item = test_dataset[idx]
        cls_name = str(item[8][0] if isinstance(item[8], list) else item[8])
        conv = item[3][0]
        if cls_name in target_classes and cls_name.lower() in conv.lower():
            class_to_indices[cls_name].append(idx)

    total_samples = sum(len(v) for v in class_to_indices.values())
    print(f"   匹配到的样本数: {total_samples}")
    for cls_name in target_classes:
        indices = class_to_indices.get(cls_name, [])
        n_use = min(args.max_per_class, len(indices)) if args.max_per_class > 0 else len(indices)
        print(f"     {cls_name}: {len(indices)} 个匹配" + (f"，使用 {n_use} 个" if n_use != len(indices) else ""))

    # ── 4. 推理循环 ───────────────────────────────────────
    # 聚合指标
    class_metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    all_ious = []
    sample_results = []
    csv_rows = []  # ★ CSV 对齐表

    total_to_process = sum(
        min(args.max_per_class, len(indices)) if args.max_per_class > 0 else len(indices)
        for indices in class_to_indices.values()
    )

    pbar = tqdm(total=total_to_process, desc="Inference", unit="sample")

    for cls_name in target_classes:
        indices = class_to_indices.get(cls_name, [])
        if not indices:
            print(f"\n  [SKIP] 未找到类别 '{cls_name}' 的测试样本")
            continue

        n_use = min(args.max_per_class, len(indices)) if args.max_per_class > 0 else len(indices)
        use_indices = indices[:n_use]

        print(f"\n  Processing '{cls_name}' ({n_use} samples)...")

        for rank, idx in enumerate(use_indices):
            item = test_dataset[idx]
            img_path = item[0]
            img_basename = os.path.splitext(os.path.basename(img_path))[0]

            # 提取原图
            rgb, nir = extract_rgb_nir(item)
            gt_mask = (item[4][0].numpy() > 0.5).astype(np.uint8)

            # 调整 GT mask 到原图尺寸
            if gt_mask.shape != rgb.shape[:2]:
                gt_mask = cv2.resize(
                    gt_mask, (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            # ── 推理 ──────────────────────────────────────
            torch.cuda.empty_cache()
            t_start = time.time()
            pred_mask = run_inference(model, item, tokenizer)
            t_infer = time.time() - t_start

            # 调整预测 mask 到原图尺寸
            if pred_mask is not None and pred_mask.shape != rgb.shape[:2]:
                pred_mask = cv2.resize(
                    pred_mask, (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            if pred_mask is None:
                pred_mask = np.zeros_like(gt_mask)

            # ── 计算指标 ──────────────────────────────────
            metrics = compute_metrics(pred_mask.astype(bool), gt_mask.astype(bool))
            for k in ["tp", "fp", "fn", "tn"]:
                class_metrics[cls_name][k] += metrics[k]
            all_ious.append(metrics["iou"])

            # ── 提取 instruction ────────────────────────────
            conv_raw = item[3][0]
            # 从对话中提取人类提问部分
            instruction = ""
            if "USER:" in conv_raw:
                parts = conv_raw.split("USER: ")[1].split("\nASSISTANT")[0]
                instruction = parts.replace("<image>\n", "").replace("<image>", "").strip()
            if not instruction:
                instruction = f"segment the {cls_name}"

            # ── 保存可视化 ────────────────────────────────
            cls_dir_name = cls_name.replace(" ", "_")
            safe_name = f"{cls_dir_name}_{img_basename}_rank{rank}"

            # 单张叠加图（红色掩模）
            if args.save_overlay:
                pred_overlay_path = os.path.join(
                    overlay_dir, cls_dir_name, f"{safe_name}_pred_overlay.png"
                )
                save_single_overlay(rgb, pred_mask, pred_overlay_path)

                gt_overlay_path = os.path.join(
                    overlay_dir, cls_dir_name, f"{safe_name}_gt_overlay.png"
                )
                save_single_overlay(rgb, gt_mask, gt_overlay_path)

            # GT vs Pred 对比图
            if args.save_comparison:
                cmp_path = os.path.join(
                    comparison_dir, cls_dir_name, f"{safe_name}_comparison.png"
                )
                save_overlay_image(rgb, pred_mask, gt_mask, cls_name, cmp_path, img_basename)

            # ★ 对齐图：原图 + 指令 + 预测（红色掩模）
            aligned_path = os.path.join(
                aligned_dir, cls_dir_name, f"{safe_name}_aligned.png"
            )
            save_aligned_image(rgb, pred_mask, instruction, cls_name, aligned_path)

            # ★ 保存单独预测 PNG + CSV 映射
            pred_png_name = f"{safe_name}_pred.png"
            pred_png_path = os.path.join(predictions_dir, cls_dir_name, pred_png_name)
            imwrite_compressed(pred_png_path, (pred_mask * 255).astype(np.uint8))

            # CSV 行：对齐原始图片、指令、预测
            csv_rows.append({
                "pred_filename": os.path.join("predictions", cls_dir_name, pred_png_name),
                "image_path": img_path,
                "image_name": os.path.basename(img_path),
                "instruction": instruction,
                "class": cls_name,
                "iou": round(float(metrics["iou"]), 4),
                "f1": round(float(metrics["f1"]), 4),
                "precision": round(float(metrics["precision"]), 4),
                "recall": round(float(metrics["recall"]), 4),
            })

            # 二值 mask
            if args.save_binary:
                bin_path = os.path.join(
                    binary_dir, cls_dir_name, f"{safe_name}_pred_binary.png"
                )
                imwrite_compressed(bin_path, (pred_mask * 255).astype(np.uint8))

                gt_bin_path = os.path.join(
                    binary_dir, cls_dir_name, f"{safe_name}_gt_binary.png"
                )
                imwrite_compressed(gt_bin_path, (gt_mask * 255).astype(np.uint8))

            # ── 记录结果 ──────────────────────────────────
            sample_results.append({
                "image_path": img_path,
                "class": cls_name,
                "iou": float(metrics["iou"]),
                "f1": float(metrics["f1"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "inference_time_s": float(t_infer),
            })

            pbar.set_postfix({
                "cls": cls_name[:8],
                "IoU": f"{metrics['iou']:.3f}",
                "F1": f"{metrics['f1']:.3f}",
            })
            pbar.update(1)

    pbar.close()

    # ── 5. 汇总指标 ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("  📊 测试集评估结果")
    print("=" * 70)

    per_class_results = {}
    for cls_name in target_classes:
        cm = class_metrics.get(cls_name)
        if cm is None or cm["tp"] + cm["fp"] + cm["fn"] == 0:
            per_class_results[cls_name] = {"iou": 0, "f1": 0, "precision": 0, "recall": 0}
            continue

        tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
        iou = tp / (tp + fp + fn + 1e-6)
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        per_class_results[cls_name] = {
            "iou": iou, "f1": f1, "precision": precision, "recall": recall,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    # 打印表格
    print(f"\n  {'Class':<25} {'IoU':>8} {'Acc/Recall':>11} {'Precision':>11} {'F1':>8}")
    print("  " + "-" * 65)
    for cls_name in target_classes:
        r = per_class_results[cls_name]
        print(f"  {cls_name:<25} {r['iou']:>8.4f} {r['recall']:>11.4f} {r['precision']:>11.4f} {r['f1']:>8.4f}")

    # 均值
    valid_results = [r for r in per_class_results.values() if r["iou"] > 0]
    if valid_results:
        miou = np.mean([r["iou"] for r in valid_results])
        macc = np.mean([r["recall"] for r in valid_results])
        mf1 = np.mean([r["f1"] for r in valid_results])
        mprec = np.mean([r["precision"] for r in valid_results])
    else:
        miou = macc = mf1 = mprec = 0.0

    # 全局 cIoU
    total_tp = sum(cm["tp"] for cm in class_metrics.values())
    total_fp = sum(cm["fp"] for cm in class_metrics.values())
    total_fn = sum(cm["fn"] for cm in class_metrics.values())
    ciou = total_tp / (total_tp + total_fp + total_fn + 1e-6)
    giou = np.mean(all_ious) if all_ious else 0.0

    print("  " + "-" * 65)
    print(f"  {'Mean (per-class)':<25} {miou:>8.4f} {macc:>11.4f} {mprec:>11.4f} {mf1:>8.4f}")
    print(f"\n  gIoU (mean of per-sample IoU): {giou:.4f}")
    print(f"  cIoU (cumulative):              {ciou:.4f}")
    print(f"  Total samples processed:        {len(all_ious)}")

    # ── 6. 保存结果 ───────────────────────────────────────
    results_summary = {
        "model_name": args.model_name,
        "checkpoint": args.ckpt_path,
        "test_json": args.test_json,
        "per_class": {k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                          for kk, vv in v.items()}
                      for k, v in per_class_results.items()},
        "mean_metrics": {
            "mIoU": float(miou),
            "mAcc": float(macc),
            "mF1": float(mf1),
            "mPrecision": float(mprec),
            "gIoU": float(giou),
            "cIoU": float(ciou),
        },
        "total_samples": len(all_ious),
        "sample_results": sample_results,
    }

    # 保存 JSON
    json_path = os.path.join(metrics_dir, "test_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ 详细结果已保存到: {json_path}")

    # 保存简洁版 TXT
    txt_path = os.path.join(metrics_dir, "test_summary.txt")
    with open(txt_path, "w") as f:
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Checkpoint: {args.ckpt_path}\n")
        f.write(f"Test JSON: {args.test_json}\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"\n{'Class':<25} {'IoU':>8} {'Acc':>8} {'Prec':>8} {'F1':>8}\n")
        f.write("-" * 60 + "\n")
        for cls_name in target_classes:
            r = per_class_results[cls_name]
            f.write(f"{cls_name:<25} {r['iou']:>8.4f} {r['recall']:>8.4f} "
                    f"{r['precision']:>8.4f} {r['f1']:>8.4f}\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Mean':<25} {miou:>8.4f} {macc:>8.4f} {mprec:>8.4f} {mf1:>8.4f}\n")
        f.write(f"\ngIoU: {giou:.4f}\n")
        f.write(f"cIoU: {ciou:.4f}\n")
    print(f"  ✅ 文本摘要已保存到: {txt_path}")

    # ── ★ 保存 CSV 对齐表 ──────────────────────────────────
    if csv_rows:
        csv_path = os.path.join(metrics_dir, "predictions_mapping.csv")
        fieldnames = ["pred_filename", "image_path", "image_name", "instruction",
                      "class", "iou", "f1", "precision", "recall"]
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"  ✅ CSV 对齐表已保存到: {csv_path}  ({len(csv_rows)} 条)")

    print(f"\n  📁 输出目录结构:")
    print(f"     {predictions_dir}/  ← 单独预测 PNG")
    print(f"     {aligned_dir}/  ← 对齐图：原图 + 指令 + 红色掩模")
    print(f"     {overlay_dir}/  ← 红色叠加图")
    print(f"     {comparison_dir}/  ← GT vs Pred 对比图")
    print(f"     {metrics_dir}/  ← predictions_mapping.csv + test_summary.txt + test_results.json")
    print("\n" + "=" * 70)
    print("  🎉 测试集推理完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
