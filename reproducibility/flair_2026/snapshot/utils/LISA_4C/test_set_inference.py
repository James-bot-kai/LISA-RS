"""
LISA_4C 测试集推理 + 高质量分割可视化脚本
==========================================

专为论文对比实验设计，功能包括：

1. 加载最佳 checkpoint（SPCA 高 LR 版本）
2. 读取测试集 JSON，逐张推理
3. 生成半透明叠加图（Overlay Style）：预测 mask 叠加到 RGB 原图上
4. 计算完整指标：mIoU / mAcc / mF1 / per-class IoU
5. 按类别组织输出目录，方便论文选图

用法（从仓库根目录）：
    python scripts/evaluate.py \
        --test_json data/potsdam/test.json \
        --test_base_dir data/potsdam \
        --ckpt_path runs/experiment/best_model/global_step1/mp_rank_00_model_states.pt \
        --out_dir outputs/test_results \
        --target_classes "tree,building,low vegetation,impervious surface,car"

Author: LISA_4C Project
"""

import argparse
import csv
import importlib
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.native4_init import NIR_KERNEL_INITIALIZATIONS
from utils.LISA_4C.checkpointing import resolve_model_state_path
from utils.LISA_4C.metrics import (
    compute_binary_metrics,
    mask_from_logits,
    merge_counts,
    metrics_from_counts,
)
from utils.LISA_4C.model_registry import get_model_variant, model_variant_choices
from utils.LISA_4C.spectral_diagnostics import (
    capture_spectral_activations,
    discover_spectral_probes,
    summarize_spectral_activations,
)
from utils.LISA_4C.Npy4CJsonDataset import (
    NIR_NORMALIZATION_MEAN,
    JsonPotsdamReasoningDataset,
)
from utils.LISA_4C.defaults import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_VISION_TOWER,
    NIR_CONTROL_MODES,
    add_bool_argument,
    parse_rgb_indices,
)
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


def load_model(
    model_type, base_version, vision_tower, sam_weight, ckpt_path, tokenizer,
    device="cuda", precision="bf16", out_dim=256, lora_r=8,
    lora_alpha=16, lora_dropout=0.05, lora_target_modules=("q_proj", "v_proj"),
    nir_kernel_init="red",
):
    """
    加载指定 LISA/LISA-RS 变体并载入训练好的 checkpoint。

    兼容：
    - DeepSpeed 原生 mp_rank_00_model_states.pt（推荐）
    - 标准 pytorch_model.bin
    """
    variant = get_model_variant(model_type)
    module = importlib.import_module(variant.module)
    model_class = getattr(module, variant.class_name)
    print(
        f"=> 加载基础模型: {base_version} "
        f"(type={model_type}, class={variant.module}.{variant.class_name})"
    )
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    model_args = dict(
        train_mask_decoder=True,
        out_dim=out_dim,
        seg_token_idx=seg_token_idx,
        vision_pretrained=sam_weight,
        vision_tower=vision_tower,
        use_mm_start_end=True,
    )
    if variant.sam_in_channels is not None:
        model_args["sam_in_channels"] = variant.sam_in_channels
    if variant.module == "model.LISAbaseline4ch":
        model_args["nir_kernel_init"] = nir_kernel_init

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[precision]
    model = model_class.from_pretrained(
        base_version,
        torch_dtype=dtype,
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
    if lora_r > 0:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=list(lora_target_modules),
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.resize_token_embeddings(len(tokenizer))

    # ── 加载 checkpoint ──────────────────────────────────
    print(f"=> 加载 checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    checkpoint_metadata = {}
    if isinstance(state, dict):
        checkpoint_metadata = {
            key: state[key]
            for key in ("format", "client_state", "parameter_counts")
            if key in state
        }

    # DeepSpeed mp_rank_00_model_states.pt 通常有 'module' 键
    if isinstance(state, dict) and "module" in state:
        state = state["module"]
    if isinstance(state, dict) and "model" in state and not any(
        k.startswith(("base_model", "model.")) for k in state.keys()
    ):
        state = state["model"]
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint must contain a state dictionary, got {type(state).__name__}")

    # ── 自动对齐 PEFT 包装前缀 ──────────────────────────
    model_keys = set(model.state_dict().keys())
    ckpt_keys = list(state.keys())

    # 用所有变体共有的文本投影 key 检测前缀差异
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

    matched_keys = model_keys.intersection(state)
    matched_probe = [key for key in matched_keys if probe_substr in key]
    if not matched_probe:
        raise RuntimeError(
            f"checkpoint does not contain a compatible {model_type} text projection weight"
        )
    print(f"   matched checkpoint tensors: {len(matched_keys)}/{len(model_keys)}")

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"   load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")

    # ── 验证 SPCA 是否被正确加载 ─────────────────────────
    if variant.has_spca:
        try:
            # 通过 PEFT 包装拿到 image_encoder
            base_model = model.base_model.model if lora_r > 0 else model
            spca = base_model.model.visual_model.image_encoder.side_network.spectral_attn
            w0 = spca.mlp[0].weight.detach().float().cpu()
            b0 = spca.mlp[0].bias.detach().float().cpu()
            print(f"   ★ SPCA mlp[0] weight abs.mean={w0.abs().mean().item():.5f}  std={w0.std().item():.5f}")
            print(f"   ★ SPCA mlp[0] bias   abs.mean={b0.abs().mean().item():.5f}")
            if w0.abs().mean().item() < 1e-3:
                print(f"   ⚠ WARNING: SPCA 权重接近零，checkpoint 可能加载不完整！")
        except Exception as e:
            print(f"   ⚠ 无法验证 SPCA 权重: {e}")

    model = model.to(device=device, dtype=dtype).eval()
    model._lisa_rs_checkpoint_metadata = checkpoint_metadata
    print(f"   ✅ 模型加载完成，参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    return model


def prepare_inference_input(
    item, tokenizer, sam_channels=4, device="cuda", dtype=torch.bfloat16,
):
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

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).to(device)
    images = item[1][:sam_channels].unsqueeze(0).to(device=device, dtype=dtype)
    images_clip = item[2].unsqueeze(0).to(device=device, dtype=dtype)
    resize_list = [item[6]]
    original_size_list = [item[5].shape]

    return images, images_clip, input_ids, resize_list, original_size_list, prompt


@torch.no_grad()
def run_inference(
    model, item, tokenizer, sam_channels=4, device="cuda", dtype=torch.bfloat16,
):
    """对单张图片执行推理，返回预测 mask (numpy uint8)。"""
    images, images_clip, input_ids, resize_list, orig_size_list, prompt = \
        prepare_inference_input(
            item, tokenizer, sam_channels=sam_channels, device=device, dtype=dtype
        )

    _, pred_masks = model.evaluate(
        images_clip=images_clip,
        images=images,
        input_ids=input_ids,
        resize_list=resize_list,
        original_size_list=orig_size_list,
        max_new_tokens=32,
        tokenizer=tokenizer,
    )

    if pred_masks and len(pred_masks) > 0:
        m = pred_masks[0].float().cpu().numpy()
        if m.ndim == 3:
            m = m[0]
        return mask_from_logits(m).astype(np.uint8)
    return None


def extract_rgb_nir(item, rgb_indices=(0, 1, 2)):
    """Load source RGB and reconstruct the controlled NIR seen by the model."""

    image = np.load(item[0])
    if image.ndim == 3 and image.shape[0] == 4 and image.shape[-1] != 4:
        image = image.transpose(1, 2, 0)
    image = image.astype(np.float32)
    if image.size and image.max() > 1.0:
        image /= 255.0
    image = np.clip(image, 0.0, 1.0)
    rgb_indices = parse_rgb_indices(rgb_indices)
    rgb = (image[:, :, list(rgb_indices)] * 255).astype(np.uint8)
    resized_height, resized_width = item[6]
    nir = item[1][3, :resized_height, :resized_width].float().cpu().numpy()
    nir = np.clip(nir * 0.226 + NIR_NORMALIZATION_MEAN, 0.0, 1.0)
    if nir.shape != rgb.shape[:2]:
        nir = cv2.resize(
            nir,
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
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
    metrics = compute_binary_metrics(pred_bin, gt_bin)
    # Backwards-compatible alias used by older result JSON consumers.
    metrics["pixel_acc"] = metrics["pixel_accuracy"]
    return metrics


RED = (255, 0, 0)  # 统一红色掩模
JPEG_QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 85]  # JPEG 压缩质量，体积减少 ~80%


def imwrite_compressed(path, img):
    """cv2.imwrite + JPEG 压缩"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img, JPEG_QUALITY)


def save_overlay_image(rgb, pred_mask, gt_mask, cls_name, save_path, img_name="", metrics=None):
    """
    保存对比图：左侧 GT（红） | 右侧 预测（红），统一红色掩模。
    """
    gt_overlay = create_overlay(rgb, gt_mask, color=RED, alpha=0.55)
    pred_overlay = create_overlay(rgb, pred_mask, color=RED, alpha=0.55)

    if metrics is None:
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
    parser.add_argument("--base_version", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--model_type",
        default="full",
        choices=model_variant_choices(),
        help="model architecture; accepts the same public variant names as training",
    )
    parser.add_argument("--vision_tower", default=DEFAULT_VISION_TOWER)
    parser.add_argument("--sam_weight", default=DEFAULT_SAM_CHECKPOINT)
    parser.add_argument("--rgb_indices", default=(0, 1, 2), type=parse_rgb_indices,
                        help="source NPY channels used as RGB")
    parser.add_argument(
        "--nir_mode", default="real", choices=NIR_CONTROL_MODES,
        help="fourth-channel control; use non-real modes for counterfactual evaluation",
    )
    parser.add_argument(
        "--nir_shuffle_seed", default=42, type=int,
        help="image-level donor permutation seed for shuffled NIR",
    )
    parser.add_argument(
        "--nir_kernel_init", default="red", choices=NIR_KERNEL_INITIALIZATIONS,
        help="native 4-ch patch-embedding initialization used by the checkpoint",
    )
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda or cuda:1")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--clip_image_size", default=336, type=int)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj")
    parser.add_argument("--ckpt_path", required=True,
                        help="训练好的 checkpoint 路径 (mp_rank_00_model_states.pt 或 pytorch_model.bin)")

    # ── 数据集路径 ──
    parser.add_argument("--test_json", required=True, help="测试集 JSON 文件路径")
    parser.add_argument("--test_base_dir", required=True, help="测试集图片根目录")

    # ── 输出 ──
    parser.add_argument("--out_dir", default=os.path.join(DEFAULT_OUTPUT_DIR, "test_results"), help="输出根目录")
    parser.add_argument("--model_name", default=None, help="模型名称，用于输出子目录")

    # ── 推理控制 ──
    parser.add_argument("--target_classes", default="low vegetation,tree,building,impervious surface,car",
                        help="要推理的目标类别，逗号分隔")
    parser.add_argument("--max_per_class", default=0, type=int,
                        help="每个类别最多推理多少张（0=全部）")
    parser.add_argument("--batch_size", default=1, type=int, choices=[1],
                        help="batch size (the generation path currently supports 1)")
    parser.add_argument(
        "--latency_warmup_samples", default=1, type=int,
        help="number of initial evaluated samples excluded from latency summaries",
    )
    parser.add_argument(
        "--profile_flops_samples", default=0, type=int,
        help=(
            "rerun this many evaluated samples under torch.profiler to estimate "
            "supported matmul/convolution FLOPs (0 disables profiling)"
        ),
    )

    # ── 可视化选项 ──
    add_bool_argument(parser, "save_overlay", default=True, help="save transparent overlays")
    add_bool_argument(parser, "save_comparison", default=True, help="save GT/prediction comparisons")
    add_bool_argument(parser, "save_aligned", default=True, help="save image/instruction/prediction panels")
    add_bool_argument(parser, "save_prediction", default=True, help="save per-sample prediction PNG files")
    parser.add_argument("--save_binary", action="store_true", default=False,
                        help="保存二值 mask")
    parser.add_argument("--save_rgb_nir", action="store_true", default=False,
                        help="保存 RGB 和 NIR 原图（调试用）")

    args = parser.parse_args()
    if args.latency_warmup_samples < 0:
        parser.error("--latency_warmup_samples must be non-negative")
    if args.profile_flops_samples < 0:
        parser.error("--profile_flops_samples must be non-negative")
    args.ckpt_path = resolve_model_state_path(args.ckpt_path)
    variant = get_model_variant(args.model_type)
    if args.model_name is None:
        args.model_name = variant.display_name

    target_classes = [c.strip() for c in args.target_classes.split(",")]
    unknown_classes = sorted(set(target_classes) - set(POTSDAM_CLASSES))
    if unknown_classes:
        parser.error(f"unsupported --target_classes values: {unknown_classes}")

    # ── 输出目录结构 ──────────────────────────────────────
    out_root = os.path.join(args.out_dir, args.model_name)
    overlay_dir = os.path.join(out_root, "overlay")
    comparison_dir = os.path.join(out_root, "comparison")
    aligned_dir = os.path.join(out_root, "aligned")
    predictions_dir = os.path.join(out_root, "predictions")
    binary_dir = os.path.join(out_root, "binary_mask")
    metrics_dir = os.path.join(out_root, "metrics")

    for cls_name in target_classes:
        cls_dir_name = cls_name.replace(" ", "_")
        if args.save_overlay:
            os.makedirs(os.path.join(overlay_dir, cls_dir_name), exist_ok=True)
        if args.save_comparison:
            os.makedirs(os.path.join(comparison_dir, cls_dir_name), exist_ok=True)
        if args.save_aligned:
            os.makedirs(os.path.join(aligned_dir, cls_dir_name), exist_ok=True)
        if args.save_prediction:
            os.makedirs(os.path.join(predictions_dir, cls_dir_name), exist_ok=True)
        if args.save_binary:
            os.makedirs(os.path.join(binary_dir, cls_dir_name), exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    print("=" * 70)
    print(f"  LISA_4C 测试集推理")
    print(f"  Checkpoint: {args.ckpt_path}")
    print(f"  Test JSON:  {args.test_json}")
    print(f"  Base Dir:   {args.test_base_dir}")
    print(f"  Output:     {out_root}")
    print(f"  Classes:    {target_classes}")
    print(f"  NIR mode:   {args.nir_mode} (shuffle seed={args.nir_shuffle_seed})")
    print("=" * 70)

    # ── 1. 初始化 ─────────────────────────────────────────
    tokenizer = build_tokenizer(args.base_version, args.model_max_length)
    lora_target_modules = tuple(
        module.strip() for module in args.lora_target_modules.split(",") if module.strip()
    )
    if args.lora_r > 0 and not lora_target_modules:
        parser.error("--lora_target_modules must not be empty when --lora_r is positive")
    model = load_model(
        args.model_type, args.base_version, args.vision_tower, args.sam_weight,
        args.ckpt_path, tokenizer, args.device, args.precision,
        args.out_dim, args.lora_r, args.lora_alpha, args.lora_dropout,
        lora_target_modules, args.nir_kernel_init,
    )
    spectral_probes = discover_spectral_probes(model)
    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    checkpoint_metadata = getattr(model, "_lisa_rs_checkpoint_metadata", {})
    checkpoint_parameter_counts = checkpoint_metadata.get("parameter_counts", {})
    checkpoint_size_bytes = os.path.getsize(args.ckpt_path)
    inference_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.precision]

    # ── 2. 加载测试集 ─────────────────────────────────────
    print(f"\n=> 加载测试集: {args.test_json}")
    test_dataset = JsonPotsdamReasoningDataset(
        json_path=args.test_json,
        base_dir=args.test_base_dir,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        image_size=args.image_size,
        clip_image_size=args.clip_image_size,
        rgb_indices=args.rgb_indices,
        nir_mode=args.nir_mode,
        nir_shuffle_seed=args.nir_shuffle_seed,
    )
    print(f"   测试集大小: {len(test_dataset)} 样本")

    # ── 3. 按类别筛选样本 ─────────────────────────────────
    class_to_indices = defaultdict(list)
    for idx in range(len(test_dataset)):
        item = test_dataset[idx]
        cls_name = str(item[8][0] if isinstance(item[8], list) else item[8])
        # sampled_classes is the manifest's authoritative target. Requiring a
        # literal class-name occurrence would silently discard valid implicit
        # descriptions and bias language-generalization results.
        if cls_name in target_classes:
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
    domain_metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    domain_ious = defaultdict(list)
    all_ious = []
    sample_results = []
    csv_rows = []  # ★ CSV 对齐表
    flops_profile_indices = []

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
            if len(flops_profile_indices) < args.profile_flops_samples:
                flops_profile_indices.append(idx)
            img_path = item[0]
            source_record = test_dataset.samples[idx]
            source_domain = str(source_record.get("source_domain") or "unspecified")
            mask_path = source_record["mask_path"]
            if not os.path.isabs(mask_path):
                mask_path = os.path.join(test_dataset.base_dir, mask_path)
            img_basename = os.path.splitext(os.path.basename(img_path))[0]

            # 提取原图
            rgb, nir = extract_rgb_nir(item, args.rgb_indices)
            gt_mask = (item[4][0].numpy() > 0.5).astype(np.uint8)

            # 调整 GT mask 到原图尺寸
            if gt_mask.shape != rgb.shape[:2]:
                gt_mask = cv2.resize(
                    gt_mask, (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            # ── 推理 ──────────────────────────────────────
            cuda_device = None
            if args.device.startswith("cuda") and torch.cuda.is_available():
                cuda_device = torch.device(args.device)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(cuda_device)
                torch.cuda.synchronize(cuda_device)
                cuda_allocated_before = torch.cuda.memory_allocated(cuda_device)
            else:
                cuda_allocated_before = 0
            t_start = time.time()
            pred_mask = run_inference(
                model,
                item,
                tokenizer,
                sam_channels=variant.sam_channels,
                device=args.device,
                dtype=inference_dtype,
            )
            if cuda_device is not None:
                torch.cuda.synchronize(cuda_device)
            t_infer = time.time() - t_start
            # Read already-computed scalars only after the synchronized timing
            # window so diagnostics do not inflate reported inference latency.
            spectral_activations = capture_spectral_activations(spectral_probes)
            if cuda_device is not None:
                cuda_peak_allocated = torch.cuda.max_memory_allocated(cuda_device)
                cuda_peak_reserved = torch.cuda.max_memory_reserved(cuda_device)
            else:
                cuda_peak_allocated = cuda_peak_reserved = 0

            # 调整预测 mask 到原图尺寸
            if pred_mask is not None and pred_mask.shape != rgb.shape[:2]:
                pred_mask = cv2.resize(
                    pred_mask, (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            if pred_mask is None:
                pred_mask = np.zeros_like(gt_mask)

            # ── 计算指标 ──────────────────────────────────
            valid_mask = item[5].numpy() != 255
            if valid_mask.shape != gt_mask.shape:
                valid_mask = cv2.resize(
                    valid_mask.astype(np.uint8),
                    (gt_mask.shape[1], gt_mask.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            metrics = compute_binary_metrics(
                pred_mask.astype(bool),
                gt_mask.astype(bool),
                valid_mask=valid_mask,
            )
            metrics["pixel_acc"] = metrics["pixel_accuracy"]
            for k in ["tp", "fp", "fn", "tn"]:
                class_metrics[cls_name][k] += metrics[k]
                domain_metrics[source_domain][k] += metrics[k]
            all_ious.append(metrics["iou"])
            domain_ious[source_domain].append(float(metrics["iou"]))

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
                save_overlay_image(
                    rgb, pred_mask, gt_mask, cls_name, cmp_path, img_basename, metrics
                )

            # ★ 对齐图：原图 + 指令 + 预测（红色掩模）
            if args.save_aligned:
                aligned_path = os.path.join(
                    aligned_dir, cls_dir_name, f"{safe_name}_aligned.png"
                )
                save_aligned_image(rgb, pred_mask, instruction, cls_name, aligned_path)

            # ★ 保存单独预测 PNG + CSV 映射
            pred_png_name = f"{safe_name}_pred.png"
            pred_filename = ""
            if args.save_prediction:
                pred_png_path = os.path.join(predictions_dir, cls_dir_name, pred_png_name)
                imwrite_compressed(pred_png_path, (pred_mask * 255).astype(np.uint8))
                pred_filename = os.path.join("predictions", cls_dir_name, pred_png_name)

            # CSV 行：对齐原始图片、指令、预测
            csv_rows.append({
                "pred_filename": pred_filename,
                "sample_index": idx,
                "image_path": img_path,
                "mask_path": mask_path,
                "source_domain": source_domain,
                "image_name": os.path.basename(img_path),
                "instruction": instruction,
                "class": cls_name,
                "iou": round(float(metrics["iou"]), 4),
                "f1": round(float(metrics["f1"]), 4),
                "precision": round(float(metrics["precision"]), 4),
                "recall": round(float(metrics["recall"]), 4),
                "inference_time_s": round(float(t_infer), 6),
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
            sample_result = {
                "image_path": img_path,
                "mask_path": mask_path,
                "source_domain": source_domain,
                "sample_index": idx,
                "class": cls_name,
                "iou": float(metrics["iou"]),
                "f1": float(metrics["f1"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "tp": int(metrics["tp"]),
                "fp": int(metrics["fp"]),
                "fn": int(metrics["fn"]),
                "tn": int(metrics["tn"]),
                "inference_time_s": float(t_infer),
                "cuda_allocated_before_bytes": int(cuda_allocated_before),
                "cuda_peak_allocated_bytes": int(cuda_peak_allocated),
                "cuda_peak_reserved_bytes": int(cuda_peak_reserved),
            }
            if spectral_activations is not None:
                sample_result["spectral_activations"] = spectral_activations
            sample_results.append(sample_result)

            pbar.set_postfix({
                "cls": cls_name[:8],
                "IoU": f"{metrics['iou']:.3f}",
                "F1": f"{metrics['f1']:.3f}",
            })
            pbar.update(1)

    pbar.close()

    # Profile separate reruns so profiler overhead does not contaminate the
    # latency numbers above. PyTorch 1.13 estimates FLOPs for supported matrix
    # multiplication and convolution operators from their input shapes.
    profiled_flops = []
    flops_profile_error = None
    if flops_profile_indices:
        print(
            f"\n  Profiling FLOPs on {len(flops_profile_indices)} separate rerun(s)..."
        )
        try:
            from torch.profiler import ProfilerActivity, profile

            for idx in flops_profile_indices:
                item = test_dataset[idx]
                if args.device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize(torch.device(args.device))
                with profile(
                    activities=[ProfilerActivity.CPU],
                    record_shapes=True,
                    with_flops=True,
                ) as profiler:
                    run_inference(
                        model,
                        item,
                        tokenizer,
                        sam_channels=variant.sam_channels,
                        device=args.device,
                        dtype=inference_dtype,
                    )
                    if args.device.startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.synchronize(torch.device(args.device))
                profiled_flops.append(
                    int(sum(event.flops or 0 for event in profiler.key_averages()))
                )
        except Exception as exc:
            flops_profile_error = f"{type(exc).__name__}: {exc}"
            print(f"  ⚠ FLOPs profiling failed: {flops_profile_error}")

    # ── 5. 汇总指标 ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("  📊 测试集评估结果")
    print("=" * 70)

    per_class_results = {}
    for cls_name in target_classes:
        cm = class_metrics.get(cls_name)
        if cm is None:
            per_class_results[cls_name] = {"iou": 0, "f1": 0, "precision": 0, "recall": 0}
            continue
        per_class_results[cls_name] = metrics_from_counts(cm)

    per_domain_results = {}
    for domain_name in sorted(domain_metrics):
        record = metrics_from_counts(domain_metrics[domain_name])
        record["gIoU"] = float(np.mean(domain_ious[domain_name]))
        record["sample_count"] = len(domain_ious[domain_name])
        per_domain_results[domain_name] = record

    # 打印表格
    print(f"\n  {'Class':<25} {'IoU':>8} {'Acc/Recall':>11} {'Precision':>11} {'F1':>8}")
    print("  " + "-" * 65)
    for cls_name in target_classes:
        r = per_class_results[cls_name]
        print(f"  {cls_name:<25} {r['iou']:>8.4f} {r['recall']:>11.4f} {r['precision']:>11.4f} {r['f1']:>8.4f}")

    # 均值
    # A class with ground truth but no true-positive prediction is a valid
    # zero-IoU result and must remain in macro averages.
    valid_results = [
        per_class_results[class_name]
        for class_name in target_classes
        if class_name in class_metrics
    ]
    if valid_results:
        miou = np.mean([r["iou"] for r in valid_results])
        macc = np.mean([r["recall"] for r in valid_results])
        mf1 = np.mean([r["f1"] for r in valid_results])
        mprec = np.mean([r["precision"] for r in valid_results])
    else:
        miou = macc = mf1 = mprec = 0.0

    # 全局 cIoU
    ciou = metrics_from_counts(merge_counts(class_metrics.values()))["iou"]
    giou = np.mean(all_ious) if all_ious else 0.0

    inference_times = np.asarray(
        [sample["inference_time_s"] for sample in sample_results], dtype=np.float64
    )
    warmup_samples = min(
        args.latency_warmup_samples,
        max(0, len(inference_times) - 1),
    )
    measured_times = inference_times[warmup_samples:]
    if len(measured_times):
        latency_mean = float(measured_times.mean())
        latency_median = float(np.median(measured_times))
        latency_std = float(measured_times.std())
        latency_p95 = float(np.percentile(measured_times, 95))
        throughput = float(1.0 / latency_mean) if latency_mean > 0 else 0.0
    else:
        latency_mean = latency_median = latency_std = latency_p95 = throughput = 0.0

    efficiency = {
        "total_parameters": int(total_parameter_count),
        "trainable_parameters_at_checkpoint": (
            int(checkpoint_parameter_counts["trainable"])
            if "trainable" in checkpoint_parameter_counts else None
        ),
        "checkpoint_size_bytes": int(checkpoint_size_bytes),
        "checkpoint_format": checkpoint_metadata.get("format"),
        "latency_warmup_samples": int(warmup_samples),
        "latency_measured_samples": int(len(measured_times)),
        "latency_mean_s": latency_mean,
        "latency_median_s": latency_median,
        "latency_std_s": latency_std,
        "latency_p95_s": latency_p95,
        "throughput_samples_per_s": throughput,
        "cuda_peak_allocated_bytes": int(max(
            (sample["cuda_peak_allocated_bytes"] for sample in sample_results),
            default=0,
        )),
        "cuda_peak_reserved_bytes": int(max(
            (sample["cuda_peak_reserved_bytes"] for sample in sample_results),
            default=0,
        )),
        "device": args.device,
        "precision": args.precision,
        "flops_profile_method": (
            "torch.profiler with_flops; supported matmul/convolution operators"
            if profiled_flops else None
        ),
        "flops_profile_samples": len(profiled_flops),
        "flops_per_sample_mean": (
            float(np.mean(profiled_flops)) if profiled_flops else None
        ),
        "flops_per_sample_std": (
            float(np.std(profiled_flops)) if profiled_flops else None
        ),
        "flops_per_sample_values": profiled_flops,
        "flops_profile_error": flops_profile_error,
    }

    print("  " + "-" * 65)
    print(f"  {'Mean (per-class)':<25} {miou:>8.4f} {macc:>11.4f} {mprec:>11.4f} {mf1:>8.4f}")
    print(f"\n  gIoU (mean of per-sample IoU): {giou:.4f}")
    print(f"  cIoU (cumulative):              {ciou:.4f}")
    print(f"  Total samples processed:        {len(all_ious)}")
    print(f"  Mean latency (post-warmup):      {latency_mean:.4f} s/sample")
    print(f"  Throughput (post-warmup):        {throughput:.4f} samples/s")
    if efficiency["cuda_peak_allocated_bytes"]:
        print(
            "  Peak CUDA memory allocated:      "
            f"{efficiency['cuda_peak_allocated_bytes'] / (1024 ** 3):.3f} GiB"
        )
    if efficiency["flops_per_sample_mean"] is not None:
        print(
            "  Profiled FLOPs per sample:       "
            f"{efficiency['flops_per_sample_mean'] / 1e12:.4f} TFLOPs"
        )

    # ── 6. 保存结果 ───────────────────────────────────────
    spectral_activation_summary = summarize_spectral_activations(sample_results)
    results_summary = {
        "model_name": args.model_name,
        "checkpoint": args.ckpt_path,
        "test_json": args.test_json,
        "nir_mode": args.nir_mode,
        "nir_shuffle_seed": args.nir_shuffle_seed,
        "nir_kernel_init": args.nir_kernel_init,
        "per_class": {k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                          for kk, vv in v.items()}
                      for k, v in per_class_results.items()},
        "per_domain": {
            k: {
                kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                for kk, vv in v.items()
            }
            for k, v in per_domain_results.items()
        },
        "mean_metrics": {
            "mIoU": float(miou),
            "mAcc": float(macc),
            "mF1": float(mf1),
            "mPrecision": float(mprec),
            "gIoU": float(giou),
            "cIoU": float(ciou),
        },
        "efficiency": efficiency,
        "spectral_activation_diagnostics": spectral_activation_summary,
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
        f.write(f"Mean latency (post-warmup): {latency_mean:.6f} s/sample\n")
        f.write(f"Throughput (post-warmup): {throughput:.6f} samples/s\n")
        f.write(
            "Peak CUDA memory allocated: "
            f"{efficiency['cuda_peak_allocated_bytes'] / (1024 ** 3):.6f} GiB\n"
        )
        if efficiency["flops_per_sample_mean"] is not None:
            f.write(
                "Profiled FLOPs per sample: "
                f"{efficiency['flops_per_sample_mean']:.0f}\n"
            )
    print(f"  ✅ 文本摘要已保存到: {txt_path}")

    # ── ★ 保存 CSV 对齐表 ──────────────────────────────────
    if csv_rows:
        csv_path = os.path.join(metrics_dir, "predictions_mapping.csv")
        fieldnames = ["pred_filename", "sample_index", "image_path", "mask_path", "source_domain",
                      "image_name", "instruction", "class", "iou", "f1",
                      "precision", "recall", "inference_time_s"]
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"  ✅ CSV 对齐表已保存到: {csv_path}  ({len(csv_rows)} 条)")

    print(f"\n  📁 输出目录结构:")
    if args.save_prediction:
        print(f"     {predictions_dir}/  ← 单独预测 PNG")
    if args.save_aligned:
        print(f"     {aligned_dir}/  ← 对齐图：原图 + 指令 + 红色掩模")
    if args.save_overlay:
        print(f"     {overlay_dir}/  ← 红色叠加图")
    if args.save_comparison:
        print(f"     {comparison_dir}/  ← GT vs Pred 对比图")
    print(f"     {metrics_dir}/  ← predictions_mapping.csv + test_summary.txt + test_results.json")
    print("\n" + "=" * 70)
    print("  🎉 测试集推理完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
