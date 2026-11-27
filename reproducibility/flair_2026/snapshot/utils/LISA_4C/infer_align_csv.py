"""
LISA 系列模型 测试集推理 + 对齐 CSV 生成（对比实验用）
=====================================================

同一个脚本支持公开注册表中的 LISA baseline、LISA-RS 消融/融合变体和完整模型，
输出**格式一致**的预测掩码 + CSV 映射表，便于直接对比。

CSV 列尽量对齐参考脚本 align_predictions.py：
    tif_filename   预测掩码文件名（扁平 .tif）
    image_path     原图路径
    image_name     原图文件名
    instruction    分割指令（从 conversations 人类提问提取）
    answer         ★模型推理生成的回答（含 [SEG] token），不是 GT
    id             数据 ID（取样本在 JSON 中的索引）
    mask_id        该回答中第几个 [SEG] / mask
    split_name     JSON 文件名（去掉 .json）

用法（从仓库根目录）：

    # 1) baseline 4ch
    python scripts/compare.py \
        --model_type baseline_4ch \
        --ckpt_path runs/baseline-rgbnir/best_model/TAG/mp_rank_00_model_states.pt \
        --test_json data/potsdam/test.json \
        --test_base_dir data/potsdam \
        --out_dir outputs/comparisons \
        --model_name LISA-Baseline-4CH

    # 2) LISA_4C
    python scripts/compare.py \
        --model_type lisa_4c \
        --ckpt_path runs/lisa-rs-full/best_model/TAG/mp_rank_00_model_states.pt \
        --test_json data/potsdam/test.json \
        --test_base_dir data/potsdam \
        --out_dir outputs/comparisons \
        --model_name Spectral-LISA

Author: LISA_4C Project
"""

import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import transformers
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.native4_init import NIR_KERNEL_INITIALIZATIONS
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN
from utils.LISA_4C.checkpointing import resolve_model_state_path
from utils.LISA_4C.Npy4CJsonDataset import (
    POTSDAM_CLASS_MAP,
    JsonPotsdamReasoningDataset,
)
from utils.LISA_4C.metrics import compute_binary_metrics, mask_from_logits
from utils.LISA_4C.model_registry import get_model_variant, model_variant_choices
from utils.LISA_4C.defaults import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_VISION_TOWER,
    NIR_CONTROL_MODES,
    add_bool_argument,
    parse_rgb_indices,
)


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


def load_model(
    model_type, base_version, vision_tower, sam_weight, ckpt_path, tokenizer,
    device="cuda", precision="bf16", out_dim=256, lora_r=8,
    lora_alpha=16, lora_dropout=0.05, lora_target_modules=("q_proj", "v_proj"),
    nir_kernel_init="red",
):
    """加载指定类型的 LISA 模型并载入 checkpoint。"""
    cfg = get_model_variant(model_type)
    print(
        f"=> 加载基础模型: {base_version}  "
        f"(type={model_type}, class={cfg.module}.{cfg.class_name})"
    )

    # 动态导入对应模型类
    import importlib
    mod = importlib.import_module(cfg.module)
    LISAForCausalLM = getattr(mod, cfg.class_name)

    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    model_args = dict(
        train_mask_decoder=True,
        out_dim=out_dim,
        seg_token_idx=seg_token_idx,
        vision_pretrained=sam_weight,
        vision_tower=vision_tower,
        use_mm_start_end=True,
    )
    if cfg.sam_in_channels is not None:
        model_args["sam_in_channels"] = cfg.sam_in_channels
    if cfg.module == "model.LISAbaseline4ch":
        model_args["nir_kernel_init"] = nir_kernel_init

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[precision]
    model = LISAForCausalLM.from_pretrained(
        base_version,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        **model_args,
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.get_model().initialize_vision_modules(model.get_model().config)
    model.get_model().initialize_lisa_modules(model.get_model().config)

    # LoRA（与训练时一致）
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
    if isinstance(state, dict) and "module" in state:
        state = state["module"]
    if isinstance(state, dict) and "model" in state and not any(
        k.startswith(("base_model", "model.")) for k in state.keys()
    ):
        state = state["model"]
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint must contain a state dictionary, got {type(state).__name__}")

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

    matched_keys = model_keys.intersection(state)
    matched_probe = [key for key in matched_keys if probe_substr in key]
    if not matched_probe:
        raise RuntimeError(
            f"checkpoint does not contain a compatible {model_type} text projection weight"
        )
    print(f"   matched checkpoint tensors: {len(matched_keys)}/{len(model_keys)}")

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"   load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")

    # ── 仅 LISA_4C 验证 SPCA 是否正确加载 ────────────────
    if cfg.has_spca:
        try:
            base_model = model.base_model.model if lora_r > 0 else model
            spca = base_model.model.visual_model.image_encoder.side_network.spectral_attn
            w0 = spca.mlp[0].weight.detach().float().cpu()
            print(f"   ★ SPCA mlp[0] weight abs.mean={w0.abs().mean().item():.5f}  std={w0.std().item():.5f}")
            if w0.abs().mean().item() < 1e-3:
                print(f"   ⚠ WARNING: SPCA 权重接近零，checkpoint 可能加载不完整！")
        except Exception as e:
            print(f"   ⚠ 无法验证 SPCA 权重: {e}")

    model = model.to(device=device, dtype=dtype).eval()
    print(f"   ✅ 模型加载完成，参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    return model


def prepare_inference_input(
    item, tokenizer, sam_channels=4, device="cuda", dtype=torch.bfloat16,
):
    conversations_raw = item[3][0]
    replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    conv_text = conversations_raw.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
    conv = conversation_lib.default_conversation.copy()
    parts = conv_text.split(conv.roles[1] + ": ")
    prompt = parts[0] + conv.roles[1] + ": "

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).to(device)
    # 3ch 模型只取前 3 通道（与 train_base_lisa.py 的 images[:3,:,:] 对齐）
    sam_tensor = item[1][:sam_channels]
    images = sam_tensor.unsqueeze(0).to(device=device, dtype=dtype)
    images_clip = item[2].unsqueeze(0).to(device=device, dtype=dtype)
    resize_list = [item[6]]
    original_size_list = [item[5].shape]

    return images, images_clip, input_ids, resize_list, original_size_list, prompt


@torch.no_grad()
def run_inference(
    model, item, tokenizer, sam_channels=4, device="cuda", dtype=torch.bfloat16,
):
    """
    对单张图片执行推理。
    返回:
        answer_text: 模型生成的回答文本（含 [SEG]），已清理特殊 token
        pred_masks_np: list[np.ndarray], 每个 [H, W] SAM logit；若无 [SEG] 返回 []
    """
    images, images_clip, input_ids, resize_list, orig_size_list, prompt = \
        prepare_inference_input(
            item, tokenizer, sam_channels=sam_channels, device=device, dtype=dtype
        )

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


def extract_rgb(item, rgb_indices=(0, 1, 2)):
    """Load the original, unpadded RGB image for saved predictions."""

    image = np.load(item[0])
    if image.ndim == 3 and image.shape[0] == 4 and image.shape[-1] != 4:
        image = image.transpose(1, 2, 0)
    image = image.astype(np.float32)
    if image.size and image.max() > 1.0:
        image /= 255.0
    rgb_indices = parse_rgb_indices(rgb_indices)
    return (np.clip(image[:, :, list(rgb_indices)], 0.0, 1.0) * 255).astype(np.uint8)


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
    parser.add_argument(
        "--model_type",
        required=True,
        choices=model_variant_choices(),
        help="model architecture; accepts public variant names and historical aliases",
    )
    parser.add_argument("--base_version", default=DEFAULT_BASE_MODEL)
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
                        help="训练好的 checkpoint (mp_rank_00_model_states.pt 或 pytorch_model.bin)")

    parser.add_argument("--test_json", required=True, help="测试集 JSON 路径")
    parser.add_argument("--test_base_dir", required=True, help="测试集图片根目录")

    parser.add_argument("--out_dir", default=os.path.join(DEFAULT_OUTPUT_DIR, "comparisons"), help="输出根目录")
    parser.add_argument("--model_name", default=None,
                        help="模型名称，用于输出子目录；默认用 model_type")

    parser.add_argument("--target_classes", default="",
                        help="只推理指定类别（逗号分隔），留空=全部样本")
    parser.add_argument("--max_samples", default=0, type=int,
                        help="最多推理多少条样本（0=全部），调试用")

    # ── 可视化选项 ──
    add_bool_argument(parser, "save_overlay", default=True, help="save prediction overlays")
    add_bool_argument(parser, "save_gt_overlay", default=True, help="save ground-truth overlays")
    parser.add_argument("--save_comparison", action="store_true", default=False,
                        help="保存 GT vs Pred 左右对比图（含 IoU）")
    parser.add_argument("--overlay_alpha", default=0.55, type=float,
                        help="叠加透明度 0~1")

    args = parser.parse_args()
    args.ckpt_path = resolve_model_state_path(args.ckpt_path)
    if args.model_name is None:
        args.model_name = get_model_variant(args.model_type).display_name

    target_classes = [c.strip().lower() for c in args.target_classes.split(",") if c.strip()]
    unknown_classes = sorted(set(target_classes) - set(POTSDAM_CLASS_MAP))
    if unknown_classes:
        parser.error(f"unsupported --target_classes values: {unknown_classes}")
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
    sam_channels = get_model_variant(args.model_type).sam_channels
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
            if cls_name not in target_classes:
                continue

        instruction = extract_instruction(item)
        rgb = extract_rgb(item, args.rgb_indices)  # 用于把 mask resize 到统一尺寸

        torch.cuda.empty_cache()
        answer_text, pred_masks_np = run_inference(
            model,
            item,
            tokenizer,
            sam_channels=sam_channels,
            device=args.device,
            dtype=inference_dtype,
        )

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
                pred_bin = mask_from_logits(m).astype(np.uint8)
                mask_uint8 = pred_bin * 255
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
                valid = item[5].numpy() != 255
                if valid.shape != gt_mask.shape:
                    valid = cv2.resize(
                        valid.astype(np.uint8),
                        (gt_mask.shape[1], gt_mask.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                iou = compute_binary_metrics(pred_bin, gt_mask, valid_mask=valid)["iou"]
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
