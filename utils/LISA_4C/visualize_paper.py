"""
论文三类可视化实验脚本
======================

第一类 (--vis_type seg)：分割结果对比图
    支持任意数量模型并排对比，列数自动适配。
    布局：RGB 输入 | NIR 伪彩色 | GT Mask | 模型1 | 模型2 | … | 模型N

    ★ 高效策略：每个模型只加载一次，对全部目标样本批量推理后卸载，
      避免"每张图加载一次模型"导致的巨大开销。

第二类 (--vis_type heat)：注意力热力图
    并排展示：RGB 输入 | NIR 输入
              | SSN 旁路特征热力图 | 冻结 ViT 主干特征热力图

第三类 (--vis_type spca)：SPCA 波段注意力权重
    每个查询类别输出一张 (R/G/B/NIR) 条形图，直观展示 SPCA 的波段重标定效果

用法：
    cd utils/LISA_4C

    # 生成全部三类（推荐）
    python visualize_paper.py --vis_type all

    # 只生成分割对比图
    python visualize_paper.py --vis_type seg

    # 只生成热力图
    python visualize_paper.py --vis_type heat

    # 只生成 SPCA 权重图
    python visualize_paper.py --vis_type spca
"""

import argparse
import os
import sys

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import transformers
from peft import LoraConfig, get_peft_model
from PIL import Image

matplotlib.use("Agg")  # 服务器无 GUI 时必须

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from Npy4CJsonDataset import JsonPotsdamReasoningDataset  # noqa: E402
from model.llava import conversation as conversation_lib  # noqa: E402
from model.llava.mm_utils import tokenizer_image_token  # noqa: E402
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN  # noqa: E402

# ============================================================
# ★  用户配置区  ————— 按照实际路径修改 ————————————————————
# ============================================================
CFG = dict(
    # ---- 模型基础权重 ----
    base_version="/root/autodl-tmp/LISA/weight/LISA-7B-v1",
    sam_weight="/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth",
    vision_tower="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336",

    # ─────────────────────────────────────────────────────────
    # ★ 第一类对比图：模型列表（支持任意数量）
    #
    # 格式：list of (显示名称, model_class路径字符串, ckpt glob路径, 输入通道数)
    #
    # model_class路径字符串 示例：
    #   "model.LISA.LISAForCausalLM"              ← Baseline RGB
    #   "model.LISA_4C_abl_ssn.LISAForCausalLMSSNOnly"
    #   "model.LISA_4C_abl_spca.LISAForCausalLMSPCA"
    #   "model.LISA_4C_abl_mssb.LISAForCausalLMMSSB"
    #   "model.LISA_4C_abl_zgfm.LISAForCausalLMZGFM"
    #   "model.LISA_4C.LISAForCausalLM"           ← Full Spectral-LISA
    #
    # checkpoint glob 路径举例（* 匹配 global_stepXXXX）：
    #   "/root/autodl-tmp/runs/abl-ssn/ckpt_model/global_step*/pytorch_model.bin"
    # ─────────────────────────────────────────────────────────
    seg_models=[
        (
            "Baseline\n(LISA)",
            "model.LISA.LISAForCausalLM",
            "/root/autodl-tmp/runs/abl-baseline/ckpt_model/global_step*/pytorch_model.bin",
            3,   # RGB only
        ),
        (
            "+SSN",
            "model.LISA_4C_abl_ssn.LISAForCausalLMSSNOnly",
            "/root/autodl-tmp/runs/abl-ssn/ckpt_model/global_step*/pytorch_model.bin",
            4,
        ),
        (
            "+SPCA",
            "model.LISA_4C_abl_spca.LISAForCausalLMSPCA",
            "/root/autodl-tmp/runs/abl-spca/ckpt_model/global_step*/pytorch_model.bin",
            4,
        ),
        (
            "+MSSB",
            "model.LISA_4C_abl_mssb.LISAForCausalLMMSSB",
            "/root/autodl-tmp/runs/abl-mssb/ckpt_model/global_step*/pytorch_model.bin",
            4,
        ),
        (
            "+ZGFM",
            "model.LISA_4C_abl_zgfm.LISAForCausalLMZGFM",
            "/root/autodl-tmp/runs/abl-zgfm/ckpt_model/global_step*/pytorch_model.bin",
            4,
        ),
        (
            "Spectral-LISA\n(Ours)",
            "model.LISA_4C.LISAForCausalLM",
            "/root/autodl-tmp/runs/abl-full/ckpt_model/global_step*/pytorch_model.bin",
            4,
        ),
    ],

    # Full Spectral-LISA checkpoint（第二/三类可视化专用，单独指定）
    ckpt_spectral="/root/autodl-tmp/runs/lisa-potsdam-4c-json-v2/ckpt_model/global_step5300/pytorch_model.bin",

    # ---- 验证集 ----
    val_json="/root/autodl-tmp/data/SegImage_Output/step2_dataset_qwen_single_turn.json",
    val_base_dir="/root/autodl-tmp/data/SegImage_Output/",

    # ---- 输出目录 ----
    out_dir="/root/autodl-tmp/vis_paper",

    # ---- 第一类：每类自动搜索前 N 张 ----
    seg_samples={
        "low vegetation":      None,
        "tree":                None,
        "building":            None,
        "impervious surfaces": None,
    },
    seg_max_per_class=3,   # 每类最多生成几张对比图

    # ---- 第二类：热力图样本（优先选植被类，NIR 判别性强）----
    heat_samples={
        "tree":           None,
        "low vegetation": None,
    },
    heat_max_per_class=2,

    # ---- 第三类：SPCA 权重采样 ----
    spca_classes=["low vegetation", "tree", "building", "impervious surfaces", "car"],
    spca_n_samples=20,
    band_names=["R", "G", "B", "NIR"],
)
# ============================================================


# ────────────────────────────────────────────────────────────
# 工具：解析 glob 路径找到实际 ckpt 文件
# ────────────────────────────────────────────────────────────
def _resolve_ckpt(path_pattern: str) -> str | None:
    if path_pattern is None:
        return None
    import glob
    matches = sorted(glob.glob(path_pattern))
    if not matches:
        print(f"  [WARN] 找不到 checkpoint: {path_pattern}")
        return None
    return matches[-1]  # 取最新一个


# ────────────────────────────────────────────────────────────
# 工具：加载 Tokenizer（所有模型共用）
# ────────────────────────────────────────────────────────────
def build_tokenizer():
    tok = transformers.AutoTokenizer.from_pretrained(
        CFG["base_version"], cache_dir=None, model_max_length=512,
        padding_side="right", use_fast=False,
    )
    tok.pad_token = tok.unk_token
    tok.add_tokens("[SEG]")
    tok.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
    return tok


# ────────────────────────────────────────────────────────────
# 工具：加载任意 LISA 变体模型
# ────────────────────────────────────────────────────────────
def load_model(model_cls, ckpt_path: str, tokenizer, sam_in_channels: int = 4):
    """
    通用模型加载器。
    model_cls : LISAForCausalLM 类（来自不同 model/ 文件）
    ckpt_path : pytorch_model.bin 路径
    sam_in_channels : 3 = RGB-only baseline, 4 = 4-channel variants
    """
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    model_args = dict(
        train_mask_decoder=True,
        out_dim=256,
        seg_token_idx=seg_token_idx,
        vision_pretrained=CFG["sam_weight"],
        vision_tower=CFG["vision_tower"],
        use_mm_start_end=True,
        sam_in_channels=sam_in_channels,
    )
    model = model_cls.from_pretrained(
        CFG["base_version"], torch_dtype=torch.bfloat16,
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

    print(f"  加载权重: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    if "module" in state:
        state = state["module"]
    model.load_state_dict(state, strict=False)
    model = model.cuda().bfloat16().eval()
    return model


# ────────────────────────────────────────────────────────────
# 工具：准备推理数据
# ────────────────────────────────────────────────────────────
def prep_item(item, tokenizer, n_channels=4):
    """把 dataset[i] 整理成模型 evaluate() 所需的输入。"""
    conversations_raw = item[3][0]
    replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    conv_text = conversations_raw.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
    conv = conversation_lib.default_conversation.copy()
    parts = conv_text.split(conv.roles[1] + ": ")
    prompt = parts[0] + conv.roles[1] + ": "

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()

    # SAM 输入：4 通道截取 n_channels
    img_4ch = item[1].unsqueeze(0).bfloat16().cuda()
    if n_channels == 3:
        images = img_4ch[:, :3, :, :]
    else:
        images = img_4ch

    images_clip = item[2].unsqueeze(0).bfloat16().cuda()
    resize_list = [item[6]]
    original_size_list = [item[5].shape]

    return images, images_clip, input_ids, resize_list, original_size_list


# ────────────────────────────────────────────────────────────
# 工具：推理 → 二值 mask numpy [H, W]
# ────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, item, tokenizer, n_channels=4, vis_prefix=None):
    images, images_clip, input_ids, resize_list, orig_size_list = prep_item(
        item, tokenizer, n_channels=n_channels
    )
    output_ids, pred_masks = model.evaluate(
        images_clip=images_clip,
        images=images,
        input_ids=input_ids,
        resize_list=resize_list,
        original_size_list=orig_size_list,
        max_new_tokens=32,
        tokenizer=tokenizer,
        vis_save_path=vis_prefix,
    )
    if pred_masks and len(pred_masks) > 0:
        mask = pred_masks[0].float().cpu().numpy()
        if mask.ndim == 3:
            mask = mask[0]
        return (mask > 0.5).astype(np.uint8)
    return None


# ────────────────────────────────────────────────────────────
# 工具：从 4-channel tensor 提取 RGB 与 NIR 用于可视化
# ────────────────────────────────────────────────────────────
def extract_rgb_nir(item):
    """
    返回归一化到 [0,1] 的 numpy 数组：
        rgb : [H, W, 3]  float32
        nir : [H, W]     float32
    """
    img = item[1].float().cpu()  # [4, H, W]

    def _norm(t):
        mn, mx = t.min(), t.max()
        return ((t - mn) / (mx - mn + 1e-8)).numpy()

    rgb = np.transpose(_norm(img[:3]), (1, 2, 0))  # [H, W, 3]
    nir = _norm(img[3])                             # [H, W]
    return rgb, nir


# ────────────────────────────────────────────────────────────
# 工具：NIR 灰度 → 伪彩色（绿植感强）
# ────────────────────────────────────────────────────────────
def nir_pseudocolor(nir: np.ndarray) -> np.ndarray:
    """nir [H,W] float → [H,W,3] uint8 伪彩色"""
    nir_uint8 = (nir * 255).astype(np.uint8)
    colored = cv2.applyColorMap(nir_uint8, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


# ────────────────────────────────────────────────────────────
# 工具：mask 叠加到 RGB 底图
# ────────────────────────────────────────────────────────────
def overlay_mask(rgb, mask, color=(255, 80, 0), alpha=0.5):
    """
    rgb   : [H, W, 3] float [0,1] 或 uint8
    mask  : [H, W]  binary 0/1
    返回  : [H, W, 3] uint8
    """
    base = (rgb * 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb.copy()
    overlay = base.copy()
    overlay[mask == 1] = color
    return (alpha * overlay + (1 - alpha) * base).astype(np.uint8)


# ============================================================
#  第一类：分割结果对比图（支持任意数量模型）
# ============================================================

def _import_class(dotted_path: str):
    """
    动态导入类，例如 "model.LISA_4C.LISAForCausalLM"
    → from model.LISA_4C import LISAForCausalLM
    """
    module_path, cls_name = dotted_path.rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)


def visualize_seg_comparison(dataset, tokenizer, out_dir):
    """
    高效多模型分割对比图生成器。

    策略：
        外层循环 = 模型  →  每个模型只加载一次
        内层循环 = 样本  →  对全部目标样本批量推理，缓存结果
        最后一次性组图   →  所有模型预测 + 输入/GT 合并为一张图

    输出：
        vis_paper/seg_comparison/<class>_rank<r>_idx<i>.pdf
        每张图 = 1行 × (3 + N_models) 列
            [RGB | NIR | GT | 模型1 | 模型2 | … | 模型N]
    """
    print("\n" + "=" * 60)
    print("  第一类：分割结果对比图")
    print("=" * 60)

    save_dir = os.path.join(out_dir, "seg_comparison")
    os.makedirs(save_dir, exist_ok=True)

    model_cfgs = CFG["seg_models"]   # list of (name, cls_path, ckpt_glob, n_ch)
    print(f"  待对比模型数量: {len(model_cfgs)}")
    for name, cls_path, ckpt_glob, n_ch in model_cfgs:
        ckpt = _resolve_ckpt(ckpt_glob)
        status = "✓" if ckpt else "✗ 未找到"
        print(f"    {name.replace(chr(10),' '):<30} {status}")

    # ── 1. 收集各类别目标样本 index ──────────────────────────
    target_classes = list(CFG["seg_samples"].keys())
    class_to_indices: dict[str, list[int]] = {c: [] for c in target_classes}
    for idx in range(len(dataset)):
        item = dataset[idx]
        cls  = str(item[8][0] if isinstance(item[8], list) else item[8])
        conv = item[3][0]
        if cls in class_to_indices and cls.lower() in conv.lower():
            class_to_indices[cls].append(idx)

    # 截断到 seg_max_per_class
    max_n = CFG["seg_max_per_class"]
    sample_indices_all: list[int] = []
    for cls_name, indices in class_to_indices.items():
        chosen = indices[:max_n]
        class_to_indices[cls_name] = chosen
        sample_indices_all.extend(chosen)
        print(f"  类别 '{cls_name}': 找到 {len(indices)} 张，取前 {len(chosen)} 张")

    if not sample_indices_all:
        print("  [WARN] 没有找到任何目标样本，跳过第一类可视化")
        return

    # ── 2. 预先提取输入图像 & GT（只读一次 dataset）──────────
    # cache: idx → (rgb, nir, gt_mask)
    input_cache: dict[int, tuple] = {}
    for idx in sample_indices_all:
        item = dataset[idx]
        rgb, nir = extract_rgb_nir(item)
        gt  = (item[4][0].numpy() > 0.5).astype(np.uint8)
        input_cache[idx] = (rgb, nir, gt)

    # ── 3. 逐模型推理（每模型只加载一次）──────────────────────
    # pred_cache[model_name][idx] = binary_mask or None
    pred_cache: dict[str, dict[int, np.ndarray | None]] = {}

    for model_name, cls_path, ckpt_glob, n_ch in model_cfgs:
        ckpt = _resolve_ckpt(ckpt_glob)
        display_name = model_name.replace("\n", " ")

        if ckpt is None:
            print(f"\n  [SKIP] {display_name} — checkpoint 未找到，用空白占位")
            pred_cache[model_name] = {idx: None for idx in sample_indices_all}
            continue

        print(f"\n  ▶ 加载模型: {display_name}")
        model_cls = _import_class(cls_path)
        model     = load_model(model_cls, ckpt, tokenizer, sam_in_channels=n_ch)

        preds: dict[int, np.ndarray | None] = {}
        for idx in sample_indices_all:
            item = dataset[idx]
            mask = predict(model, item, tokenizer, n_channels=n_ch)
            preds[idx] = mask
            print(f"    idx={idx:5d}  {'OK' if mask is not None else 'FAIL'}")

        pred_cache[model_name] = preds
        del model
        torch.cuda.empty_cache()
        print(f"  ◀ {display_name} 推理完毕，已释放显存")

    # ── 4. 组图并保存 ─────────────────────────────────────────
    print("\n  开始组图...")
    model_names_ordered = [cfg[0] for cfg in model_cfgs]

    for cls_name, indices in class_to_indices.items():
        for rank, idx in enumerate(indices):
            rgb, nir, gt = input_cache[idx]
            model_preds  = [pred_cache[mn].get(idx) for mn in model_names_ordered]
            display_names = [cfg[0] for cfg in model_cfgs]

            save_path = os.path.join(
                save_dir,
                f"{cls_name.replace(' ', '_')}_rank{rank}_idx{idx}.pdf",
            )
            _draw_seg_panel_dynamic(
                rgb=rgb, nir=nir, gt_mask=gt,
                model_preds=model_preds,
                model_names=display_names,
                cls_name=cls_name,
                save_path=save_path,
            )

    print(f"\n  ✅ 分割对比图已保存到: {save_dir}")


def _draw_seg_panel_dynamic(
    rgb: np.ndarray,
    nir: np.ndarray,
    gt_mask: np.ndarray,
    model_preds: list,
    model_names: list,
    cls_name: str,
    save_path: str,
):
    """
    动态列数对比图。
        列 0       : RGB Input
        列 1       : NIR Pseudo-Color
        列 2       : GT Mask
        列 3…3+N-1 : 各模型预测结果（N = len(model_preds)）

    图像尺寸随列数自动缩放，保证单图不过宽。
    """
    n_models = len(model_preds)
    n_cols   = 3 + n_models

    # 固定每列宽度 3.5 英寸，行高 3.5 英寸
    col_w = 3.5
    fig, axes = plt.subplots(1, n_cols, figsize=(col_w * n_cols, col_w + 0.6))

    # ── 固定列：输入 + GT ──
    fixed_panels = [
        ("RGB Input",        (rgb * 255).astype(np.uint8)),
        ("NIR Pseudo-Color", nir_pseudocolor(nir)),
        ("GT Mask",          _mask_vis(gt_mask)),
    ]
    for ax, (title, img) in zip(axes[:3], fixed_panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=4)
        ax.axis("off")

    # ── 模型预测列 ──
    for ax, name, pred in zip(axes[3:], model_names, model_preds):
        panel = _mask_vis(pred) if pred is not None else _empty_panel(rgb)
        ax.imshow(panel)
        # 最后一列用红色标题，突出本文方法
        is_ours = "Ours" in name or "Spectral-LISA" in name
        color   = "#CC0000" if is_ours else "black"
        weight  = "bold"    if is_ours else "normal"
        ax.set_title(name, fontsize=10, fontweight=weight, color=color, pad=4)
        ax.axis("off")

    fig.suptitle(f"Query Class: {cls_name}", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(pad=0.3)
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"    → {os.path.basename(save_path)}")


def _mask_vis(mask: np.ndarray) -> np.ndarray:
    """将二值 mask 可视化为黑底白前景的灰度图 [H,W,3]"""
    gray = (mask * 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _empty_panel(rgb: np.ndarray) -> np.ndarray:
    """占位空白图（checkpoint 缺失时使用）"""
    h, w = rgb.shape[:2]
    panel = np.full((h, w, 3), 200, dtype=np.uint8)
    return panel


# ============================================================
#  第二类：注意力热力图（SSN 旁路 vs ViT 主干）
# ============================================================
def visualize_attention_heatmap(dataset, tokenizer, out_dir):
    """
    对每个指定类别，生成 4-panel 热力图：
        [RGB 输入 | NIR 伪彩色 | SSN 旁路特征热图 | ViT 主干特征热图]

    核心机制：在 model.evaluate() 之外手动注册 forward hook，
    直接获取 numpy 特征张量，组合成论文级别的图。
    """
    print("\n" + "=" * 60)
    print("  第二类：注意力热力图")
    print("=" * 60)

    ckpt_s = _resolve_ckpt(CFG["ckpt_spectral"])
    if ckpt_s is None:
        print("  [SKIP] 未找到 Spectral-LISA checkpoint，跳过热力图")
        return

    save_dir = os.path.join(out_dir, "attention_heatmap")
    os.makedirs(save_dir, exist_ok=True)

    from model.LISA_4C import LISAForCausalLM as LISASpectral
    model = load_model(LISASpectral, ckpt_s, tokenizer, sam_in_channels=4)

    # ---- 搜集目标样本 ----
    target_classes = list(CFG["heat_samples"].keys())
    class_to_indices = {c: [] for c in target_classes}
    for idx in range(len(dataset)):
        item = dataset[idx]
        cls = str(item[8][0] if isinstance(item[8], list) else item[8])
        conv = item[3][0]
        if cls in class_to_indices and cls.lower() in conv.lower():
            class_to_indices[cls].append(idx)

    for cls_name, indices in class_to_indices.items():
        if not indices:
            continue
        n = min(CFG["heat_max_per_class"], len(indices))
        print(f"\n  类别: {cls_name}  →  取前 {n} 张")

        for rank, idx in enumerate(indices[:n]):
            item = dataset[idx]
            rgb, nir = extract_rgb_nir(item)

            # ---- 注册外部 hook 采集特征 ----
            side_feats, vit_feats = [], []

            def _side_hook(m, inp, out):
                # multi_scale_spectral 输出 [B, 256, H/16, W/16]
                side_feats.append(out.detach().cpu().float())

            def _vit_hook(m, inp, out):
                # ViT block 输出 [B, N, C] 或 [B, H, W, C]
                if isinstance(out, (tuple, list)):
                    vit_feats.append(out[0].detach().cpu().float())
                else:
                    vit_feats.append(out.detach().cpu().float())

            enc = model.model.visual_model.image_encoder
            h1 = enc.side_network.multi_scale_spectral.register_forward_hook(_side_hook)
            h2 = enc.original_encoder.blocks[-1].register_forward_hook(_vit_hook)

            images, images_clip, input_ids, resize_list, orig_size_list = \
                prep_item(item, tokenizer, n_channels=4)

            with torch.no_grad():
                _, pred_masks = model.evaluate(
                    images_clip=images_clip,
                    images=images,
                    input_ids=input_ids,
                    resize_list=resize_list,
                    original_size_list=orig_size_list,
                    max_new_tokens=32,
                    tokenizer=tokenizer,
                    vis_save_path=None,   # 不用内置保存，自己控制
                )

            h1.remove(); h2.remove()

            # ---- 生成热力图 ----
            side_hmap = _feat_to_heatmap(side_feats[0]) if side_feats else None
            vit_hmap  = _feat_to_heatmap(vit_feats[0])  if vit_feats  else None
            pred_mask = None
            if pred_masks and len(pred_masks) > 0:
                m = pred_masks[0].float().cpu().numpy()
                pred_mask = (m[0] if m.ndim == 3 else m) > 0.5

            _draw_heatmap_panel(
                rgb=rgb, nir=nir,
                side_hmap=side_hmap,
                vit_hmap=vit_hmap,
                pred_mask=pred_mask,
                cls_name=cls_name,
                save_path=os.path.join(
                    save_dir, f"{cls_name.replace(' ','_')}_rank{rank}_idx{idx}.pdf"
                ),
            )

    del model
    torch.cuda.empty_cache()
    print(f"\n  ✅ 热力图已保存到: {save_dir}")


def _feat_to_heatmap(feat: torch.Tensor) -> np.ndarray:
    """
    将特征张量压缩为单通道热力图 numpy [H, W]，归一化到 [0,1]。
    支持输入形状：
        [B, C, H, W]  →  CNN 旁路输出
        [B, N, C]     →  ViT token 序列（N = H*W + 1，去掉 cls token）
        [B, H, W, C]  →  ViT window attention 输出
    """
    f = feat[0]  # 取 batch 第一个

    if f.ndim == 3 and f.shape[0] < f.shape[-1]:
        # [C, H, W]：CNN 输出
        hm = f.mean(dim=0).numpy()
    elif f.ndim == 2:
        # [N, C]：ViT token，N = 64*64+1 或 64*64
        n = f.shape[0]
        side = int(n ** 0.5)
        if side * side == n:
            hm = f.mean(dim=-1).reshape(side, side).numpy()
        else:
            hm = f[1:].mean(dim=-1).reshape(int((n - 1) ** 0.5), -1).numpy()
    elif f.ndim == 3 and f.shape[-1] > f.shape[0]:
        # [H, W, C]：ViT window attention 输出
        hm = f.mean(dim=-1).numpy()
    else:
        hm = f.mean(dim=0).numpy() if f.ndim > 2 else f.numpy()

    # 归一化
    hm = np.maximum(hm, 0)
    hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
    return hm.astype(np.float32)


def _apply_colormap(heatmap: np.ndarray) -> np.ndarray:
    """heatmap [H,W] float → [H,W,3] uint8 伪彩色"""
    hm_uint8 = (heatmap * 255).astype(np.uint8)
    colored = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def _draw_heatmap_panel(rgb, nir, side_hmap, vit_hmap, pred_mask,
                        cls_name, save_path):
    """
    绘制 2 行 × 3 列的热力图论文图：
        Row 1: RGB 输入 | NIR 伪彩色 | 预测掩码
        Row 2: SSN 旁路热力图（叠加 RGB）| ViT 主干热力图（叠加 RGB）| 差异图
    """
    H, W = rgb.shape[:2]

    # 准备各面板
    rgb_uint8 = (rgb * 255).astype(np.uint8)
    nir_color = nir_pseudocolor(nir)
    pred_vis  = _mask_vis(pred_mask) if pred_mask is not None else _empty_panel(rgb)

    # 热力图上采样到原图尺寸
    def _upscale_hm(hm):
        if hm is None:
            return np.zeros((H, W), dtype=np.float32)
        return cv2.resize(hm, (W, H), interpolation=cv2.INTER_LINEAR)

    side_hm_up = _upscale_hm(side_hmap)
    vit_hm_up  = _upscale_hm(vit_hmap)

    side_color = _apply_colormap(side_hm_up)
    vit_color  = _apply_colormap(vit_hm_up)

    # 热力图 × 0.5 + 原图 × 0.5 叠加
    def _blend(color_hm):
        return np.clip(color_hm * 0.5 + rgb_uint8 * 0.5, 0, 255).astype(np.uint8)

    side_blend = _blend(side_color)
    vit_blend  = _blend(vit_color)

    # 差异图：SSN 激活更强的区域用暖色标出
    diff = np.clip(side_hm_up - vit_hm_up, 0, 1)
    diff_color = _apply_colormap(diff)

    titles = ["RGB Input", "NIR Pseudo-Color", "Prediction",
              "SSN Side-Net Activation", "ViT Backbone Activation", "SSN − ViT (Δ)"]
    panels = [rgb_uint8, nir_color, pred_vis,
              side_blend, vit_blend, diff_color]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, img, title in zip(axes.flat, panels, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"Attention Heatmap — Query: {cls_name}", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"      → 已保存: {os.path.basename(save_path)}")


# ============================================================
#  第三类：SPCA 波段注意力权重条形图
# ============================================================
def visualize_spca_weights(dataset, tokenizer, out_dir):
    """
    对每个类别采样多张图像，收集 SpectralChannelAttention.current_attn，
    取均值后绘制 (R/G/B/NIR) 条形图，论文图 3 / 补充材料。
    """
    print("\n" + "=" * 60)
    print("  第三类：SPCA 波段注意力权重条形图")
    print("=" * 60)

    ckpt_s = _resolve_ckpt(CFG["ckpt_spectral"])
    if ckpt_s is None:
        print("  [SKIP] 未找到 Spectral-LISA checkpoint，跳过 SPCA 权重图")
        return

    save_dir = os.path.join(out_dir, "spca_weights")
    os.makedirs(save_dir, exist_ok=True)

    from model.LISA_4C import LISAForCausalLM as LISASpectral
    model = load_model(LISASpectral, ckpt_s, tokenizer, sam_in_channels=4)

    # 获取 SPCA 模块的引用
    spca_module = model.model.visual_model.image_encoder.side_network.spectral_attn

    target_classes = CFG["spca_classes"]
    band_names = CFG["band_names"]

    # ---- 搜集各类别样本 index ----
    class_to_indices = {c: [] for c in target_classes}
    for idx in range(len(dataset)):
        item = dataset[idx]
        cls = str(item[8][0] if isinstance(item[8], list) else item[8])
        conv = item[3][0]
        if cls in class_to_indices and cls.lower() in conv.lower():
            class_to_indices[cls].append(idx)

    class_avg_weights = {}   # cls_name → [n_bands] 均值

    for cls_name, indices in class_to_indices.items():
        if not indices:
            print(f"  [SKIP] 找不到类别 '{cls_name}'")
            continue

        n = min(CFG["spca_n_samples"], len(indices))
        all_weights = []

        for idx in indices[:n]:
            item = dataset[idx]
            images, images_clip, input_ids, resize_list, orig_size_list = \
                prep_item(item, tokenizer, n_channels=4)

            with torch.no_grad():
                model.evaluate(
                    images_clip=images_clip,
                    images=images,
                    input_ids=input_ids,
                    resize_list=resize_list,
                    original_size_list=orig_size_list,
                    max_new_tokens=32,
                    tokenizer=tokenizer,
                    vis_save_path=None,
                )

            # current_attn：SpectralChannelAttention 每次 forward 后更新
            if hasattr(spca_module, "current_attn"):
                w = spca_module.current_attn.float().cpu().numpy()  # [n_bands]
                all_weights.append(w)

        if not all_weights:
            print(f"  [WARN] '{cls_name}' 未采集到 SPCA 权重（可能模块已被 Identity 替换）")
            continue

        avg_w = np.mean(all_weights, axis=0)  # [n_bands]
        class_avg_weights[cls_name] = avg_w
        print(f"  {cls_name}:  " + "  ".join(
            f"{b}={v:.3f}" for b, v in zip(band_names, avg_w)
        ))

    if not class_avg_weights:
        print("  [WARN] 无有效 SPCA 权重，跳过绘图")
        del model; torch.cuda.empty_cache()
        return

    # ---- 绘图 ----
    # 方案 A：每个类别单独一张条形图（便于放到 appendix）
    _draw_spca_per_class(class_avg_weights, band_names,
                         save_dir=os.path.join(save_dir, "per_class"))

    # 方案 B：所有类别合并到一张分组条形图（主图 Figure）
    _draw_spca_grouped(class_avg_weights, band_names,
                       save_path=os.path.join(save_dir, "spca_all_classes.pdf"))

    del model
    torch.cuda.empty_cache()
    print(f"\n  ✅ SPCA 权重图已保存到: {save_dir}")


def _draw_spca_per_class(class_weights: dict, band_names: list, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    for cls_name, weights in class_weights.items():
        n = len(weights)
        x = np.arange(n)
        mean_w = weights.mean()
        colors = ["#E8593C" if w > mean_w else "#5DCAA5" for w in weights]

        fig, ax = plt.subplots(figsize=(max(4, n * 1.2), 4))
        bars = ax.bar(band_names, weights, color=colors, edgecolor="white",
                      linewidth=0.8, width=0.6)
        ax.axhline(mean_w, color="#888888", linestyle="--",
                   linewidth=1.0, label=f"mean={mean_w:.3f}")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Attention Weight", fontsize=11)
        ax.set_title(f"SPCA Band Weights — {cls_name}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        for bar, w in zip(bars, weights):
            ax.text(bar.get_x() + bar.get_width() / 2, w + 0.025,
                    f"{w:.3f}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        fname = os.path.join(save_dir, f"spca_{cls_name.replace(' ','_')}.pdf")
        plt.savefig(fname, bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"      → {os.path.basename(fname)}")


def _draw_spca_grouped(class_weights: dict, band_names: list, save_path: str):
    """
    分组条形图：x 轴是波段，每组内不同颜色代表不同类别。
    便于一眼看出 NIR 在植被类中权重更高。
    """
    classes = list(class_weights.keys())
    n_bands = len(band_names)
    n_cls   = len(classes)
    x       = np.arange(n_bands)
    width   = 0.8 / n_cls

    cmap = plt.cm.get_cmap("tab10", n_cls)
    fig, ax = plt.subplots(figsize=(max(8, n_bands * 2), 5))

    for ci, cls_name in enumerate(classes):
        offsets = x + (ci - n_cls / 2 + 0.5) * width
        weights = class_weights[cls_name]
        bars = ax.bar(offsets, weights, width=width * 0.9,
                      color=cmap(ci), alpha=0.85, label=cls_name,
                      edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(band_names, fontsize=12)
    ax.set_ylabel("SPCA Attention Weight", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title("SPCA Band Attention Weights by Category", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"      → {os.path.basename(save_path)}")


# ============================================================
#  主入口
# ============================================================
# ============================================================
#  第一类辅助：两阶段缓存机制（解决 ckpt 无法同时保留问题）
# ============================================================

def _seg_cache_dir(out_dir: str) -> str:
    return os.path.join(out_dir, "seg_cache")


def _collect_and_cache_inputs(dataset, out_dir: str) -> list[int]:
    """
    扫描 dataset，收集目标样本 index，并将 RGB / NIR / GT 保存为 .npy。
    幂等：已存在则跳过，可重复调用。
    返回所有目标 index 列表（有序）。
    """
    import json

    cache_dir   = _seg_cache_dir(out_dir)
    inputs_dir  = os.path.join(cache_dir, "_inputs")
    os.makedirs(inputs_dir, exist_ok=True)

    target_classes = list(CFG["seg_samples"].keys())
    max_n = CFG["seg_max_per_class"]

    class_to_indices: dict[str, list[int]] = {c: [] for c in target_classes}
    for idx in range(len(dataset)):
        item = dataset[idx]
        cls  = str(item[8][0] if isinstance(item[8], list) else item[8])
        conv = item[3][0]
        if cls in class_to_indices and cls.lower() in conv.lower():
            class_to_indices[cls].append(idx)

    all_indices: list[int] = []
    meta = {}   # idx → cls_name

    for cls_name, indices in class_to_indices.items():
        chosen = indices[:max_n]
        for idx in chosen:
            all_indices.append(idx)
            meta[str(idx)] = cls_name

            rgb_path = os.path.join(inputs_dir, f"{idx}_rgb.npy")
            nir_path = os.path.join(inputs_dir, f"{idx}_nir.npy")
            gt_path  = os.path.join(inputs_dir, f"{idx}_gt.npy")

            if not (os.path.exists(rgb_path) and
                    os.path.exists(nir_path) and
                    os.path.exists(gt_path)):
                item = dataset[idx]
                rgb, nir = extract_rgb_nir(item)
                gt       = (item[4][0].numpy() > 0.5).astype(np.uint8)
                np.save(rgb_path, rgb)
                np.save(nir_path, nir)
                np.save(gt_path,  gt)

    # 保存 meta（idx → cls_name）供 compose 阶段读取
    meta_path = os.path.join(cache_dir, "_meta.json")
    with open(meta_path, "w") as f:
        json.dump({"indices": all_indices, "idx_to_cls": meta}, f, indent=2)

    print(f"  输入缓存已准备：{len(all_indices)} 个样本 → {inputs_dir}")
    return all_indices


def seg_predict_one_model(dataset, tokenizer, model_idx: int, out_dir: str):
    """
    Stage 1：对 CFG['seg_models'][model_idx] 运行推理，
    将预测 mask 缓存为 .npy 文件，然后释放模型。

    存储目录：<out_dir>/seg_cache/<model_slug>/
    文件命名：<idx>.npy  （uint8 二值 mask）
    """
    import json

    cfg_entry   = CFG["seg_models"][model_idx]
    name, cls_path, ckpt_glob, n_ch = cfg_entry
    slug        = name.replace("\n", "").replace(" ", "_").replace("(", "").replace(")", "")
    display     = name.replace("\n", " ")

    print(f"\n{'='*60}")
    print(f"  Stage-predict  model_idx={model_idx}  [{display}]")
    print(f"{'='*60}")

    # 先确保输入缓存就绪
    all_indices = _collect_and_cache_inputs(dataset, out_dir)

    cache_dir  = _seg_cache_dir(out_dir)
    model_dir  = os.path.join(cache_dir, slug)
    os.makedirs(model_dir, exist_ok=True)

    # 记录模型名称映射（slug → display name）
    names_path = os.path.join(cache_dir, "_model_names.json")
    names_map  = {}
    if os.path.exists(names_path):
        with open(names_path) as f:
            names_map = json.load(f)
    names_map[slug] = name   # 保留换行符供显示使用
    with open(names_path, "w") as f:
        json.dump(names_map, f, indent=2)

    # 检查哪些 idx 还没预测
    todo = [i for i in all_indices
            if not os.path.exists(os.path.join(model_dir, f"{i}.npy"))]

    if not todo:
        print(f"  [{display}] 全部 {len(all_indices)} 个样本已有缓存，跳过推理")
        return

    ckpt = _resolve_ckpt(ckpt_glob)
    if ckpt is None:
        print(f"  [WARN] 找不到 checkpoint，为所有样本写入空白占位")
        for idx in todo:
            # 用全零 mask 占位，compose 阶段显示为灰色空白
            sample_path = os.path.join(model_dir, f"{idx}.npy")
            np.save(sample_path, np.array([], dtype=np.uint8))  # 空数组=占位
        return

    print(f"  加载模型权重: {ckpt}")
    model_cls = _import_class(cls_path)
    model     = load_model(model_cls, ckpt, tokenizer, sam_in_channels=n_ch)

    for idx in todo:
        item = dataset[idx]
        mask = predict(model, item, tokenizer, n_channels=n_ch)
        save_path = os.path.join(model_dir, f"{idx}.npy")
        if mask is not None:
            np.save(save_path, mask.astype(np.uint8))
        else:
            np.save(save_path, np.array([], dtype=np.uint8))
        print(f"    idx={idx:5d}  {'OK' if mask is not None else 'FAIL'}")

    del model
    torch.cuda.empty_cache()
    print(f"\n  ✅ [{display}] 推理完毕，mask 已缓存到 {model_dir}")
    print(f"     现在可以安全删除该模型的 checkpoint！")


def seg_compose_from_cache(out_dir: str):
    """
    Stage 2：读取所有已缓存的预测 mask，组合成对比图。
    不加载任何模型权重。
    """
    import json

    print(f"\n{'='*60}")
    print(f"  Stage-compose  （从缓存组图，无需 checkpoint）")
    print(f"{'='*60}")

    cache_dir   = _seg_cache_dir(out_dir)
    inputs_dir  = os.path.join(cache_dir, "_inputs")
    meta_path   = os.path.join(cache_dir, "_meta.json")
    names_path  = os.path.join(cache_dir, "_model_names.json")

    if not os.path.exists(meta_path):
        print("  [ERROR] 找不到输入缓存，请先运行 --stage predict")
        return
    if not os.path.exists(names_path):
        print("  [ERROR] 找不到模型名称缓存，请先运行 --stage predict")
        return

    with open(meta_path)  as f: meta      = json.load(f)
    with open(names_path) as f: names_map = json.load(f)  # slug → display_name

    all_indices = meta["indices"]
    idx_to_cls  = meta["idx_to_cls"]

    # 按 CFG 中定义的顺序排列模型（保证图中列顺序一致）
    ordered_slugs = []
    ordered_names = []
    for cfg_entry in CFG["seg_models"]:
        name = cfg_entry[0]
        slug = name.replace("\n","").replace(" ","_").replace("(","").replace(")","")
        model_dir = os.path.join(cache_dir, slug)
        ordered_slugs.append(slug)
        ordered_names.append(name)
        if not os.path.exists(model_dir):
            print(f"  [WARN] {name.replace(chr(10),' ')} 尚无预测缓存，该列显示为空白")

    save_dir = os.path.join(out_dir, "seg_comparison")
    os.makedirs(save_dir, exist_ok=True)

    for idx in all_indices:
        cls_name = idx_to_cls.get(str(idx), "unknown")

        # 读输入
        rgb = np.load(os.path.join(inputs_dir, f"{idx}_rgb.npy"))
        nir = np.load(os.path.join(inputs_dir, f"{idx}_nir.npy"))
        gt  = np.load(os.path.join(inputs_dir, f"{idx}_gt.npy"))

        # 读各模型预测
        model_preds = []
        for slug in ordered_slugs:
            mask_path = os.path.join(cache_dir, slug, f"{idx}.npy")
            if os.path.exists(mask_path):
                arr = np.load(mask_path)
                model_preds.append(arr if arr.size > 0 else None)
            else:
                model_preds.append(None)   # 该模型尚未预测此样本

        # 计算该样本在同类中的排名（rank）
        same_cls_indices = [i for i in all_indices if idx_to_cls.get(str(i)) == cls_name]
        rank = same_cls_indices.index(idx)

        save_path = os.path.join(
            save_dir,
            f"{cls_name.replace(' ','_')}_rank{rank}_idx{idx}.pdf"
        )
        _draw_seg_panel_dynamic(
            rgb=rgb, nir=nir, gt_mask=gt,
            model_preds=model_preds,
            model_names=ordered_names,
            cls_name=cls_name,
            save_path=save_path,
        )

    print(f"\n  ✅ 组图完成！已保存到: {save_dir}")
    print(f"     共生成 {len(all_indices)} 张对比图")


def main():
    parser = argparse.ArgumentParser(description="论文可视化实验脚本")
    parser.add_argument("--vis_type", default="seg",
                        choices=["all", "seg", "heat", "spca"],
                        help="选择生成哪类可视化图")

    # ── 第一类分割图专用：两阶段模式 ──────────────────────────
    parser.add_argument(
        "--stage", default="full",
        choices=["full", "predict", "compose"],
        help=(
            "full    : 一次性完成（需要所有 ckpt 同时存在）\n"
            "predict : 只运行推理并缓存 mask（每次指定一个模型）\n"
            "compose : 从缓存组图，不需要任何 ckpt"
        ),
    )
    parser.add_argument(
        "--model_idx", type=int, default=None,
        help="--stage predict 时使用：CFG['seg_models'] 中的模型序号（从 0 开始）",
    )
    args = parser.parse_args()

    out_dir = CFG["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # ── compose 阶段不需要 dataset / tokenizer ─────────────────
    if args.stage == "compose":
        seg_compose_from_cache(out_dir)
        return

    # ── 其余阶段需要 dataset & tokenizer ──────────────────────
    print("=> 初始化 Tokenizer ...")
    tokenizer = build_tokenizer()

    print("=> 加载验证集 Dataset ...")
    dataset = JsonPotsdamReasoningDataset(
        json_path=CFG["val_json"],
        base_dir=CFG["val_base_dir"],
        tokenizer=tokenizer,
        vision_tower=CFG["vision_tower"],
        image_size=1024,
        clip_image_size=336,
        rgb_indices=[0, 1, 2],
    )
    print(f"   验证集大小: {len(dataset)} 样本")

    # ── predict 阶段：单模型推理 ────────────────────────────────
    if args.stage == "predict":
        if args.model_idx is None:
            parser.error("--stage predict 需要同时指定 --model_idx")
        seg_predict_one_model(dataset, tokenizer, args.model_idx, out_dir)
        return

    # ── full 阶段：一次性（需要所有 ckpt）──────────────────────
    if args.vis_type in ("all", "seg"):
        visualize_seg_comparison(dataset, tokenizer, out_dir)

    if args.vis_type in ("all", "heat"):
        visualize_attention_heatmap(dataset, tokenizer, out_dir)

    if args.vis_type in ("all", "spca"):
        visualize_spca_weights(dataset, tokenizer, out_dir)

    print("\n" + "=" * 60)
    print(f"  全部可视化完成！输出目录: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
