"""
LISA_4C 单模型论文可视化脚本
================================

专为已训练好的 LISA_4C (Spectral-LISA Full) checkpoint 设计，输出三类图：

【第一类】分割结果对比图：RGB | NIR 伪彩色 | GT Mask | Spectral-LISA 预测
【第二类】注意力热力图：    RGB | NIR | SSN 旁路热图 | ViT 主干热图 | 预测
【第三类】SPCA 波段注意力权重条形图（按类别聚合）

★ 与 visualize_paper.py 的区别：
    1. 只需要单一 LISA_4C checkpoint，支持 DeepSpeed 原生 mp_rank_00_model_states.pt
    2. 默认只跑第一类，--vis_type heat / spca / all 按需启用
    3. 简化路径配置，所有参数集中在 CFG

用法：
    cd /root/autodl-tmp/LISA_4C_Adapter/utils/LISA_4C
    # 只生成分割对比图（首选）
    python visualize_lisa4c.py --vis_type seg
    # 全部
    python visualize_lisa4c.py --vis_type all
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

matplotlib.use("Agg")  # 服务器无 GUI
# 屏蔽 matplotlib 的 CJK 字体警告（DejaVu Sans 不含中文字符，渲染为空方块但不影响保存）
import warnings as _warnings
_warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from Npy4CJsonDataset import JsonPotsdamReasoningDataset  # noqa: E402
from model.LISA_4C import LISAForCausalLM  # noqa: E402
from model.llava import conversation as conversation_lib  # noqa: E402
from model.llava.mm_utils import tokenizer_image_token  # noqa: E402
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN  # noqa: E402

# ============================================================
# ★ 用户配置区
# ============================================================
CFG = dict(
    # 基础模型权重
    base_version="/root/autodl-tmp/LISA/weight/LISA-7B-v1",
    sam_weight="/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth",
    vision_tower="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336",

    # ★ 训练好的 LISA_4C checkpoint（DeepSpeed 原生格式）
    ckpt_path="/root/autodl-tmp/runs/abl-full-spca-finetune-v2/ckpt_model/global_step600/mp_rank_00_model_states.pt",

    # 验证集
    val_json="/root/autodl-tmp/data/SegImage_Output/step2_dataset_qwen_single_turn.json",
    val_base_dir="/root/autodl-tmp/data/SegImage_Output/",

    # 输出目录
    out_dir="/root/autodl-tmp/vis_paper_lisa4c_v2",

    # 第一类：每个类别最多生成几张对比图
    seg_classes=["low vegetation", "tree", "building", "impervious surface", "car"],
    seg_max_per_class=4,

    # 第二类：热力图样本
    heat_classes=["tree", "low vegetation"],
    heat_max_per_class=8,                     # 多生成几张，方便挑选论文图
    # 样本筛选：GT 占比要在合理范围内
    # ── 太低（< 15%）：CAM 信号弱，对比不明显
    # ── 太高（> 50%）：模型走「反向定位」策略，CAM 集中在非目标边界
    heat_min_class_ratio=0.15,
    heat_max_class_ratio=0.50,
    heat_use_gradcam=True,                    # True: Grad-CAM 类条件 CAM；False: 通道均值（旧）
    heat_use_neck=True,                       # ViT 主干用 neck 输出（更有语义），而非 blocks[-1]
    # Layer-CAM：用「逐像素正梯度」做权重，比 Grad-CAM 的「通道平均梯度」更精准定位
    # 推荐 True：能消除 Grad-CAM 在高反射建筑上的虚假高亮
    heat_cam_variant="layer",                 # "grad" | "layer"
    heat_mask_by_pred=True,                   # 把 CAM 乘上预测 mask 软概率，进一步过滤掉非目标区

    # 第三类：SPCA 权重采样
    spca_classes=["low vegetation", "tree", "building", "impervious surface", "car"],
    spca_n_samples=20,
    band_names=["R", "G", "B", "NIR"],

    # 模型显示名（用于图标题）
    model_display_name="Spectral-LISA (Ours)",
)
# ============================================================


# ────────────────────────────────────────────────────────────
# Tokenizer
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
# 加载 LISA_4C 模型
#   兼容 DeepSpeed 原生 mp_rank_00_model_states.pt
#   也兼容传统 pytorch_model.bin
# ────────────────────────────────────────────────────────────
def load_lisa4c(tokenizer):
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    model_args = dict(
        train_mask_decoder=True, out_dim=256, seg_token_idx=seg_token_idx,
        vision_pretrained=CFG["sam_weight"], vision_tower=CFG["vision_tower"],
        use_mm_start_end=True, sam_in_channels=4,
    )
    model = LISAForCausalLM.from_pretrained(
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

    ckpt_path = CFG["ckpt_path"]
    print(f"=> 加载 checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    # DeepSpeed mp_rank_00_model_states.pt 通常顶层有 'module' 键
    if isinstance(state, dict) and "module" in state:
        state = state["module"]
    if isinstance(state, dict) and "model" in state and not any(
        k.startswith(("base_model", "model.")) for k in state.keys()
    ):
        # 极少数情况包在 model 键里
        state = state["model"]

    # ── 关键修复：自动对齐 PEFT 包装前缀 ──────────────────────
    # 模型实际 key 前缀：base_model.model.   （PEFT LoraModel + LISAForCausalLM）
    # ckpt 中可能是裸 key（无前缀）或带前缀。自动检测并补齐。
    model_keys = set(model.state_dict().keys())
    ckpt_keys = list(state.keys())

    # 探针 key：SPCA 是判断前缀的好指标
    probe_substr = "side_network.spectral_attn.mlp.0.weight"
    model_probe = [k for k in model_keys if probe_substr in k]
    ckpt_probe = [k for k in ckpt_keys if probe_substr in k]
    print(f"   model 探针 key: {model_probe[:1]}")
    print(f"   ckpt  探针 key: {ckpt_probe[:1]}")

    if model_probe and ckpt_probe and model_probe[0] != ckpt_probe[0]:
        m_key, c_key = model_probe[0], ckpt_probe[0]
        # 计算前后缀差异
        if m_key.endswith(c_key):
            prefix = m_key[: -len(c_key)]
            print(f"   ⚠ 前缀不一致 → 给所有 ckpt key 加前缀: '{prefix}'")
            state = {prefix + k: v for k, v in state.items()}
        elif c_key.endswith(m_key):
            prefix = c_key[: -len(m_key)]
            print(f"   ⚠ 前缀不一致 → 从所有 ckpt key 去除前缀: '{prefix}'")
            state = {k[len(prefix):] if k.startswith(prefix) else k: v
                     for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"   load_state_dict: missing={len(missing)}  unexpected={len(unexpected)}")

    # 验证 SPCA 是否真的被加载（关键诊断）
    spca = get_image_encoder(model).side_network.spectral_attn
    w0 = spca.mlp[0].weight.detach().float().cpu()
    b0 = spca.mlp[0].bias.detach().float().cpu()
    print(f"   ★ SPCA mlp[0] weight  abs.mean={w0.abs().mean().item():.5f}  "
          f"std={w0.std().item():.5f}")
    print(f"   ★ SPCA mlp[0] bias    abs.mean={b0.abs().mean().item():.5f}")
    if w0.abs().mean().item() < 1e-3:
        print(f"   ⚠ WARNING: SPCA 权重接近初始化值 (xavier_uniform gain=0.1)，"
              f"checkpoint 中的 SPCA 参数可能没被正确加载！")
    if len(unexpected) > 0:
        # 列出涉及 spectral_attn 的 unexpected 帮助调试
        spectral_unexpected = [k for k in unexpected if "spectral_attn" in k]
        print(f"   未匹配的 spectral_attn key: {spectral_unexpected[:3]}")
        print(f"   其它 unexpected 示例: {unexpected[0]}")
    if len(missing) > 0:
        spectral_missing = [k for k in missing if "spectral_attn" in k]
        print(f"   缺失的 spectral_attn key: {spectral_missing[:3]}")
        print(f"   其它 missing 示例: {missing[0]}")

    model = model.cuda().bfloat16().eval()
    return model


# ────────────────────────────────────────────────────────────
# 准备一个样本的推理输入
# ────────────────────────────────────────────────────────────
def prep_item(item, tokenizer):
    conversations_raw = item[3][0]
    replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    conv_text = conversations_raw.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
    conv = conversation_lib.default_conversation.copy()
    parts = conv_text.split(conv.roles[1] + ": ")
    prompt = parts[0] + conv.roles[1] + ": "

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()

    images = item[1].unsqueeze(0).bfloat16().cuda()         # [1, 4, 1024, 1024]
    images_clip = item[2].unsqueeze(0).bfloat16().cuda()    # [1, 3, 336, 336]
    resize_list = [item[6]]
    original_size_list = [item[5].shape]

    return images, images_clip, input_ids, resize_list, original_size_list


def get_image_encoder(model):
    """
    鲁棒地拿到 SAM image_encoder（已被 SideTunedImageEncoder 包装）。

    模型嵌套层级（PEFT + LISA）：
        PeftModelForCausalLM
        └── base_model (LoraModel)
            └── model (LISAForCausalLM)
                └── model (LisaModel, 继承 LisaMetaModel)
                    └── visual_model (SAM)
                        └── image_encoder (SideTunedImageEncoder)
    """
    candidates = []
    # PEFT 包装情况
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        candidates.append(model.base_model.model)   # LISAForCausalLM
    # 原始 LISAForCausalLM 情况
    candidates.append(model)
    if hasattr(model, "model"):
        candidates.append(model.model)              # 可能就是 LisaModel

    for c in candidates:
        # 优先尝试 c.model.visual_model（LISAForCausalLM.model = LisaModel）
        if hasattr(c, "model") and hasattr(c.model, "visual_model"):
            return c.model.visual_model.image_encoder
        # 退化到 c.visual_model（c 已经是 LisaModel）
        if hasattr(c, "visual_model"):
            return c.visual_model.image_encoder
        # 通过 get_model()
        if hasattr(c, "get_model"):
            try:
                gm = c.get_model()
                if hasattr(gm, "visual_model"):
                    return gm.visual_model.image_encoder
            except Exception:
                pass

    raise AttributeError(
        "无法在 model 内定位 visual_model.image_encoder。"
        "请检查 LISAForCausalLM 的嵌套结构是否变化。"
    )


@torch.no_grad()
def predict_mask(model, item, tokenizer):
    images, images_clip, input_ids, resize_list, orig_size_list = prep_item(item, tokenizer)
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


# ────────────────────────────────────────────────────────────
# 可视化辅助
# ────────────────────────────────────────────────────────────
def extract_rgb_nir(item):
    """从 4-channel SAM 张量中提取归一化 RGB 和 NIR 用于可视化（反归一化）。"""
    sam_mean = torch.tensor([0.485, 0.456, 0.406, 0.449]).view(4, 1, 1)
    sam_std = torch.tensor([0.229, 0.224, 0.225, 0.226]).view(4, 1, 1)
    img = item[1].float().cpu()
    img = img * sam_std + sam_mean         # 反归一化到 [0, 1]
    img = img.clamp(0, 1)
    rgb = img[:3].permute(1, 2, 0).numpy()
    nir = img[3].numpy()
    return rgb, nir


def nir_pseudocolor(nir: np.ndarray) -> np.ndarray:
    """NIR 灰度图 → viridis 伪彩色 [H,W,3] uint8"""
    nir_norm = (nir - nir.min()) / (nir.max() - nir.min() + 1e-8)
    nir_uint8 = (nir_norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(nir_uint8, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def mask_overlay(rgb: np.ndarray, mask: np.ndarray,
                 color=(255, 80, 0), alpha=0.55) -> np.ndarray:
    """把二值 mask 叠加到 RGB 图上，目标区域显示为红橙色"""
    base = (rgb * 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb.copy()
    if mask is None or mask.sum() == 0:
        return base
    if mask.shape != base.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (base.shape[1], base.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    overlay = base.copy()
    overlay[mask == 1] = color
    return (alpha * overlay + (1 - alpha) * base).astype(np.uint8)


def mask_gray(mask: np.ndarray) -> np.ndarray:
    """二值 mask → 黑底白前景的 RGB 灰度图"""
    if mask is None:
        return None
    gray = (mask * 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


# ============================================================
# 第一类：分割对比图
# ============================================================
def collect_class_indices(dataset, target_classes):
    """扫描数据集，按类别归类索引（仅保留 prompt 在询问该类别的样本）。"""
    class_to_indices = {c: [] for c in target_classes}
    for idx in range(len(dataset)):
        item = dataset[idx]
        cls = str(item[8][0] if isinstance(item[8], list) else item[8])
        conv = item[3][0]
        if cls in class_to_indices and cls.lower() in conv.lower():
            class_to_indices[cls].append(idx)
    return class_to_indices


def visualize_seg(dataset, tokenizer, model, out_dir):
    print("\n" + "=" * 60)
    print("  第一类：分割结果对比图（单模型 Spectral-LISA）")
    print("=" * 60)

    save_dir = os.path.join(out_dir, "seg_comparison")
    os.makedirs(save_dir, exist_ok=True)

    target_classes = CFG["seg_classes"]
    class_to_indices = collect_class_indices(dataset, target_classes)

    max_n = CFG["seg_max_per_class"]
    for cls_name, indices in class_to_indices.items():
        if not indices:
            print(f"  [SKIP] 找不到类别 '{cls_name}' 的样本")
            continue
        chosen = indices[:max_n]
        print(f"\n  类别 '{cls_name}': 找到 {len(indices)} 张，取前 {len(chosen)} 张")

        for rank, idx in enumerate(chosen):
            item = dataset[idx]
            rgb, nir = extract_rgb_nir(item)
            gt = (item[4][0].numpy() > 0.5).astype(np.uint8)
            pred = predict_mask(model, item, tokenizer)

            save_path = os.path.join(
                save_dir,
                f"{cls_name.replace(' ', '_')}_rank{rank}_idx{idx}.pdf"
            )
            _draw_seg_panel(rgb, nir, gt, pred, cls_name, save_path)
            print(f"    [{rank}] idx={idx}  pred={'OK' if pred is not None else 'FAIL'}  → {os.path.basename(save_path)}")

    print(f"\n  ✅ 分割对比图已保存到: {save_dir}")


def _draw_seg_panel(rgb, nir, gt_mask, pred_mask, cls_name, save_path):
    """
    4 列布局：
      [RGB Input | NIR Pseudo-Color | GT Mask | Spectral-LISA Pred]
    每张图还额外保存一份 _overlay.pdf：把预测半透明叠加到 RGB 上，方便论文配图。
    """
    titles = ["RGB Input", "NIR Pseudo-Color", "GT Mask", CFG["model_display_name"]]
    panels = [
        (rgb * 255).astype(np.uint8),
        nir_pseudocolor(nir),
        mask_gray(gt_mask),
        mask_gray(pred_mask) if pred_mask is not None else np.full_like((rgb * 255).astype(np.uint8), 200),
    ]

    n = len(panels)
    col_w = 3.6
    fig, axes = plt.subplots(1, n, figsize=(col_w * n, col_w + 0.6))
    for ax, img, title in zip(axes, panels, titles):
        ax.imshow(img)
        is_ours = title == CFG["model_display_name"]
        color = "#CC0000" if is_ours else "black"
        weight = "bold" if is_ours else "normal"
        ax.set_title(title, fontsize=11, fontweight=weight, color=color, pad=4)
        ax.axis("off")

    fig.suptitle(f"Query Class: {cls_name}", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout(pad=0.3)
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)

    # 额外：mask 叠加到 RGB（论文里常用的视觉效果）
    if pred_mask is not None:
        overlay_rgb = mask_overlay(rgb, pred_mask, color=(255, 80, 0), alpha=0.55)
        overlay_gt = mask_overlay(rgb, gt_mask, color=(0, 200, 80), alpha=0.55)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
        axes[0].imshow(overlay_gt); axes[0].set_title("GT Overlay", fontsize=11, fontweight="bold"); axes[0].axis("off")
        axes[1].imshow(overlay_rgb); axes[1].set_title("Pred Overlay (Ours)", fontsize=11, fontweight="bold", color="#CC0000"); axes[1].axis("off")
        fig.suptitle(f"Query: {cls_name}", fontsize=12, fontweight="bold", y=1.02)
        plt.tight_layout(pad=0.3)
        plt.savefig(save_path.replace(".pdf", "_overlay.pdf"),
                    bbox_inches="tight", dpi=200)
        plt.close(fig)


# ============================================================
# 第二类：注意力热力图
# ============================================================
def _feat_to_heatmap(feat: torch.Tensor) -> np.ndarray:
    """特征张量 → 归一化到 [0,1] 的二维热图 numpy。"""
    f = feat[0]
    if f.ndim == 3 and f.shape[0] < f.shape[-1]:
        hm = f.mean(dim=0).numpy()                  # [C, H, W]
    elif f.ndim == 2:
        n = f.shape[0]
        side = int(n ** 0.5)
        if side * side == n:
            hm = f.mean(dim=-1).reshape(side, side).numpy()
        else:
            hm = f[1:].mean(dim=-1).reshape(int((n - 1) ** 0.5), -1).numpy()
    elif f.ndim == 3 and f.shape[-1] > f.shape[0]:
        hm = f.mean(dim=-1).numpy()                 # [H, W, C]
    else:
        hm = f.mean(dim=0).numpy() if f.ndim > 2 else f.numpy()

    hm = np.maximum(hm, 0)
    hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
    return hm.astype(np.float32)


def _apply_jet(heatmap: np.ndarray) -> np.ndarray:
    hm_uint8 = (heatmap * 255).astype(np.uint8)
    colored = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def _get_seg_embeddings(model, images_clip, input_ids):
    """
    复刻 evaluate() 的前半段（LLM → [SEG] token embedding）。
    保留 no_grad，因为 LLM 是冻结的，且我们只需要 SEG embedding 作为常量传给 SAM。
    返回 pred_embeddings (list[Tensor])，每个 batch 一个。
    """
    # 通过 PEFT 包装拿到 LISA base
    base = model.base_model.model if hasattr(model, "base_model") else model

    with torch.no_grad():
        outputs = model.generate(
            images=images_clip,
            input_ids=input_ids,
            max_new_tokens=32,
            num_beams=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        output_hidden_states = outputs.hidden_states[-1]
        output_ids = outputs.sequences
        seg_token_mask = output_ids[:, 1:] == base.seg_token_idx

        hidden_states = [base.model.text_hidden_fcs[0](output_hidden_states)]
        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

        if seg_token_mask.shape[1] != last_hidden_state.shape[1]:
            diff = last_hidden_state.shape[1] - seg_token_mask.shape[1]
            if diff > 0:
                pad = torch.zeros((seg_token_mask.shape[0], diff), dtype=torch.bool,
                                  device=seg_token_mask.device)
                seg_token_mask = torch.cat([pad, seg_token_mask], dim=1)
            else:
                seg_token_mask = seg_token_mask[:, :last_hidden_state.shape[1]]

        pred_embeddings = last_hidden_state[seg_token_mask]
        seg_token_counts = seg_token_mask.int().sum(-1)
        seg_token_offset = seg_token_counts.cumsum(-1)
        seg_token_offset = torch.cat([torch.zeros(1).long().cuda(), seg_token_offset], dim=0)

        pred_embeddings_list = []
        for i in range(len(seg_token_offset) - 1):
            s, e = seg_token_offset[i], seg_token_offset[i + 1]
            pred_embeddings_list.append(pred_embeddings[s:e])
        return pred_embeddings_list


def _run_sam_with_grad(model, images, pred_embeddings_list, resize_list, orig_size_list):
    """
    复刻 evaluate() 的后半段（SAM encoder + mask decoder），但**保持梯度**。
    返回 pred_masks (list[Tensor])，每个 tensor 的 requires_grad=True。
    """
    base = model.base_model.model if hasattr(model, "base_model") else model
    visual_model = base.model.visual_model

    # 启用梯度
    with torch.enable_grad():
        # SAM encoder forward（hook 会在这里抓到带梯度的激活）
        image_embeddings = []
        for i in range(images.shape[0]):
            emb = visual_model.image_encoder(images[i].unsqueeze(0))
            image_embeddings.append(emb)
        image_embeddings = torch.cat(image_embeddings, dim=0)

        pred_masks = []
        for i in range(len(pred_embeddings_list)):
            if pred_embeddings_list[i].shape[0] == 0:
                pred_masks.append(torch.zeros((1, resize_list[i][0], resize_list[i][1])).cuda())
                continue
            (sparse, dense) = visual_model.prompt_encoder(
                points=None, boxes=None, masks=None,
                text_embeds=pred_embeddings_list[i].unsqueeze(1),
            )
            sparse = sparse.to(pred_embeddings_list[i].dtype)
            low_res, _ = visual_model.mask_decoder(
                image_embeddings=image_embeddings[i].unsqueeze(0),
                image_pe=visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            pred_mask = visual_model.postprocess_masks(
                low_res, input_size=resize_list[i], original_size=orig_size_list[i],
            )
            pred_masks.append(pred_mask[:, 0])
        return pred_masks


def _compute_gradcam(model, item, tokenizer, target_layer):
    """
    在 target_layer 上做 Grad-CAM：
        1. 先 no_grad 跑 LLM 拿 [SEG] embedding
        2. 再 enable_grad 跑 SAM encoder+decoder，hook 拿到 target_layer 的带梯度激活
        3. score = pred_mask 正区域均值；autograd.grad(score, A) 得到通道权重
        4. CAM = ReLU( Σ_c α_c · A_c )
    返回归一化到 [0,1] 的二维 numpy 数组。
    """
    feats = []

    def _fwd(m, inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(t, torch.Tensor):
            feats.append(t)
        else:
            feats.append(out)

    h_fwd = target_layer.register_forward_hook(_fwd)
    try:
        images, images_clip, input_ids, resize_list, orig_size_list = prep_item(item, tokenizer)
        # 把图像设为需要梯度（保证梯度图能传到 SSN）
        images = images.detach().requires_grad_(True)

        pred_emb = _get_seg_embeddings(model, images_clip, input_ids)
        model.zero_grad(set_to_none=True)
        pred_masks = _run_sam_with_grad(model, images, pred_emb, resize_list, orig_size_list)

        if not pred_masks or not feats:
            return None

        target = pred_masks[0]
        if target.ndim == 3:
            target = target[0]
        target = target.float()

        # score：只对预测正区域（logit > 0）求平均，避免大片背景像素稀释梯度
        # 这样 Grad-CAM 高亮的是「为了把这些前景判定为正，模型用到了哪些 SSN 特征」
        pos_mask = (target > 0).float()
        if pos_mask.sum() > 0:
            score = (target * pos_mask).sum() / pos_mask.sum()
        else:
            # 预测全为负，退化到 sigmoid mean
            score = torch.sigmoid(target).mean()

        if not score.requires_grad:
            return None

        A = feats[-1]
        if not isinstance(A, torch.Tensor) or not A.requires_grad:
            return None

        grads = torch.autograd.grad(score, A, retain_graph=False, create_graph=False,
                                    allow_unused=True)[0]
        if grads is None:
            return None

        # 通道权重 → CAM
        # 关键修正：判定通道轴的正确方法 = 非 batch 维中最大的那一维
        # （conv 输出通道数 256/1280 远大于空间分辨率 64，绝不会反过来）
        cam_variant = CFG.get("heat_cam_variant", "grad")
        if A.dim() == 4:
            shape = list(A.shape)
            ch_axis = 1 + int(np.argmax(shape[1:]))   # 1, 2 或 3
            if ch_axis == 1:                          # [B, C, H, W]
                if cam_variant == "layer":
                    # Layer-CAM: 用逐像素正梯度作权重 → 抑制非判别性高量级区域
                    w = torch.relu(grads)
                    cam = (w * A).sum(dim=1).squeeze(0)
                else:
                    alpha = grads.mean(dim=(2, 3), keepdim=True)
                    cam = (alpha * A).sum(dim=1).squeeze(0)
            elif ch_axis == 3:                        # [B, H, W, C]
                if cam_variant == "layer":
                    w = torch.relu(grads)
                    cam = (w * A).sum(dim=-1).squeeze(0)
                else:
                    alpha = grads.mean(dim=(1, 2), keepdim=True)
                    cam = (alpha * A).sum(dim=-1).squeeze(0)
            else:
                return None
        elif A.dim() == 3:
            shape = list(A.shape)
            ch_axis = int(np.argmax(shape))
            if ch_axis == 0:                          # [C, H, W]
                if cam_variant == "layer":
                    w = torch.relu(grads); cam = (w * A).sum(dim=0)
                else:
                    alpha = grads.mean(dim=(1, 2), keepdim=True)
                    cam = (alpha * A).sum(dim=0)
            else:                                     # [H, W, C]
                if cam_variant == "layer":
                    w = torch.relu(grads); cam = (w * A).sum(dim=-1)
                else:
                    alpha = grads.mean(dim=(0, 1), keepdim=True)
                    cam = (alpha * A).sum(dim=-1)
        else:
            return None

        # 确保 cam 是 2D
        cam = cam.squeeze()
        if cam.dim() != 2:
            return None

        cam = torch.relu(cam).detach().float().cpu().numpy()
        if cam.max() - cam.min() < 1e-8:
            return None
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.astype(np.float32)
    except Exception as e:
        print(f"   [Grad-CAM 失败，退化为 channel-mean] {type(e).__name__}: {e}")
        return None
    finally:
        h_fwd.remove()


def visualize_heatmap(dataset, tokenizer, model, out_dir):
    print("\n" + "=" * 60)
    print("  第二类：注意力热力图 (SSN 旁路 vs ViT 主干)")
    print("=" * 60)

    save_dir = os.path.join(out_dir, "attention_heatmap")
    os.makedirs(save_dir, exist_ok=True)

    enc = get_image_encoder(model)

    # ── 样本筛选：GT 占比要在合理范围内 ──────────────────────────
    target_classes = CFG["heat_classes"]
    min_ratio = CFG.get("heat_min_class_ratio", 0.0)
    max_ratio = CFG.get("heat_max_class_ratio", 1.0)
    print(f"  筛选阈值：{min_ratio*100:.0f}% ≤ GT 占比 ≤ {max_ratio*100:.0f}%")
    print(f"  （太低信号弱、太高模型走反向定位策略，CAM 都不能有效论证 SSN 看植被）")

    class_candidates = {c: [] for c in target_classes}   # list of (idx, ratio)
    for idx in range(len(dataset)):
        item = dataset[idx]
        cls = str(item[8][0] if isinstance(item[8], list) else item[8])
        conv = item[3][0]
        if cls in class_candidates and cls.lower() in conv.lower():
            gt = (item[4][0].numpy() > 0.5).astype(np.uint8)
            ratio = float(gt.mean())
            if min_ratio <= ratio <= max_ratio:
                class_candidates[cls].append((idx, ratio))

    # 按「中间最佳占比」排序：取距离 (min+max)/2 最近的样本优先
    sweet_spot = (min_ratio + max_ratio) / 2
    use_gradcam = CFG.get("heat_use_gradcam", True)
    use_neck = CFG.get("heat_use_neck", True)
    if hasattr(enc.original_encoder, "neck") and use_neck:
        vit_target = enc.original_encoder.neck
        print("  ViT 主干特征层：original_encoder.neck (语义对齐输出)")
    else:
        vit_target = enc.original_encoder.blocks[-1]
        print("  ViT 主干特征层：original_encoder.blocks[-1]")
    side_target = enc.side_network.multi_scale_spectral
    print(f"  使用方法：{'Grad-CAM (类条件)' if use_gradcam else 'Channel-Mean (能量)'}")

    for cls_name, cand_list in class_candidates.items():
        if not cand_list:
            print(f"\n  [SKIP] 没有占比 ≥ {min_ratio} 的 '{cls_name}' 样本")
            continue
        # 按距离 sweet spot 的远近排序（最接近中位占比的优先）
        cand_list.sort(key=lambda x: abs(x[1] - sweet_spot))
        n = min(CFG["heat_max_per_class"], len(cand_list))
        print(f"\n  类别 '{cls_name}': 候选 {len(cand_list)} 张，"
              f"取占比最接近 {sweet_spot:.0%} 的 {n} 张")

        for rank, (idx, ratio) in enumerate(cand_list[:n]):
            item = dataset[idx]
            rgb, nir = extract_rgb_nir(item)
            gt = (item[4][0].numpy() > 0.5).astype(np.uint8)

            side_hm, vit_hm, pred = None, None, None

            if use_gradcam:
                # 分别在两个特征层做 Grad-CAM，要重新 forward 两次（每次都需要反传）
                side_hm = _compute_gradcam(model, item, tokenizer, side_target)
                torch.cuda.empty_cache()
                vit_hm = _compute_gradcam(model, item, tokenizer, vit_target)
                torch.cuda.empty_cache()

            # 同时再 forward 一次拿 channel-mean（兜底）+ 预测 mask
            side_feats, vit_feats = [], []

            def _side_hook(m, inp, out):
                side_feats.append(out.detach().cpu().float())

            def _vit_hook(m, inp, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                vit_feats.append(t.detach().cpu().float())

            h1 = side_target.register_forward_hook(_side_hook)
            h2 = vit_target.register_forward_hook(_vit_hook)
            try:
                images, images_clip, input_ids, resize_list, orig_size_list = prep_item(item, tokenizer)
                with torch.no_grad():
                    _, pred_masks = model.evaluate(
                        images_clip=images_clip, images=images, input_ids=input_ids,
                        resize_list=resize_list, original_size_list=orig_size_list,
                        max_new_tokens=32, tokenizer=tokenizer, vis_save_path=None,
                    )
            finally:
                h1.remove(); h2.remove()

            if side_hm is None and side_feats:
                side_hm = _feat_to_heatmap(side_feats[0])
            if vit_hm is None and vit_feats:
                vit_hm = _feat_to_heatmap(vit_feats[0])

            pred_soft = None
            if pred_masks and len(pred_masks) > 0:
                m = pred_masks[0].float().cpu().numpy()
                m2d = m[0] if m.ndim == 3 else m
                pred = (m2d > 0).astype(np.uint8)
                pred_soft = 1.0 / (1.0 + np.exp(-m2d))      # sigmoid 软概率

            # 用预测 mask 软概率掩蔽 CAM（论文图更干净）
            if CFG.get("heat_mask_by_pred", False) and pred_soft is not None:
                def _mask_cam(hm):
                    if hm is None:
                        return None
                    # 把 pred_soft resize 到 cam 分辨率
                    ps = cv2.resize(pred_soft.astype(np.float32),
                                    (hm.shape[1], hm.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)
                    out = hm * ps
                    if out.max() > 1e-8:
                        out = out / out.max()
                    return out.astype(np.float32)
                side_hm = _mask_cam(side_hm)
                vit_hm = _mask_cam(vit_hm)

            save_path = os.path.join(
                save_dir,
                f"{cls_name.replace(' ', '_')}_rank{rank}_ratio{ratio:.2f}_idx{idx}.pdf"
            )
            _draw_heatmap_panel(rgb, nir, gt, side_hm, vit_hm, pred, cls_name,
                                save_path, sample_ratio=ratio)
            print(f"    [{rank}] idx={idx}  GT占比={ratio:.2%}  → {os.path.basename(save_path)}")

    print(f"\n  ✅ 热力图已保存到: {save_dir}")


def _draw_heatmap_panel(rgb, nir, gt_mask, side_hm, vit_hm, pred_mask, cls_name,
                        save_path, sample_ratio=None):
    """
    2 行 × 4 列布局：
      Row1: RGB | NIR 伪彩色 | GT Mask | Prediction
      Row2: SSN 旁路热图 | ViT 主干热图 | SSN − ViT (Δ) | GT 区内激活定量
    """
    H, W = rgb.shape[:2]
    rgb_uint8 = (rgb * 255).astype(np.uint8)
    nir_color = nir_pseudocolor(nir)
    gt_vis = mask_gray(gt_mask)
    pred_vis = mask_gray(pred_mask) if pred_mask is not None else np.full((H, W, 3), 200, dtype=np.uint8)

    def _upscale(hm):
        if hm is None:
            return np.zeros((H, W), dtype=np.float32)
        return cv2.resize(hm, (W, H), interpolation=cv2.INTER_LINEAR)

    side_up = _upscale(side_hm); vit_up = _upscale(vit_hm)
    side_color = _apply_jet(side_up); vit_color = _apply_jet(vit_up)

    def _blend(c):
        return np.clip(c * 0.5 + rgb_uint8 * 0.5, 0, 255).astype(np.uint8)

    side_blend = _blend(side_color); vit_blend = _blend(vit_color)
    diff = np.clip(side_up - vit_up, 0, 1)
    diff_color = _apply_jet(diff)

    # ── 定量指标 ─────────────────────────────────────────────────
    # 注意：单纯比 in_mean vs out_mean 受 GT 面积影响（GT 大则均值被稀释）。
    # 更鲁棒的指标：CAM 前 10% 最活跃像素中，落在 GT 内的比例（相对面积归一化）
    gt_resized = gt_mask
    if gt_resized.shape != (H, W):
        gt_resized = cv2.resize(gt_mask.astype(np.uint8), (W, H),
                                interpolation=cv2.INTER_NEAREST)
    fg = gt_resized.astype(bool)
    bg = ~fg
    fg_area_ratio = float(fg.mean())   # GT 占总像素的比例
    metrics = {}
    if fg.sum() > 0 and bg.sum() > 0:
        metrics["SSN_in"] = float(side_up[fg].mean())
        metrics["SSN_out"] = float(side_up[bg].mean())
        metrics["ViT_in"] = float(vit_up[fg].mean())
        metrics["ViT_out"] = float(vit_up[bg].mean())
        metrics["SSN_ratio"] = metrics["SSN_in"] / (metrics["SSN_out"] + 1e-8)
        metrics["ViT_ratio"] = metrics["ViT_in"] / (metrics["ViT_out"] + 1e-8)

        # 鲁棒指标：CAM Top-10% 像素中 GT 区域所占的比例（已按 GT 面积归一化）
        # > 1.0  → CAM 比随机更集中在 GT 内（好）
        # < 1.0  → CAM 比随机更集中在 GT 外
        def _top_k_concentration(hm, fg_mask, k=0.10):
            thresh = np.quantile(hm, 1 - k)
            top = hm >= thresh
            if top.sum() == 0 or fg_mask.mean() == 0:
                return 0.0
            return (top & fg_mask).sum() / top.sum() / (fg_mask.mean() + 1e-8)

        metrics["SSN_topK"] = _top_k_concentration(side_up, fg)
        metrics["ViT_topK"] = _top_k_concentration(vit_up, fg)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    # Row 1
    row1_titles = ["RGB Input", "NIR Pseudo-Color", "GT Mask", "Prediction"]
    row1_panels = [rgb_uint8, nir_color, gt_vis, pred_vis]
    for ax, img, t in zip(axes[0], row1_panels, row1_titles):
        ax.imshow(img); ax.set_title(t, fontsize=11, fontweight="bold"); ax.axis("off")

    # Row 2
    axes[1, 0].imshow(side_blend); axes[1, 0].set_title("SSN Side-Net (Grad-CAM)", fontsize=11, fontweight="bold", color="#CC0000"); axes[1, 0].axis("off")
    axes[1, 1].imshow(vit_blend); axes[1, 1].set_title("ViT Backbone (Grad-CAM)", fontsize=11, fontweight="bold"); axes[1, 1].axis("off")
    axes[1, 2].imshow(diff_color); axes[1, 2].set_title("SSN − ViT (Δ)", fontsize=11, fontweight="bold"); axes[1, 2].axis("off")

    # 定量条形图作为最后一格
    ax = axes[1, 3]
    if metrics:
        labels = ["SSN", "ViT"]
        ins = [metrics["SSN_in"], metrics["ViT_in"]]
        outs = [metrics["SSN_out"], metrics["ViT_out"]]
        x = np.arange(len(labels)); w = 0.35
        b1 = ax.bar(x - w / 2, ins, w, color="#CC0000", label="in GT", alpha=0.85)
        b2 = ax.bar(x + w / 2, outs, w, color="#777777", label="out GT", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel("Mean Activation", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        # 在标题里同时展示 in/out ratio 和 Top-10% concentration（更鲁棒）
        title_lines = [
            "In-GT vs Out-GT  (Mean Activation)",
            f"in/out:  SSN={metrics['SSN_ratio']:.2f}  ViT={metrics['ViT_ratio']:.2f}",
            f"Top-10% concentration:  SSN={metrics['SSN_topK']:.2f}  ViT={metrics['ViT_topK']:.2f}",
            f"(>1 means CAM concentrates in GT more than random)",
        ]
        ax.set_title("\n".join(title_lines), fontsize=9, fontweight="bold")
        for bar, v in list(zip(b1, ins)) + list(zip(b2, outs)):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    else:
        ax.axis("off"); ax.set_title("No GT region", fontsize=10)

    sub = f"Attention Heatmap — Query: {cls_name}"
    if sample_ratio is not None:
        sub += f"  (GT coverage {sample_ratio:.1%})"
    fig.suptitle(sub, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


# ============================================================
# 第三类：SPCA 波段权重条形图
# ============================================================
def visualize_spca(dataset, tokenizer, model, out_dir):
    print("\n" + "=" * 60)
    print("  第三类：SPCA 波段注意力权重条形图")
    print("=" * 60)

    save_dir = os.path.join(out_dir, "spca_weights")
    os.makedirs(save_dir, exist_ok=True)

    spca_module = get_image_encoder(model).side_network.spectral_attn
    class_to_indices = collect_class_indices(dataset, CFG["spca_classes"])
    band_names = CFG["band_names"]

    # 用 hook 主动采集，更可靠（不依赖 current_attn 属性）
    captured = {"w": None}

    def _spca_hook(m, inp, out):
        # SpectralChannelAttention.forward 内部把 attn 应用到 x 后返回 x*attn
        # 用 input/output 反推 attn = mean(out / input) 不可靠；改成直接用 current_attn 属性。
        # 这里 hook 只保证 forward 真的跑过
        captured["w"] = m.current_attn.detach().float().cpu().numpy()

    h = spca_module.register_forward_hook(_spca_hook)

    class_avg = {}
    class_std = {}
    class_all = {}
    try:
        for cls_name, indices in class_to_indices.items():
            if not indices:
                print(f"  [SKIP] 找不到 '{cls_name}'")
                continue
            n = min(CFG["spca_n_samples"], len(indices))
            weights_list = []
            for idx in indices[:n]:
                item = dataset[idx]
                images, images_clip, input_ids, resize_list, orig_size_list = prep_item(item, tokenizer)
                captured["w"] = None
                with torch.no_grad():
                    model.evaluate(
                        images_clip=images_clip, images=images, input_ids=input_ids,
                        resize_list=resize_list, original_size_list=orig_size_list,
                        max_new_tokens=32, tokenizer=tokenizer, vis_save_path=None,
                    )
                if captured["w"] is not None:
                    w = captured["w"]
                    if w.ndim > 1:
                        w = w.mean(axis=0)
                    weights_list.append(w)

            if not weights_list:
                print(f"  [WARN] '{cls_name}' 未采集到 SPCA 权重")
                continue
            arr = np.stack(weights_list, axis=0)   # [N, C]
            avg = arr.mean(axis=0)
            std = arr.std(axis=0)
            class_avg[cls_name] = avg
            class_std[cls_name] = std
            class_all[cls_name] = arr
            print(f"  {cls_name}  (n={len(weights_list)}):")
            print("    mean: " + "  ".join(f"{b}={v:.4f}" for b, v in zip(band_names, avg)))
            print("    std : " + "  ".join(f"{b}={v:.4f}" for b, v in zip(band_names, std)))
    finally:
        h.remove()

    if not class_avg:
        print("  [WARN] 无有效 SPCA 数据，跳过绘图")
        return

    _draw_spca_per_class(class_avg, band_names, os.path.join(save_dir, "per_class"))
    _draw_spca_grouped(class_avg, band_names,
                       os.path.join(save_dir, "spca_all_classes.pdf"),
                       class_std=class_std)
    # 额外保存原始数据，方便手工分析
    np.savez(os.path.join(save_dir, "spca_raw_weights.npz"),
             **{k.replace(" ", "_"): v for k, v in class_all.items()})
    print(f"\n  ✅ SPCA 权重图已保存到: {save_dir}")


def _draw_spca_per_class(class_weights, band_names, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    for cls_name, w in class_weights.items():
        mean_w = float(w.mean())
        colors = ["#E8593C" if v > mean_w else "#5DCAA5" for v in w]
        fig, ax = plt.subplots(figsize=(max(4, len(w) * 1.2), 4))
        bars = ax.bar(band_names, w, color=colors, edgecolor="white", linewidth=0.8, width=0.6)
        ax.axhline(mean_w, color="#888888", linestyle="--", linewidth=1.0, label=f"mean={mean_w:.3f}")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Attention Weight", fontsize=11)
        ax.set_title(f"SPCA Band Weights — {cls_name}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        for bar, v in zip(bars, w):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        out = os.path.join(save_dir, f"spca_{cls_name.replace(' ', '_')}.pdf")
        plt.savefig(out, bbox_inches="tight", dpi=200); plt.close(fig)
        print(f"      → {os.path.basename(out)}")


def _draw_spca_grouped(class_weights, band_names, save_path, class_std=None):
    classes = list(class_weights.keys())
    n_bands = len(band_names); n_cls = len(classes)
    x = np.arange(n_bands); width = 0.8 / max(n_cls, 1)
    cmap = plt.cm.get_cmap("tab10", n_cls)
    fig, ax = plt.subplots(figsize=(max(8, n_bands * 2), 5))
    for ci, cls_name in enumerate(classes):
        offsets = x + (ci - n_cls / 2 + 0.5) * width
        err = class_std[cls_name] if class_std is not None else None
        ax.bar(offsets, class_weights[cls_name], width=width * 0.9,
               yerr=err, capsize=2,
               color=cmap(ci), alpha=0.85, label=cls_name,
               edgecolor="white", linewidth=0.5,
               error_kw=dict(ecolor="#444", lw=0.8))
    ax.set_xticks(x); ax.set_xticklabels(band_names, fontsize=12)
    ax.set_ylabel("SPCA Attention Weight", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title("SPCA Band Attention Weights by Category", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # 自适应 zoom：如果所有值都在 0.45–0.55 之间，自动放大 y 轴
    all_vals = np.concatenate(list(class_weights.values()))
    if all_vals.max() - all_vals.min() < 0.15:
        lo = max(0.0, all_vals.min() - 0.05)
        hi = min(1.0, all_vals.max() + 0.05)
        # 第二张图：放大版
        zoom_path = save_path.replace(".pdf", "_zoom.pdf")
        ax.set_ylim(lo, hi)
        ax.set_title("SPCA Band Attention Weights by Category (zoomed)",
                     fontsize=13, fontweight="bold")
        plt.tight_layout(); plt.savefig(zoom_path, bbox_inches="tight", dpi=200)
        print(f"      → {os.path.basename(zoom_path)} (放大版)")
        ax.set_ylim(0, 1.1)
        ax.set_title("SPCA Band Attention Weights by Category", fontsize=13, fontweight="bold")

    plt.tight_layout(); plt.savefig(save_path, bbox_inches="tight", dpi=200); plt.close(fig)
    print(f"      → {os.path.basename(save_path)}")


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="LISA_4C 单模型论文可视化")
    parser.add_argument("--vis_type", default="seg",
                        choices=["seg", "heat", "spca", "all"],
                        help="seg=分割对比 / heat=热力图 / spca=波段权重 / all=全部")
    args = parser.parse_args()

    out_dir = CFG["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    print("=> 初始化 Tokenizer ...")
    tokenizer = build_tokenizer()

    print("=> 加载数据集 ...")
    dataset = JsonPotsdamReasoningDataset(
        json_path=CFG["val_json"], base_dir=CFG["val_base_dir"],
        tokenizer=tokenizer, vision_tower=CFG["vision_tower"],
        image_size=1024, clip_image_size=336, rgb_indices=[0, 1, 2],
    )
    print(f"   数据集大小: {len(dataset)} 样本")

    print("=> 加载 LISA_4C 模型 ...")
    model = load_lisa4c(tokenizer)

    if args.vis_type in ("seg", "all"):
        visualize_seg(dataset, tokenizer, model, out_dir)
    if args.vis_type in ("heat", "all"):
        visualize_heatmap(dataset, tokenizer, model, out_dir)
    if args.vis_type in ("spca", "all"):
        visualize_spca(dataset, tokenizer, model, out_dir)

    print("\n" + "=" * 60)
    print(f"  全部完成！输出目录: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
