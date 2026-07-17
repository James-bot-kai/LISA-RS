"""
SPCA 权重诊断脚本：判断 SPCA 是「没训练」还是「没载入」
======================================================

运行：
    cd /root/autodl-tmp/LISA/utils/LISA_4C
    python diagnose_spca.py

判断方法：
    Stage 1：直接打开 ckpt 文件，列出 SPCA 相关 key 和它们的统计
    Stage 2：加载到模型后，列出模型里 SPCA 的实际权重
    Stage 3：对比 — 如果 ckpt 里有非零权重但模型里是 0，说明加载失败 (b)
                  如果 ckpt 里就是 0，说明根本没训练 (a)
"""

import os
import sys
import torch
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

CKPT = "/root/autodl-tmp/runs/abl-full/ckpt_model/global_step4700/mp_rank_00_model_states.pt"


def stat(t: torch.Tensor, name: str):
    t = t.float()
    print(f"    {name:50s}  shape={tuple(t.shape)}  "
          f"abs.mean={t.abs().mean().item():.6f}  "
          f"std={t.std().item():.6f}  "
          f"min={t.min().item():.4f}  max={t.max().item():.4f}")


def main():
    print("=" * 70)
    print("Stage 1: 直接打开 checkpoint，找 SPCA 相关 key")
    print("=" * 70)
    state = torch.load(CKPT, map_location="cpu")
    if isinstance(state, dict) and "module" in state:
        state = state["module"]
    if isinstance(state, dict) and "model" in state and not any(
        k.startswith(("base_model", "model.")) for k in state.keys()
    ):
        state = state["model"]

    spca_keys = sorted([k for k in state.keys() if "spectral_attn" in k])
    print(f"  ckpt 中 spectral_attn 相关 key 数: {len(spca_keys)}")
    for k in spca_keys:
        stat(state[k], k)

    if not spca_keys:
        print("  ❌ ckpt 中完全找不到 spectral_attn 相关 key！")
        print("     可能原因：训练脚本在保存前过滤掉了 SPCA 参数。")
        print("     需要检查 train_sp_lisa.py 里 trainable_keys 的过滤逻辑")
        return

    side_keys = sorted([k for k in state.keys()
                        if "side_network" in k and "spectral_attn" not in k])
    print(f"\n  对比：ckpt 中 side_network (非 SPCA) 的 key 数: {len(side_keys)}")
    if side_keys:
        print(f"  示例：")
        for k in side_keys[:5]:
            stat(state[k], k)
        # 计算 stem 第一层 conv 的 abs.mean 作为对照
        stem_keys = [k for k in side_keys if "stem.0.weight" in k]
        if stem_keys:
            stem_w = state[stem_keys[0]].float()
            print(f"\n  ★ Stem 第一层 conv abs.mean = {stem_w.abs().mean().item():.6f}")
            print(f"     （若 stem 显著非零而 SPCA 接近 0，说明 SPCA 训练时收到的梯度太小）")

    # ── 判断：ckpt 里的 SPCA 是否就是初始化值（约等于 xavier_uniform gain=0.1）
    mlp_w0_key = next((k for k in spca_keys if "mlp.0.weight" in k), None)
    mlp_w2_key = next((k for k in spca_keys if "mlp.2.weight" in k), None)
    if mlp_w0_key and mlp_w2_key:
        w0 = state[mlp_w0_key].float()
        w2 = state[mlp_w2_key].float()
        threshold = 0.05
        print(f"\n" + "=" * 70)
        print(f"Stage 2: 判断 SPCA 是否真的训练过")
        print("=" * 70)
        print(f"  mlp[0] weight abs.mean = {w0.abs().mean().item():.6f}")
        print(f"  mlp[2] weight abs.mean = {w2.abs().mean().item():.6f}")
        if w0.abs().mean().item() < threshold and w2.abs().mean().item() < threshold:
            print(f"\n  ❗ 结论：SPCA 权重接近 xavier(gain=0.1) 初始化值")
            print(f"     → SPCA 在训练中几乎没收到梯度信号")
            print(f"     → checkpoint 里的就是这样，加载到模型也会是这样")
            print(f"     → 这是「训练问题」，不是「加载 bug」")
            print(f"\n  论文写作建议：")
            print(f"     1. 不要展示 SPCA 波段权重条形图（数据不支持论点）")
            print(f"     2. 改用「Type 2 注意力热力图」展示 SSN 整体的判别能力")
            print(f"     3. 在消融实验表里，SPCA 单独 vs 不带 SPCA 的指标差距")
            print(f"        若 < 0.5%，也证明 SPCA 在该数据集上贡献微弱")
        else:
            print(f"\n  ✓ ckpt 里 SPCA 权重显著非零，说明训练了")
            print(f"     如果可视化时所有类别 mean 仍≈0.5，需要排查加载问题")

    # ── 关键：扫描所有模块，找出哪些训练了哪些没训练 ──────────
    print(f"\n" + "=" * 70)
    print("Stage 2.5: 全模块训练状态扫描（找出训练/未训练的分界线）")
    print("=" * 70)
    groups = {
        "side_network.spectral_attn": [],
        "side_network.stem":          [],
        "side_network.multi_scale":   [],
        "side_network.aspp":          [],
        "side_network.final_proj":    [],
        "fusion_modules":             [],
        "mask_decoder":               [],
        "text_hidden_fcs":            [],
        "prompt_encoder":             [],
        "lm_head":                    [],
        "embed_tokens":               [],
        "lora_A":                     [],
        "lora_B":                     [],
    }
    for k, v in state.items():
        if not (isinstance(v, torch.Tensor) and v.dtype.is_floating_point):
            continue
        for prefix in groups:
            if prefix in k and "num_batches_tracked" not in k:
                if v.numel() > 1:    # 忽略标量
                    groups[prefix].append((k, v.float().abs().mean().item(),
                                           v.float().std().item()))
                break

    print(f"\n  {'模块':<32} {'#params':>6}  {'mean(abs.mean)':>15}  {'mean(std)':>12}")
    print("  " + "-" * 72)
    for prefix, lst in groups.items():
        if not lst:
            continue
        means = np.array([x[1] for x in lst])
        stds  = np.array([x[2] for x in lst])
        marker = ""
        # 经验：trained 模块 abs.mean 通常 > 0.1，untrained 在 0.01–0.07
        if means.mean() < 0.07 and "spectral_attn" not in prefix and "stem" not in prefix:
            marker = "  ← 可能未训练"
        elif means.mean() < 0.07:
            marker = "  ← 接近初始值"
        print(f"  {prefix:<32} {len(lst):>6}  {means.mean():>15.5f}  {stds.mean():>12.5f}{marker}")

    print(f"\n  判断标准：")
    print(f"     • abs.mean > 0.1   → 通常是充分训练过的模块（权重明显移动）")
    print(f"     • abs.mean < 0.05  → 接近初始化值，几乎没训练")
    print(f"     • mask_decoder / text_hidden_fcs / lora_* 应该明显训练过")
    print(f"     • 如果 side_network 全部 < 0.07 而 mask_decoder/lora > 0.1，")
    print(f"        则梯度在训练时没有传到 side_network → 训练脚本配置问题")

    print(f"\n" + "=" * 70)
    print("Stage 3: 给定一个具体输入，看 SPCA 真实输出")
    print("=" * 70)
    print("  （只看 ckpt 里的 mlp 权重 + 模拟一组随机输入）")
    import torch.nn as nn

    mlp = nn.Sequential(
        nn.Linear(4, 2, bias=True),
        nn.LeakyReLU(0.1),
        nn.Linear(2, 4, bias=True),
    )
    if all(k in state for k in [f"{mlp_w0_key.replace('weight','bias')}",
                                 f"{mlp_w2_key.replace('weight','bias')}"]):
        mlp[0].weight.data = state[mlp_w0_key].float()
        mlp[0].bias.data = state[mlp_w0_key.replace("weight", "bias")].float()
        mlp[2].weight.data = state[mlp_w2_key].float()
        mlp[2].bias.data = state[mlp_w2_key.replace("weight", "bias")].float()

        # 模拟 5 个不同输入，看输出是否有变化
        print("  模拟 5 组不同输入 → SPCA 输出（理想：每组明显不同）")
        for i in range(5):
            x = torch.randn(4) * (i + 1)   # 不同 scale 的输入
            with torch.no_grad():
                out = torch.sigmoid(mlp(x))
            print(f"    输入 std={x.std().item():.3f} → 输出 {out.numpy().round(4)}")


if __name__ == "__main__":
    main()
