# LISA_4C 测试集分割图片生成 —— 完整操作指南

## 概述

本文档指导你完成两个步骤：
1. **续训优化**：从当前最佳 checkpoint 继续训练，榨干模型最后一点性能
2. **测试集推理**：用最优模型在测试集上生成高质量分割对比图

---

## 第一步：续训优化（追求最高 mIoU）

### 1.1 确定最佳 checkpoint

找到你 SPCA 高 LR 训练产出的最佳 checkpoint 目录，例如：
```
/root/autodl-tmp/runs/abl-full-spca-finetune-v2/ckpt_model/
```

### 1.2 启动优化续训

```bash
cd /root/autodl-tmp/LISA_4C_Adapter/utils/LISA_4C

deepspeed --master_port=24999 train_optimized.py \
    --train_json /root/autodl-tmp/data/SegImage_Output_3/step2_dataset_qwen_single_turn.json \
    --val_json /root/autodl-tmp/data/SegImage_Output/step2_dataset_qwen_single_turn.json \
    --dataset_base_dir /root/autodl-tmp/data/SegImage_Output_3/ \
    --val_dataset_base_dir /root/autodl-tmp/data/SegImage_Output/ \
    --resume /root/autodl-tmp/runs/abl-full-spca-finetune-v2/ckpt_model \
    --exp_name lisa-optimized-final \
    --epochs 80 \
    --lr 1e-5 \
    --spca_lr_mul 10.0 \
    --warmup_epochs 5 \
    --label_smoothing 0.05 \
    --use_ema \
    --ema_decay 0.999 \
    --batch_size 2 \
    --grad_accumulation_steps 4
```

### 1.3 关键超参数说明

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `--lr` | `1e-5` | 续训用较低 LR（从头训练用 3e-5） |
| `--spca_lr_mul` | `10.0` | SPCA 用 10x LR 独立训练 |
| `--warmup_epochs` | `5` | 前 5 个 epoch 线性 warmup |
| `--epochs` | `80~100` | 续训 epoch 数，观察验证曲线决定 |
| `--label_smoothing` | `0.05` | BCE label smoothing，减少过拟合 |
| `--use_ema` | 开启 | EMA 权重通常提升 0.5~2% mIoU |
| `--ema_decay` | `0.999` | 越大越平滑 |
| `--weight_decay` | `0.01` | 轻微正则化 |

### 1.4 监控训练

训练过程中关注 TensorBoard：
```bash
tensorboard --logdir /root/autodl-tmp/runs/lisa-optimized-final --port 6006
```

重点关注：
- **SPCA_Weights/Band_0~3**：4 个波段注意力权重是否稳定
- **Fusion_Gates/Average**：门控开度是否在合理范围（0.3~0.7）
- **val/mIoU**：验证集 mIoU 变化趋势
- **train/loss** 是否稳步下降

### 1.5 选择最终模型

训练结束后，选择 **val mIoU 最高** 的那个 epoch 的 checkpoint：
```
/root/autodl-tmp/runs/lisa-optimized-final/ckpt_model/global_stepXXXX/mp_rank_00_model_states.pt
```

---

## 第二步：测试集推理 + 生成分割图

### 2.1 确认测试集 JSON

测试集 JSON 应在服务器上，类似：
```
/root/autodl-tmp/data/SegImage_Output/test.json    # 也可能是其他文件名
```

如果还没有测试集 JSON，检查 SegImage_Output 目录：
```bash
ls /root/autodl-tmp/data/SegImage_Output/*.json
```

### 2.2 运行测试集推理

```bash
cd /root/autodl-tmp/LISA_4C_Adapter/utils/LISA_4C

python test_set_inference.py \
    --ckpt_path /root/autodl-tmp/runs/lisa-optimized-final/ckpt_model/global_step8000/mp_rank_00_model_states.pt \
    --test_json /root/autodl-tmp/data/SegImage_Output/test.json \
    --test_base_dir /root/autodl-tmp/data/SegImage_Output/ \
    --out_dir /root/autodl-tmp/test_results \
    --model_name "Spectral-LISA-Optimized" \
    --target_classes "low vegetation,tree,building,impervious surface,car"
```

参数说明：
| 参数 | 说明 |
|------|------|
| `--ckpt_path` | **必填** 训练好的 checkpoint 路径 |
| `--test_json` | **必填** 测试集 JSON 路径 |
| `--test_base_dir` | **必填** 测试集图片根目录 |
| `--out_dir` | 输出目录，默认 `/root/autodl-tmp/test_results` |
| `--model_name` | 模型名称，用于子目录 |
| `--target_classes` | 要推理的类别，逗号分隔 |
| `--max_per_class` | 每类最多推理 N 张（0=全部） |

### 2.3 输出目录结构

```
/root/autodl-tmp/test_results/
└── Spectral-LISA-Optimized/
    ├── overlay/                          # ★ 半透明叠加图（论文首选）
    │   ├── tree/
    │   │   ├── tree_xxx_pred_overlay.png  # 预测叠加（红橙色）
    │   │   └── tree_xxx_gt_overlay.png    # GT 叠加（绿色）
    │   ├── building/
    │   ├── low_vegetation/
    │   ├── impervious_surface/
    │   └── car/
    ├── comparison/                       # ★ GT vs Pred 对比图
    │   ├── tree/
    │   │   └── tree_xxx_comparison.png    # 左右对比 + IoU 分数
    │   └── ...
    ├── binary_mask/                      # 二值 mask（可选）
    │   └── ...
    └── metrics/                          # ★ 评估指标
        ├── test_results.json             # 完整结果（含每张图指标）
        └── test_summary.txt              # 简洁摘要
```

### 2.4 图片说明

#### overlay/ 目录 — 半透明叠加图（推荐论文使用）

- **pred_overlay**: 红橙色半透明 mask 叠加在 RGB 原图上
  - 论文中可以标注为 "Spectral-LISA Prediction"
- **gt_overlay**: 绿色半透明 mask 叠加在 RGB 原图上
  - 论文中可以标注为 "Ground Truth"

#### comparison/ 目录 — 对比图

- 左侧：GT 叠加（绿色）+ "GT (Green)" 标签
- 右侧：Pred 叠加（红橙色）+ IoU / F1 分数
- 适合放在论文的实验结果部分

---

## 第三步：与其他模型对比

### 3.1 测试其他模型

如果你有基线模型（如原始 LISA、SAM 等），用同样的测试集运行推理：

```bash
# 示例：原始 LISA 3 通道基线
python test_set_inference.py \
    --ckpt_path /root/autodl-tmp/runs/lisa-baseline-3ch/ckpt_model/xxx \
    --test_json /root/autodl-tmp/data/SegImage_Output/test.json \
    --test_base_dir /root/autodl-tmp/data/SegImage_Output/ \
    --out_dir /root/autodl-tmp/test_results \
    --model_name "LISA-Baseline-3CH"
```

### 3.2 汇总对比表

所有模型的 `test_summary.txt` 都保存在各自的 `metrics/` 目录下，收集起来即可生成对比表：

| Model | mIoU | mAcc | mF1 | Tree IoU | Building IoU | ... |
|-------|------|------|-----|----------|-------------|-----|
| LISA Baseline (3CH) | ... | ... | ... | ... | ... | ... |
| LISA_4C (no SPCA) | ... | ... | ... | ... | ... | ... |
| **Spectral-LISA (Ours)** | **...** | **...** | **...** | **...** | **...** | ... |

---

## 快速检查清单

- [ ] 找到最佳 checkpoint 路径
- [ ] 确认测试集 JSON 文件存在且格式正确
- [ ] 确认 GPU 显存充足（至少 24GB，推荐 A100 40GB）
- [ ] 运行 `test_set_inference.py` 前确认所有路径正确
- [ ] 检查输出图片质量（叠加是否清晰、mask 是否对齐）
- [ ] 收集 `test_summary.txt` 汇总对比指标

---

## 常见问题

### Q: 推理时 OOM 怎么办？
- 降低 `--batch_size`（当前为 1，已是最小）
- 确保 `torch.cuda.empty_cache()` 在每次推理前调用（脚本已包含）
- 使用 `--max_per_class 10` 先测试少量图片

### Q: checkpoint 加载失败？
- 脚本自动处理 PEFT 前缀对齐、DeepSpeed 格式兼容
- 如果仍然失败，检查 checkpoint 文件是否完整：
  ```bash
  ls -lh /path/to/ckpt/global_step*/mp_rank_00_model_states.pt
  ```
- 确保 `model/LISA_4C.py` 与训练时一致

### Q: 图片质量不好？
- 调整 `create_overlay()` 中的 `alpha` 参数（0.45~0.65）
- 调整叠加颜色：`color` 参数 (R, G, B)

### Q: 指标与训练时不一致？
- 检查测试集的归一化参数是否与训练一致
- 检查 `rgb_indices=[0,1,2]` 是否与数据通道顺序匹配
