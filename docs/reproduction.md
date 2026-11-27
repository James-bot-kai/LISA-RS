# Reproduction guide

For the revised manuscript's FLAIR four-method experiments, use the
[November 2026 reproduction guide](../reproducibility/flair_2026/README.md).
The unified data archive is [10.5281/zenodo.24563286](https://doi.org/10.5281/zenodo.24563286).
The older examples below do not replace the fixed FLAIR experiment protocol.

## Reference environment

- Linux
- Python 3.10
- CUDA 11.7
- PyTorch 1.13.1 / torchvision 0.14.1
- DeepSpeed 0.9.5
- SAM ViT-H checkpoint `sam_vit_h_4b8939.pth`
- base model `xinlai/LISA-7B-v1`
- vision tower `openai/clip-vit-large-patch14-336`

The Python packages are pinned in `requirements.txt`. CUDA drivers, compilers, and GPU topology remain platform-specific.

## Canonical full-model defaults

| Parameter | Default |
|---|---:|
| image / CLIP size | 1024 / 336 |
| precision | bfloat16 |
| epochs | 200 |
| optimization steps per epoch | 100 |
| micro-batch size per GPU | 2 |
| gradient accumulation | 4 |
| base learning rate | 3e-5 |
| SPCA learning-rate multiplier | 1.0 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| LoRA target modules | `q_proj,v_proj` |
| CE / Dice / BCE weights | 1.0 / 1.0 / 0.5 |
| Adam betas | 0.9 / 0.95 |
| warmup steps | 100 |
| DeepSpeed ZeRO stage | 2 |
| random seed | 42 + global rank |

`steps_per_epoch` is a fixed number of optimization steps, not one complete pass over the JSON list. The effective samples per optimizer step are `batch_size × world_size × grad_accumulation_steps`.

## Full model

```bash
deepspeed --master_port 24999 scripts/train.py \
  --variant full \
  --train_json data/potsdam/train.json \
  --val_json data/potsdam/val.json \
  --dataset_base_dir data/potsdam \
  --val_dataset_base_dir data/potsdam \
  --vision_pretrained weights/sam_vit_h_4b8939.pth \
  --exp_name lisa-rs-full \
  --seed 42
```

Add `--deterministic` to request deterministic PyTorch kernels. This can reduce performance and not every CUDA operation has a deterministic implementation.

## Baselines and ablations

Change only `--variant` and `--exp_name` while keeping all other arguments fixed:

```text
baseline-rgb
baseline-rgbnir
ablation-ssn
ablation-spca
ablation-mssb
ablation-zgfm
full
```

This sequence corresponds to the component table in the root README. The compatibility models named `no_aspp`/`no_sca` are not part of the maintained ablation ladder; historical launchers are under `legacy/prototypes/`.

## Resume behavior

The canonical, baseline, ablation, and fusion recipes check `runs/<exp_name>/ckpt_model` by default and resume the model, optimizer, scheduler, epoch, and best validation score. Use `--no-auto-resume` to force a clean run with the same experiment name.

For the full recipe, setting `--spca_lr_mul` to a value other than 1 creates a new optimizer parameter group. When combined with `--resume`, this is treated as model-weight fine-tuning: old optimizer/scheduler state is intentionally not restored, and epochs restart from zero. Use a new `--exp_name` for this experiment.

The `optimized` variant is an explicitly experimental warm-start recipe. Its `--resume`/auto-resume path restores model weights only, then starts a new optimizer, scheduler, EMA state, and epoch count. Do not use it when an exact interrupted-run continuation is required.

## Checkpoints

- `ckpt_model/`: latest raw training state, replaced after each epoch.
- `best_model/`: state that achieved the highest validation gIoU.
- `config.json`: fully resolved CLI arguments for the run.
- `training_log.txt` and TensorBoard files: optimization and validation traces.

DeepSpeed requires every distributed rank to participate in checkpoint writes; the shared checkpoint helper enforces this. The canonical recipe uses ZeRO-2. The experimental `optimized` recipe uses ZeRO-3 and its weights should be consolidated with DeepSpeed's generated `zero_to_fp32.py` before standalone loading.

## Metric definitions

- Prediction: SAM mask logit strictly greater than 0.
- Per-sample IoU: `TP / (TP + FP + FN)`.
- gIoU: arithmetic mean of per-sample IoUs in the evaluated split.
- cIoU: IoU computed after pooling TP/FP/FN counts over all samples.
- mIoU/mAcc/mF1: arithmetic mean of per-class metrics over every observed queried class, including classes whose IoU is zero.
- Ignore label: pixels with semantic label 255 are excluded.

Distributed validation shards the dataset without padding, gathers count dictionaries across ranks, and writes outputs only on global rank zero.

## Verification

Before reporting a run, retain:

1. the Git commit hash;
2. `config.json`;
3. the exact train/validation/test JSON files or their checksums;
4. GPU model, GPU count, CUDA/driver versions, and package environment;
5. `best_model/`, `test_results.json`, and the raw TensorBoard/log files.
