# Spectral-LISA

Official PyTorch implementation of:

**Spectral-LISA: Cross-Depth Multispectral Adaptation for Language-Guided Remote-Sensing Segmentation**

Mingcan Cui<sup>1,2</sup>, Yingze Tian<sup>3</sup>, Yanxin He<sup>1,2</sup>, Sihang Huang<sup>1,2</sup>, Yixuan Zhao<sup>1,2</sup>, Yongqi Pang<sup>1,2</sup>, and Xiaohui Su<sup>1,2,*</sup>

<sup>1</sup> School of Information Science and Technology, Beijing Forestry University, Beijing 100083, China<br>
<sup>2</sup> Key Laboratory of Smart National Park in Hebei Province, Beijing 100083, China<br>
<sup>3</sup> Sichuan Forestry and Grassland Survey and Planning Institute, Chengdu 610081, China<br>
<sup>*</sup> Corresponding author

Spectral-LISA is a language-guided remote-sensing segmentation model that extends [LISA](https://github.com/JIA-Lab-research/LISA) from RGB images to four-channel RGB+NIR imagery.

## November 2026 reproduction update

The [FLAIR reproduction guide](reproducibility/flair_2026/README.md) contains the
executed source snapshots, four-method training commands, independent-test and
autonomous-generation evaluators, fixed configurations, and checkpoint identifiers.
Use those entry points for the revised manuscript's FLAIR category experiments.
The root commands below retain the earlier general interface.

The unified **Potsdam-Reasoning and FLAIR-Reasoning** dataset is available at
[Zenodo DOI 10.5281/zenodo.24563286](https://doi.org/10.5281/zenodo.24563286).
It provides instructions, split manifests, prompt metadata, reviewed FLAIR spatial
masks and reconstruction scripts. Source imagery must be obtained from its providers.

| FLAIR independent test, 3 seeds | gIoU (%) | cIoU (%) | mIoU (%) |
|---|---:|---:|---:|
| Direct 4-ch | 58.78 ± 0.15 | 64.81 ± 0.12 | 67.57 ± 0.14 |
| SAM-Adapter | 58.11 ± 0.10 | 64.27 ± 0.10 | 66.98 ± 0.13 |
| SAM-LoRA r64 | 61.75 ± 0.13 | 65.95 ± 0.28 | 69.12 ± 0.21 |
| Spectral-LISA | **61.86 ± 0.15** | **67.84 ± 0.20** | **70.89 ± 0.17** |

Values are the manuscript-reported mean ± sample standard deviation over seeds
42, 123 and 3407 on 42,398 test queries. These reporting values are separate from
runtime evaluation outputs; the evaluator computes metrics from predictions.
Model weights and a published paper DOI are not included in this code update.

## Method

LISA-RS keeps the pretrained CLIP/LLaVA language-vision path and the frozen RGB SAM ViT-H encoder. A trainable spectral side network consumes all four bands and injects its features into selected SAM transformer blocks.

```mermaid
flowchart LR
    I[RGB + NIR patch] --> R[RGB channels]
    I --> S[SPCA]
    S --> C[Spectral CNN / SSN]
    C --> M[MSSB]
    R --> V[Frozen SAM ViT-H]
    M --> G[Zero-initialized gated fusion / ZGFM]
    G --> V
    Q[Text instruction] --> L[CLIP + LLaVA with LoRA]
    L --> E[SEG token embedding]
    V --> D[SAM mask decoder]
    E --> D
    D --> O[Binary segmentation mask]
```

The released ablation ladder isolates the contribution of each component:

| `--variant` | SSN | SPCA | MSSB | ZGFM | zero initialization |
|---|:---:|:---:|:---:|:---:|:---:|
| `baseline-rgb` | — | — | — | — | — |
| `baseline-rgbnir` | — | — | — | — | — |
| `ablation-ssn` | ✓ | — | — | — | — |
| `ablation-spca` | ✓ | ✓ | — | — | — |
| `ablation-mssb` | ✓ | ✓ | ✓ | — | — |
| `ablation-zgfm` | ✓ | ✓ | ✓ | ✓ | — |
| `full` | ✓ | ✓ | ✓ | ✓ | ✓ |

SPCA is spectral perceptual channel attention, MSSB is the multi-scale spectral block, and ZGFM is the gated fusion module. Fusion-location experiments are also exposed through `fusion-early`, `fusion-k2`, `fusion-k8`, and `fusion-late`.

## Repository layout

```text
LISA-RS/
├── model/                  # LISA-RS, baselines, ablations, SAM and LLaVA
├── utils/LISA_4C/          # dataset, training, evaluation and shared metrics
├── scripts/                # stable public command-line entry points
├── docs/                   # data and reproduction documentation
├── tests/                  # lightweight metric/sampler/source tests
└── legacy/                 # archived prototypes; not part of the public API
```

The earlier general interfaces are the three files in `scripts/`; the revised FLAIR experiments use `reproducibility/flair_2026/run.py`. Files under `legacy/` are retained only for research provenance and may contain obsolete assumptions.

## Installation

The reproduction environment targets Linux, Python 3.10, CUDA 11.7, PyTorch 1.13.1, and DeepSpeed 0.9.5.

```bash
conda create -n lisa-rs python=3.10 -y
conda activate lisa-rs
pip install -r requirements.txt
```

Download the SAM ViT-H checkpoint:

```bash
mkdir -p weights
wget -P weights https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

By default, the code loads `xinlai/LISA-7B-v1` and `openai/clip-vit-large-patch14-336` from Hugging Face. Local paths can be supplied with CLI options or environment variables:

```bash
export LISA_RS_BASE_MODEL=/path/to/LISA-7B-v1
export LISA_RS_VISION_TOWER=/path/to/clip-vit-large-patch14-336
export LISA_RS_SAM_CHECKPOINT=/path/to/sam_vit_h_4b8939.pth
```

`flash-attn` is optional for the inherited LLaVA utilities and is not imported by the main LISA-RS training entry point.

## Data

LISA-RS expects four-channel NumPy arrays, indexed semantic masks, and a JSON conversation list. The default source channel order is `R,G,B,NIR`; use `--rgb_indices 1,2,3` for `NIR,R,G,B` arrays. The loader always canonicalizes tensors to RGB plus the remaining auxiliary band before they enter the model.

See [docs/data.md](docs/data.md) for the exact schema, class IDs, directory layout, and preprocessing contract.

## Training

List all maintained recipes:

```bash
python scripts/train.py --list-variants
```

Train the full model from the repository root:

```bash
deepspeed --master_port 24999 scripts/train.py \
  --variant full \
  --train_json data/potsdam/train.json \
  --val_json data/potsdam/val.json \
  --dataset_base_dir data/potsdam \
  --val_dataset_base_dir data/potsdam \
  --vision_pretrained weights/sam_vit_h_4b8939.pth \
  --exp_name lisa-rs-full
```

Use the same command with another `--variant` for a baseline or ablation. Recipe-specific options are available with:

```bash
python scripts/train.py --variant full --help
```

Each run writes its resolved arguments to `runs/<exp_name>/config.json`, TensorBoard events and logs beside it, the latest DeepSpeed state to `ckpt_model/`, and the checkpoint with the best validation gIoU to `best_model/`. Existing `ckpt_model/` state is resumed automatically; disable this with `--no-auto-resume`.

The complete default recipe and resume semantics are documented in [docs/reproduction.md](docs/reproduction.md).

## Evaluation

Point `--ckpt_path` either to `best_model/` or directly to the `mp_rank_00_model_states.pt` inside a ZeRO-2 checkpoint tag:

```bash
python scripts/evaluate.py \
  --model_type full \
  --test_json data/potsdam/test.json \
  --test_base_dir data/potsdam \
  --ckpt_path runs/lisa-rs-full/best_model \
  --model_name LISA-RS \
  --out_dir outputs/test
```

Set `--model_type` to the same public variant name used during training; all baselines, component ablations, fusion variants, and the full model are registered. The evaluator exports per-sample overlays, CSV/JSON records, per-class metrics, mIoU, mAcc, mF1, gIoU, and cIoU. All paths use the same SAM-logit threshold (`logit > 0`, equivalent to probability `> 0.5`), retain real zero-IoU classes in macro averages, and ignore mask label 255.

If a checkpoint was trained with non-default LoRA, projection, image-size, or channel-order settings, pass the matching evaluation options recorded in that run's `config.json`; see `python scripts/evaluate.py --help`.

For aligned cross-variant prediction exports, run:

```bash
python scripts/compare.py --help
```

## Tests

The lightweight suite does not download weights or data:

```bash
python -m unittest discover -s tests -v
python -m compileall model utils/LISA_4C scripts tests
```

Full GPU training and checkpoint inference require the external model weights and dataset and are therefore not part of the lightweight suite.

## Citation

Please cite the Spectral-LISA paper once its final bibliographic record is available. Software citation metadata is provided in [`CITATION.cff`](CITATION.cff). This project is built on LISA:

```bibtex
@inproceedings{lai2024lisa,
  title={LISA: Reasoning Segmentation via Large Language Model},
  author={Lai, Xin and Tian, Zhuotao and Chen, Yukang and Li, Yanwei and Yuan, Yuhui and Liu, Shu and Jia, Jiaya},
  booktitle={CVPR},
  year={2024}
}
```

## Acknowledgements and license

This repository builds on [LISA](https://github.com/JIA-Lab-research/LISA), [LLaVA](https://github.com/haotian-liu/LLaVA), and [Segment Anything](https://github.com/facebookresearch/segment-anything). See [NOTICE](NOTICE) for attribution.

The software is released under the [Apache License 2.0](LICENSE). Dataset and model-weight licenses are separate; users must follow the terms of their respective providers.
