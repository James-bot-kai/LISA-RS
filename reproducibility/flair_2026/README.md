# FLAIR four-method reproduction

This directory publishes the executed model, data-loader, training and evaluation
implementations for the FLAIR category experiments in **Spectral-LISA:
Cross-Depth Multispectral Adaptation for Language-Guided Remote-Sensing
Segmentation**. It supplements the earlier interfaces at the repository root.

## What is included

- Full, Direct 4-ch, SAM-LoRA r64 and SAM-Adapter training recipes: seeds
  42/123/3407, 22,208 optimizer updates, 44,416 training queries, 1,600 development
  queries and 42,398 independent test queries.
- The exact model/utils source snapshots used for the completed runs, including
  gradient checkpointing, compact trainable checkpoints and shared initialization.
- The baseline **training-compatible BF16 engine** evaluator. Replacing this
  route with the generic root evaluator is not an equivalent reproduction.
- Reference-response and autonomous-generation evaluation for Full/Direct.
  Generation receives only the image and human request; missing or multiple
  `[SEG]` tokens produce an empty mask and remain in the denominator.
- Fixed sampler order, source hashes, selected-checkpoint identifiers, protocol,
  prompt metadata and manuscript summary tables.

`snapshot/` and `overlays/` retain byte-identical scientific source files.
`runtime_manifest.json` maps each executed runtime to these files and their
SHA-256 values. `runtime.py` assembles and verifies isolated runtime directories
under ignored `.runtime/`; the legacy root `model/` and `utils/` are not changed.
The public wrappers remove server transfer waiting and private path dependencies,
and validate the published manifests instead. They retain the original training
configuration, sampler checks, gradient audits and checkpoint-loading checks.
Cross-run shared-initialization hashes are recorded per run; the public launcher
does not assume access to private prior-run audit directories.

## Environment and data

Use Linux, Python 3.10, CUDA 11.7 and the pinned root `requirements.txt`.
Training and evaluation require one CUDA GPU visible to the process. The original
baseline runs used an A800; memory requirements depend on the method. Installing
the packages or passing CPU checks does not establish GPU numerical equivalence.

Download the unified dataset archive at
[10.5281/zenodo.24563286](https://doi.org/10.5281/zenodo.24563286) and extract
`FLAIR-Reasoning-v1.0.0.zip`. Obtain source images and labels from IGN under their
own terms. Use the **dataset archive's** `scripts/prepare_sources.py` to prepare
the source arrays and mapped labels, for example:

```bash
python /path/to/FLAIR-Reasoning-v1.0.0/scripts/prepare_sources.py \
  --raw-images /path/to/official/images --raw-labels /path/to/official/labels \
  --output /path/to/prepared \
  --splits category_train category_dev category_test
```

The prepared directory must contain `images_4c_npy/` and `masks_common/`.
Use the byte-identical JSON files under the archive's `original_manifests/`,
not reformatted exports or the common JSONL interchange schema. The launcher
checks their SHA-256 values and counts. Paths inside them are relative to the
prepared directory. No source imagery is redistributed in this code repository.

Arrange separately obtained base weights as:

```text
/path/to/weights/
  LISA-7B-v1/                   # xinlai/LISA-7B-v1
  clip-vit-large-patch14-336/    # openai/clip-vit-large-patch14-336
  sam_vit_h_4b8939.pth
```

The SAM weight download is linked in the root README. Base model licenses apply.
Trained Spectral-LISA/baseline weights are **not included in this release**.
Their recorded identifiers are in `paper/checkpoint_identifiers.json`. Evaluation
requires a selected compact checkpoint obtained separately or produced by training.

## Train

From the repository root, first inspect a command with `--dry-run`:

```bash
python reproducibility/flair_2026/run.py train \
  --method full --seed 42 \
  --release /path/to/FLAIR-Reasoning-v1.0.0 \
  --prepared /path/to/prepared --weights /path/to/weights \
  --output /path/to/new-full-s42 --dry-run
```

Remove `--dry-run` to execute. Method choices are `full`, `baseline-rgbnir`,
`sam-lora-r64`, and `sam-adapter`; repeat separately for seeds 123 and 3407.
Each output directory must be new or empty. The launcher does not resume or
overwrite existing runs. Do not launch four processes onto the same GPU.
Use `--gpu 0` (or another local numeric device index) to select a device.
If omitted, the launcher uses a single numeric `CUDA_VISIBLE_DEVICES` value,
or GPU 0 when that variable is unset. DeepSpeed receives an explicit device
inclusion; standalone inference receives the same visibility restriction.

Training uses batch size 1, gradient accumulation 2, AdamW learning rate 3e-5,
64 reporting intervals of 347 updates, and validation every 8 intervals
(2,776 updates). These 64 intervals collectively consume one fixed 44,416-query
sampler pass; they are not 64 full data passes. Checkpoint selection uses
development gIoU only. The selected state is written under
`experiments/flair-<method>-s<seed>/best_model/trainable_state.pt`.

Direct 4-ch trains the four-channel input embedding and the first two SAM blocks.
Its historical `requires_grad` count also includes a CLIP embedding that receives
no gradient because CLIP is evaluated under `no_grad`; this implementation is
preserved. Do not interpret that flagged count as effective updated parameters.

## Evaluate

First reproduce the selected checkpoint's **validation** score, then run test:

```bash
python reproducibility/flair_2026/run.py evaluate \
  --method sam-lora-r64 --seed 42 \
  --release /path/to/FLAIR-Reasoning-v1.0.0 \
  --prepared /path/to/prepared --weights /path/to/weights \
  --checkpoint /path/to/best_model/trainable_state.pt \
  --split validation --output /path/to/new-lora-s42-validation
```

Repeat with `--split test` and a different output directory. The baseline
evaluator initializes the training-compatible engine and verifies every saved
tensor after loading; it exits after inference and performs **zero optimizer
updates**. Its internal `phase=smoke` selects the short initialization recipe;
it does not restrict evaluation to a small subset.

For Full/Direct, `--mode both` evaluates reference-conditioned masks and
autonomous generation using the same selected checkpoint. Generation is greedy,
one beam and at most 128 new tokens. The manuscript generation supplement uses
seed 42 only. A valid `[SEG]` output is a format condition, not mask accuracy.

Each evaluation exports `records.jsonl`, `result.json`, a checkpoint-load audit
and progress summaries. Records contain IoU and TP/FP/FN/TN; the result includes
class, domain and target-area breakdowns. Metrics are fractions in runtime JSON:
gIoU averages query IoUs; cIoU pools foreground counts; mIoU macro-averages the
per-class pooled foreground IoUs. Reporting percentages multiplies by 100.

```bash
python reproducibility/flair_2026/summarize.py \
  /path/to/s42-test/result.json /path/to/s123-test/result.json \
  /path/to/s3407-test/result.json
```

The summary uses sample standard deviation (`ddof=1`) and checks that the three
checkpoints are distinct and use the same method and complete published test.
It computes solely from supplied results. Files under `paper/` are manuscript
reporting metadata and are never loaded as expected outputs or metric overrides
by training, evaluation or aggregation. The release does not claim that every
manuscript aggregate has been re-derived from the archived checkpoints.

## Scope and validation

This directory covers FLAIR **category** training and evaluation. FLAIR spatial
development protocols and Potsdam controls are documented separately in the
manuscript and data archive. The 205-query Potsdam development evaluation must
not be relabelled as the 444-query test. This release does not add an independent
spatial test or perform new training.

CPU checks:

```bash
python -m unittest discover -s reproducibility/flair_2026/tests -v
```

These check source hashes, recipe routing, aggregation and CPU metrics. The
portable wrappers have not yet been rerun end-to-end on CUDA as part of this
code publication; the scientific source snapshots come from completed GPU runs.

SAM-Adapter files retain their upstream MIT license and commit
`041277f864ab0af43a580053089bda09ade6bbb6`. Other inherited notices remain intact;
see the root `NOTICE` and per-file headers.
