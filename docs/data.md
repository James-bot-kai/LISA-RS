# Data format

For the revised manuscript's FLAIR four-method experiments, use the
[November 2026 reproduction guide](../reproducibility/flair_2026/README.md).
The unified data archive is [10.5281/zenodo.24563286](https://doi.org/10.5281/zenodo.24563286).
The older examples below do not replace the fixed FLAIR experiment protocol.

## Directory layout

Paths stored in JSON may be absolute, but relative paths are recommended. They are resolved against the corresponding `--dataset_base_dir`, `--val_dataset_base_dir`, or `--test_base_dir`.

```text
data/potsdam/
├── train.json
├── val.json
├── test.json
├── images_4c_npy/
│   ├── patch_0001.npy
│   └── ...
└── masks/
    ├── patch_0001.png
    └── ...
```

## JSON schema

The top-level JSON value must be a list. Each item represents one image/instruction/class pair:

```json
[
  {
    "image_path_rgb": "images_4c_npy/patch_0001.npy",
    "mask_path": "masks/patch_0001.png",
    "sampled_classes": ["building"],
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nPlease segment the building in this image."
      },
      {
        "from": "gpt",
        "value": "Sure, the segmentation result is [SEG]."
      }
    ]
  }
]
```

Required fields:

- `image_path_rgb`: path to an `H × W × 4` NumPy array. The historical field name is retained for compatibility even though the array contains four bands.
- `mask_path`: path to an `H × W` indexed PNG or NumPy array.
- `sampled_classes`: a non-empty list; the first value is the class queried by this item.
- `conversations`: at least one human turn and one assistant turn. The prompt must include `<image>` and the answer must contain `[SEG]` when a mask is expected.

Image and mask dimensions must match. Images may contain values in `[0, 1]` or `[0, 255]`.

## Class IDs

| Mask value | Class string |
|---:|---|
| 0 | `impervious surface` |
| 1 | `building` |
| 2 | `low vegetation` |
| 3 | `tree` |
| 4 | `car` |
| 5 | `background` |
| 255 | ignored / invalid |

Class strings are normalized to lowercase and must match the table.

## Channel order

`--rgb_indices` identifies which three source-array channels are RGB and in what order. Examples:

| Source array order | Argument |
|---|---|
| R, G, B, NIR | `--rgb_indices 0,1,2` (default) |
| NIR, R, G, B | `--rgb_indices 1,2,3` |

The sole remaining source channel becomes the auxiliary spectral band. Internally, both training and inference receive a canonical `R,G,B,auxiliary` tensor; the frozen SAM branch reads RGB, while the side network reads all four channels.

## Geometric preprocessing

The image is resized so its longest side equals `--image_size` (1024 by default), then padded on the bottom and right to a square. The ground-truth mask remains at its original resolution. The loader records the unpadded resized size, allowing SAM postprocessing to crop padding before restoring a prediction to the exact mask resolution.

Inputs are converted to `[0, 1]`. The four-channel SAM tensor uses mean `(0.485, 0.456, 0.406, 0.449)` and standard deviation `(0.229, 0.224, 0.225, 0.226)`; zero padding is applied after normalization. The CLIP branch takes the unpadded resized RGB tensor, resizes it directly to `--clip_image_size × --clip_image_size`, and uses CLIP's mean `(0.48145466, 0.4578275, 0.40821073)` and standard deviation `(0.26862954, 0.26130258, 0.27577711)`.

This contract matters for non-square inputs. Do not pre-pad masks with class 0. If the source annotation has invalid pixels, encode them as 255.

## Dataset terms

Dataset files are intentionally excluded from Git. Obtain the imagery and labels from their official provider and follow its license/registration requirements. This repository's Apache-2.0 license applies to code, not to Potsdam imagery, annotations, LISA weights, SAM weights, or LLaVA/CLIP weights.
