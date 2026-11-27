"""JSON dataset for RGB+NIR reasoning segmentation.

Images are resized with their aspect ratio preserved and padded on the bottom
and right for the 1024 x 1024 SAM encoder.  Masks stay at their original
resolution.  ``resize_info`` records the unpadded image size so SAM can crop
padding before restoring predictions to the ground-truth resolution.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from model.llava import conversation as conversation_lib
from utils.LISA_4C.defaults import NIR_CONTROL_MODES, parse_rgb_indices
from utils.utils import DEFAULT_IMAGE_TOKEN


POTSDAM_CLASS_MAP = {
    "impervious surface": 0,
    "building": 1,
    "low vegetation": 2,
    "tree": 3,
    "car": 4,
    "background": 5,
}

NIR_NORMALIZATION_MEAN = 0.449


def apply_nir_control(
    image_rgb_nir: np.ndarray,
    mode: str,
    *,
    shuffled_nir: np.ndarray | None = None,
) -> np.ndarray:
    """Return an RGB+NIR image with a controlled fourth channel.

    ``mean`` produces an all-zero tensor after the dataset's NIR
    normalization. ``red-copy`` preserves four-channel model capacity while
    withholding any additional spectral information. ``shuffled`` expects the
    NIR plane of a different image, preserving the marginal band distribution
    while breaking spatial and scene correspondence.
    """

    if mode not in NIR_CONTROL_MODES:
        raise ValueError(
            f"unsupported NIR control mode {mode!r}; expected one of {NIR_CONTROL_MODES}"
        )
    if image_rgb_nir.ndim != 3 or image_rgb_nir.shape[-1] != 4:
        raise ValueError(
            f"controlled image must have shape H x W x 4, got {image_rgb_nir.shape}"
        )

    controlled = np.array(image_rgb_nir, dtype=np.float32, copy=True)
    if mode == "real":
        pass
    elif mode == "mean":
        controlled[:, :, 3] = NIR_NORMALIZATION_MEAN
    elif mode == "zero":
        controlled[:, :, 3] = 0.0
    elif mode == "red-copy":
        controlled[:, :, 3] = controlled[:, :, 0]
    else:
        if shuffled_nir is None:
            raise ValueError("shuffled NIR mode requires a donor NIR plane")
        donor = np.asarray(shuffled_nir, dtype=np.float32)
        if donor.shape != controlled.shape[:2]:
            raise ValueError(
                f"shuffled NIR shape {donor.shape} does not match image shape "
                f"{controlled.shape[:2]}"
            )
        controlled[:, :, 3] = donor
    return np.ascontiguousarray(controlled)


class JsonPotsdamReasoningDataset(Dataset):
    """Read four-channel ``.npy`` images and class masks from a JSON list.

    The expected image layout is ``H x W x 4`` with values in either ``[0, 1]``
    or ``[0, 255]``. ``rgb_indices`` describes the source channel order; the
    tensor is internally reordered to RGB + auxiliary band. The mask is a
    class-index PNG/NPY using the IDs in :data:`POTSDAM_CLASS_MAP`.
    """

    def __init__(
        self,
        json_path,
        base_dir,
        tokenizer,
        vision_tower=None,
        image_size=1024,
        clip_image_size=336,
        rgb_indices: Sequence[int] = (0, 1, 2),
        nir_mode: str = "real",
        nir_shuffle_seed: int = 42,
    ):
        del vision_tower  # Kept for compatibility with existing training calls.
        self.base_dir = os.fspath(base_dir)
        self.image_size = int(image_size)
        self.clip_size = int(clip_image_size)
        self.tokenizer = tokenizer
        self.rgb_indices = parse_rgb_indices(rgb_indices)
        self.channel_order = self.rgb_indices + tuple(
            index for index in range(4) if index not in self.rgb_indices
        )
        self.auxiliary_index = self.channel_order[3]
        self.nir_mode = str(nir_mode).strip().lower()
        if self.nir_mode not in NIR_CONTROL_MODES:
            raise ValueError(
                f"unsupported NIR control mode {self.nir_mode!r}; "
                f"expected one of {NIR_CONTROL_MODES}"
            )
        self.nir_shuffle_seed = int(nir_shuffle_seed)

        with open(json_path, "r", encoding="utf-8") as handle:
            self.samples = json.load(handle)
        if not isinstance(self.samples, list):
            raise ValueError(f"dataset JSON must contain a list, got {type(self.samples).__name__}")
        if not self.samples:
            raise ValueError("dataset JSON must contain at least one sample")

        self.shuffled_nir_path_by_image: dict[str, str] = {}
        if self.nir_mode == "shuffled":
            self.shuffled_nir_path_by_image = self._build_shuffled_nir_mapping()

        self.class_map = POTSDAM_CLASS_MAP
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
        self.sam_mean = torch.tensor(
            [0.485, 0.456, 0.406, NIR_NORMALIZATION_MEAN]
        ).view(4, 1, 1)
        self.sam_std = torch.tensor([0.229, 0.224, 0.225, 0.226]).view(4, 1, 1)

    def __len__(self):
        return len(self.samples)

    def preprocess_for_sam(self, image: torch.Tensor) -> torch.Tensor:
        return (image - self.sam_mean) / self.sam_std

    def preprocess_for_clip(self, image: torch.Tensor) -> torch.Tensor:
        image_rgb = image[:3]
        image_rgb = F.interpolate(
            image_rgb.unsqueeze(0),
            size=(self.clip_size, self.clip_size),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0)
        return (image_rgb - self.clip_mean) / self.clip_std

    def _resolve_path(self, relative_path: str) -> str:
        return relative_path if os.path.isabs(relative_path) else os.path.join(self.base_dir, relative_path)

    def _canonical_image_path(self, relative_path: str) -> str:
        return os.path.abspath(os.path.normpath(self._resolve_path(relative_path)))

    def _build_shuffled_nir_mapping(self) -> dict[str, str]:
        image_paths = []
        for index, item in enumerate(self.samples):
            if not isinstance(item, dict):
                raise ValueError(f"sample {index} must be a JSON object")
            relative_path = item.get("image_path_rgb")
            if not isinstance(relative_path, str) or not relative_path.strip():
                raise ValueError(
                    f"sample {index} field 'image_path_rgb' must be a non-empty path"
                )
            image_paths.append(self._canonical_image_path(relative_path))

        unique_paths = sorted(set(image_paths))
        if len(unique_paths) < 2:
            raise ValueError("shuffled NIR mode requires at least two unique source images")

        # A shuffled cyclic assignment is a deterministic derangement: every
        # source receives another image's NIR and duplicate prompt rows for the
        # same source always receive the same donor.
        rng = np.random.RandomState(self.nir_shuffle_seed)
        shuffled_indices = np.arange(len(unique_paths))
        rng.shuffle(shuffled_indices)
        mapping = {}
        for position, source_index in enumerate(shuffled_indices):
            donor_index = shuffled_indices[(position + 1) % len(shuffled_indices)]
            mapping[unique_paths[source_index]] = unique_paths[donor_index]
        return mapping

    @staticmethod
    def _load_image(path: str) -> np.ndarray:
        image = np.load(path)
        if image.ndim != 3 or image.shape[-1] != 4:
            raise ValueError(f"image must have shape H x W x 4, got {image.shape} from {path}")
        if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
            raise ValueError(f"image must contain finite numeric values: {path}")
        if image.size and (float(image.min()) < 0.0 or float(image.max()) > 255.0):
            raise ValueError(f"image values must lie in [0, 1] or [0, 255]: {path}")
        image = image.astype(np.float32, copy=False)
        if image.size and float(image.max()) > 1.0:
            image = image / 255.0
        return image

    def _load_shuffled_nir(self, image_path: str, shape: tuple[int, int]) -> np.ndarray:
        canonical_path = os.path.abspath(os.path.normpath(image_path))
        try:
            donor_path = self.shuffled_nir_path_by_image[canonical_path]
        except KeyError as exc:
            raise KeyError(f"no shuffled NIR donor registered for {image_path}") from exc
        donor = self._load_image(donor_path)
        donor_nir = donor[:, :, self.auxiliary_index]
        if donor_nir.shape != shape:
            donor_nir = cv2.resize(
                donor_nir,
                (shape[1], shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        return donor_nir

    @staticmethod
    def _load_mask(path: str) -> np.ndarray:
        mask = (
            np.load(path)
            if path.lower().endswith(".npy")
            else cv2.imread(path, cv2.IMREAD_UNCHANGED)
        )
        if mask is None:
            raise FileNotFoundError(f"could not read mask: {path}")
        if mask.ndim != 2:
            raise ValueError(f"mask must have shape H x W, got {mask.shape} from {path}")
        if not np.issubdtype(mask.dtype, np.integer):
            if not np.isfinite(mask).all() or not np.equal(mask, np.rint(mask)).all():
                raise ValueError(f"mask must contain finite integer class IDs: {path}")
        return mask.astype(np.int64, copy=False)

    def __getitem__(self, idx):
        item = self.samples[idx]
        if not isinstance(item, dict):
            raise ValueError(f"sample {idx} must be a JSON object")
        for key in ("image_path_rgb", "mask_path"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"sample {idx} field {key!r} must be a non-empty path")
        image_path = self._resolve_path(item["image_path_rgb"])
        mask_path = self._resolve_path(item["mask_path"])

        sampled_classes = item.get("sampled_classes") or []
        if (
            not isinstance(sampled_classes, Sequence)
            or isinstance(sampled_classes, (str, bytes))
            or not sampled_classes
        ):
            raise ValueError(f"sample {idx} sampled_classes must be a non-empty list")
        class_name = str(sampled_classes[0]).strip().lower()
        if class_name not in self.class_map:
            raise ValueError(f"sample {idx} uses unsupported class {class_name!r}")
        class_id = self.class_map[class_name]

        image = self._load_image(image_path)
        mask = self._load_mask(mask_path)
        original_height, original_width = image.shape[:2]
        if mask.shape != (original_height, original_width):
            raise ValueError(
                f"image/mask size mismatch for sample {idx}: "
                f"{image.shape[:2]} != {mask.shape}"
            )
        valid_ids = set(self.class_map.values()) | {255}
        unknown_ids = sorted(set(np.unique(mask).tolist()) - valid_ids)
        if unknown_ids:
            raise ValueError(
                f"sample {idx} mask contains unsupported class IDs: {unknown_ids}"
            )
        if not np.any(mask != 255):
            raise ValueError(f"sample {idx} mask contains no valid pixels")

        # Upscaling smaller patches is intentional: the encoder always receives
        # image_size pixels on its longest side, matching SAM preprocessing.
        scale = self.image_size / max(original_height, original_width)
        resized_height = max(1, round(original_height * scale))
        resized_width = max(1, round(original_width * scale))
        if (resized_height, resized_width) != (original_height, original_width):
            image = cv2.resize(
                image,
                (resized_width, resized_height),
                interpolation=cv2.INTER_LINEAR,
            )

        pad_height = self.image_size - resized_height
        pad_width = self.image_size - resized_width
        if pad_height < 0 or pad_width < 0:
            raise ValueError("resized image exceeds configured image_size")
        # Canonicalize all downstream tensors to RGB + auxiliary-band order,
        # then apply the counterfactual NIR input without changing RGB/CLIP.
        # The frozen SAM branch always reads the first three channels as RGB.
        image = np.ascontiguousarray(image[:, :, list(self.channel_order)])
        shuffled_nir = None
        if self.nir_mode == "shuffled":
            shuffled_nir = self._load_shuffled_nir(
                image_path,
                (resized_height, resized_width),
            )
        image = apply_nir_control(
            image,
            self.nir_mode,
            shuffled_nir=shuffled_nir,
        )
        image_tensor = torch.from_numpy(image).float().permute(2, 0, 1)
        image_clip_tensor = self.preprocess_for_clip(image_tensor)
        image_sam_tensor = self.preprocess_for_sam(image_tensor)
        if pad_height or pad_width:
            # SAM normalizes first and pads with zero in normalized space.
            image_sam_tensor = F.pad(
                image_sam_tensor,
                (0, pad_width, 0, pad_height),
                mode="constant",
                value=0.0,
            )

        conversations = item.get("conversations") or []
        if len(conversations) < 2:
            raise ValueError(f"sample {idx} must contain a user and assistant conversation turn")
        if not all(isinstance(turn, dict) and "value" in turn for turn in conversations[:2]):
            raise ValueError(f"sample {idx} has malformed conversation turns")
        human_text = str(conversations[0]["value"]).strip()
        assistant_text = str(conversations[1]["value"]).strip()
        if DEFAULT_IMAGE_TOKEN not in human_text:
            raise ValueError(f"sample {idx} user prompt must contain {DEFAULT_IMAGE_TOKEN}")
        if "[SEG]" not in assistant_text:
            raise ValueError(f"sample {idx} assistant answer must contain [SEG]")

        conversation = conversation_lib.default_conversation.copy()
        conversation.messages = []
        conversation.append_message(conversation.roles[0], human_text)
        conversation.append_message(conversation.roles[1], assistant_text)

        binary_mask_array = (mask == class_id).astype(np.float32)
        # Shared mask losses interpret negative targets as invalid pixels.
        binary_mask_array[mask == 255] = -1.0
        binary_mask = torch.from_numpy(binary_mask_array).unsqueeze(0)
        label = torch.from_numpy(np.ascontiguousarray(mask)).long()

        return (
            image_path,
            image_sam_tensor,
            image_clip_tensor,
            [conversation.get_prompt()],
            binary_mask,
            label,
            (resized_height, resized_width),
            [class_name],
            [class_name],
            False,
        )
