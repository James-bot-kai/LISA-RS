# utils/cmc/LoveDADatasetForEval.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import CLIPImageProcessor
from model.llava.conversation import conv_templates  # ✅ 关键：使用 conv_templates
from utils.utils import DEFAULT_IMAGE_TOKEN

class LoveDADatasetForEval(Dataset):
    """
    LoveDA dataset for LISA evaluation (multi-class, one sample per image).
    LoveDA class IDs:
        1: background
        2: building
        3: road
        4: water
        5: barren
        6: forest
        7: agriculture
    """
    def __init__(self, root, vision_tower, image_size=1024, split="Urban"):
        self.root = root
        self.image_size = image_size
        self.split = split

        self.class_id_to_name = {
            2: "building",
            3: "road",
            4: "water",
            5: "barren",
            6: "forest",
            7: "agriculture"
        }
        self.foreground_class_ids = list(self.class_id_to_name.keys())  # [2,3,4,5,6,7]

        self.clip_image_processor = CLIPImageProcessor.from_pretrained(
            vision_tower,
            local_files_only=True
        )

        self.samples = self._load_image_paths()

    def _load_image_paths(self):
        samples = []
        image_dir = os.path.join(self.root, self.split, "images_png")
        mask_dir = os.path.join(self.root, self.split, "masks_png")
        for name in sorted(os.listdir(image_dir)):
            if not name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img_path = os.path.join(image_dir, name)
            mask_name = name.replace('.jpg', '.png').replace('.jpeg', '.png')
            mask_path = os.path.join(mask_dir, mask_name)
            if os.path.exists(mask_path):
                samples.append((img_path, mask_path))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        # Load image and mask
        image = cv2.imread(img_path)[..., ::-1]  # BGR -> RGB
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.int64)  # values: 1~7

        orig_h, orig_w = image.shape[:2]

        # Resize long side to image_size
        scale = self.image_size / max(orig_h, orig_w)
        new_h, new_w = int(orig_h * scale), int(orig_w * scale)
        image_resized = cv2.resize(image, (new_w, new_h))
        mask_resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        # Pad to square (1024x1024)
        pad_h = self.image_size - new_h
        pad_w = self.image_size - new_w
        image_padded = np.pad(image_resized, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
        mask_padded = np.pad(mask_resized, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=1)

        # Convert to tensor
        image_tensor = torch.from_numpy(image_padded).permute(2, 0, 1).float() / 255.0  # [3, H, W]
        mask_tensor = torch.from_numpy(mask_padded).long()  # [H, W]

        # CLIP input (original image)
        image_clip = self.clip_image_processor(images=image, return_tensors="pt")["pixel_values"][0]

        # Build prompts and GT masks for all 6 foreground classes
        prompts = []
        gt_masks = []
        present_classes = []  # ✅ 记录实际存在的类别 ID

        for cls_id in self.foreground_class_ids:
            cls_name = self.class_id_to_name[cls_id]
            prompt_text = f"Segment the {cls_name}."
            prompt = f"{DEFAULT_IMAGE_TOKEN}\n{prompt_text}"

            # ✅ 使用 conv_templates 避免状态污染
            conv = conv_templates["llava_v1"].copy()
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], "")  # empty response for inference
            conv_prompt = conv.get_prompt()
            prompts.append(conv_prompt)

            #binary_mask = (mask == cls_id).astype(np.float32)  # original resolution
            binary_mask = (mask_padded == cls_id).astype(np.float32)  # resized + padded
            gt_masks.append(torch.from_numpy(binary_mask))

            # ✅ 记录该类别是否在当前图像中存在
            if binary_mask.any():
                present_classes.append(cls_id)

        return {
            "image_tensor": image_tensor,
            "image_clip": image_clip,
            "prompts": prompts,              # list of 6 prompts
            "gt_masks": gt_masks,            # list of 6 masks
            "present_classes": present_classes,  # list of actual class IDs present
            "resize": (new_h, new_w),
            "original_size": (orig_h, orig_w),
            "image_path": img_path,
        }