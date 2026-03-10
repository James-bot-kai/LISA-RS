import json
import os
import random
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from model.llava import conversation as conversation_lib
from utils.utils import DEFAULT_IMAGE_TOKEN


class JsonPotsdamReasoningDataset(Dataset):
    """
    Potsdam dataset reading from JSON, supporting 4-channel .npy patches
    and complex reasoning prompts for LISA training.
    """

    def __init__(self, json_path, base_dir, tokenizer, vision_tower, image_size=1024, clip_image_size=336,
                 rgb_indices=[0, 1, 2]):
        """
        Args:
            json_path: 你的 JSON 数据集文件路径 (例如: 'potsdam_reasoning.json')
            base_dir: 图片和 mask 的根目录，用于拼接 JSON 中的相对路径
            rgb_indices: Potsdam 4通道数据的 RGB 顺序 (如果是 IR-R-G-B，请传入 [1, 2, 3])
        """
        self.base_dir = base_dir
        self.image_size = image_size
        self.clip_size = clip_image_size
        self.tokenizer = tokenizer
        self.rgb_indices = rgb_indices

        # 读取你构建好的复杂推理 JSON 文件
        with open(json_path, 'r', encoding='utf-8') as f:
            self.samples = json.load(f)

        # Potsdam ISPRS 6 classes 的映射字典
        self.class_map = {
            'impervious surface': 0,
            'building': 1,
            'low vegetation': 2,
            'tree': 3,
            'car': 4,
            'background': 5
        }

        # --- 归一化参数 ---
        # 1. CLIP 均值/方差 (必须是 RGB 3通道)
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

        # 2. SAM 均值/方差 (保留你原来的 4 通道设置，适配你的 SideTunedImageEncoder)
        self.sam_mean = torch.tensor([0.485, 0.456, 0.406, 0.449]).view(4, 1, 1)
        self.sam_std = torch.tensor([0.229, 0.224, 0.225, 0.226]).view(4, 1, 1)

    def __len__(self):
        return len(self.samples)

    def preprocess_for_sam(self, img_tensor):
        # 保持 4 通道输出，直接做归一化
        return (img_tensor - self.sam_mean) / self.sam_std

    def preprocess_for_clip(self, img_tensor):
        # 仅提取 RGB 三通道给 CLIP
        img_rgb = img_tensor[self.rgb_indices, :, :]
        img_resized = F.interpolate(
            img_rgb.unsqueeze(0),
            size=(self.clip_size, self.clip_size),
            mode='bicubic',
            align_corners=False
        ).squeeze(0)
        return (img_resized - self.clip_mean) / self.clip_std

    def __getitem__(self, idx):
        item = self.samples[idx]

        # 解析 JSON 路径
        img_path = os.path.join(self.base_dir, item["image_path_rgb"])
        mask_path = os.path.join(self.base_dir, item["mask_path"])

        # 从 JSON 获取当前采样的类别，并映射为数字 ID
        sampled_class_str = item["sampled_classes"][0]
        cls_idx = self.class_map[sampled_class_str.lower()]

        # 1. Load Image (NPY) - 移除了 try...except
        image_np = np.load(img_path)  # [H, W, 4]

        # 2. Load Mask (PNG or NPY)
        if mask_path.endswith('.npy'):
            mask_np = np.load(mask_path)
        else:
            mask_np = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        mask_np = mask_np.astype(np.int64)

        # 3. Geometric Transform (保持长宽比的 Resize 和 Pad)
        h, w = image_np.shape[:2]

        if h != self.image_size or w != self.image_size:
            scale = self.image_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)

            # 4通道用 INTER_LINEAR，Mask 必须用 INTER_NEAREST
            image_np = cv2.resize(image_np, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            mask_np = cv2.resize(mask_np, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            pad_h = self.image_size - new_h
            pad_w = self.image_size - new_w
            if pad_h > 0 or pad_w > 0:
                # 图像用 0 补边
                image_np = np.pad(image_np, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
                # 🚨 致命 Bug 修复：Mask 绝对不能用 0 补边，必须用 255！
                mask_np = np.pad(mask_np, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=255)

        # 4. To Tensor
        image_tensor = torch.from_numpy(image_np).float().permute(2, 0, 1) / 255.0  # [4, H, W]
        mask_tensor = torch.from_numpy(mask_np).long()

        # 5. Preprocess
        image_sam_tensor = self.preprocess_for_sam(image_tensor)
        image_clip_tensor = self.preprocess_for_clip(image_tensor)

        # 6. Prompt Construction (从 JSON 读取对话)
        human_text = item["conversations"][0]["value"]
        gpt_text = item["conversations"][1]["value"]

        # 确保 <image> 标签被替换为 LISA 底层识别的 Token
        human_text = human_text.replace("<image>", DEFAULT_IMAGE_TOKEN).strip()

        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], human_text)
        conv.append_message(conv.roles[1], gpt_text)
        conversations = [conv.get_prompt()]

        # 7. Binary Mask (提取当前提问对应类别的二值 Mask)
        binary_mask = (mask_np == cls_idx).astype(np.float32)
        binary_mask_tensor = torch.from_numpy(binary_mask).unsqueeze(0)

        resize_info = (image_np.shape[0], image_np.shape[1])  # 记录 pad 后的实际尺寸

        return (
            img_path,
            image_sam_tensor,
            image_clip_tensor,
            conversations,
            binary_mask_tensor,
            mask_tensor,
            resize_info,
            [sampled_class_str],
            [sampled_class_str],
            False
        )