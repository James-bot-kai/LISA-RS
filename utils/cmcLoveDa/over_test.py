import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import CLIPImageProcessor
from model.llava import conversation as conversation_lib
from utils.utils import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from utils.utils import ANSWER_LIST, SHORT_QUESTION_LIST

class LoveDADatasetForTrain(Dataset):
    """
    LoveDA dataset for LISA training (multi-class expanded).
    - Each sample corresponds to (image, one class, binary mask, prompt).
    """
    def __init__(self, root, tokenizer, vision_tower, transform=None, image_size=1024):
        self.root = root
        self.transform = transform
        self.image_size = image_size
        self.tokenizer = tokenizer
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(
            vision_tower,
            local_files_only=True
        )

        self.classes = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agriculture']  # LoveDA 7 classes
        self.samples = self._load_samples()
        self.short_question_list = SHORT_QUESTION_LIST
        self.answer_list = ANSWER_LIST

    def _load_samples(self):
        """只加载一张图像的一个类别（例如：第一个图像中的 building=2）"""
        image_dir = os.path.join(self.root, "Urban/images_png")
        mask_dir = os.path.join(self.root, "Urban/masks_png")

        # 获取所有图像文件并排序（确保可复现）
        image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

        if not image_files:
            raise ValueError("No images found in the directory!")

        # 只取第一张图像
        name = image_files[0]
        img_path = os.path.join(image_dir, name)
        mask_path = os.path.join(mask_dir, name.replace('.jpg', '.png').replace('.jpeg', '.png'))

        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        # 读取 mask 并找出所有前景类（2~7）
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.int64)
        unique_classes = np.unique(mask)
        # 保留前景类：2~7（排除 background=1 和 no-data=0）
        foreground_classes = unique_classes[(unique_classes >= 2) & (unique_classes <= 7)]

        if len(foreground_classes) == 0:
            raise ValueError("No foreground classes found in the first image!")

        # 只取第一个前景类（比如 building=2）
        cls_idx = foreground_classes[0]

        print(f"✅ Overfitting test: using image {name}, class_id={cls_idx} ({self.classes[cls_idx - 1]})")

        return [(img_path, mask_path, cls_idx)]  # 只返回一个样本

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path, cls_idx = self.samples[idx]
        image = cv2.imread(img_path)[..., ::-1]  # BGR -> RGB
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.int64)

        h, w = image.shape[:2]
        scale = self.image_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        # resize
        image = cv2.resize(image, (new_w, new_h))
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(np.int64)

        # pad to square
        pad_h = self.image_size - new_h
        pad_w = self.image_size - new_w
        if pad_h > 0 or pad_w > 0:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=1)

        # to tensor
        image_tensor = self.transform(image)  # [3, H, W]
        mask_tensor = torch.from_numpy(mask).long()  # [H, W]

        # CLIP image
        image_clip = self.clip_image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]

        # prompt
        cls_name = self.classes[cls_idx - 1]  # 因为背景=1

        # 构造问题和答案
        questions = []
        answers = []
        sampled_classes = [cls_name]

        question_template = random.choice(self.short_question_list)
        questions.append(question_template.format(class_name=cls_name.lower()))

        answers.append(random.choice(self.answer_list))

        # 构建 conversation prompt
        conversations = []
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], questions[0])
        conv.append_message(conv.roles[1], answers[0])
        conversations.append(conv.get_prompt())

        # binary mask
        binary_mask = (mask == cls_idx).astype(np.float32)
        binary_mask_tensor = torch.from_numpy(binary_mask).unsqueeze(0)  # [1, H, W]

        resize = (new_h, new_w)

        print(f"Sample {idx}: cls_idx={cls_idx}, binary_mask sum={binary_mask.sum()}")

        # ⚡️返回 10 个字段，和 collate_fn 对齐
        return (
            img_path,  # image_path
            image_tensor,  # images
            image_clip,  # images_clip
            conversations,  # conversations (list)
            binary_mask_tensor,  # masks
            mask_tensor,  # label
            resize,  # resize
            [cls_name],  # questions
            [cls_name],  # sampled_classes
            False  # inference
        )
