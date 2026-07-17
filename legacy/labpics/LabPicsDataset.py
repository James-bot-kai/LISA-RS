import numpy as np
import cv2
import torch
import random
from torch.utils.data import Dataset, DataLoader
import os
from transformers import CLIPImageProcessor

from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX)
from model.llava import conversation as conversation_lib
from utils.utils import ANSWER_LIST, SHORT_QUESTION_LIST

class LabPicsDataset(Dataset):
    def __init__(self, data_dir, transform=None, verbose=True, print_freq=100):
        self.data_dir = data_dir
        self.transform = transform
        self.verbose = verbose
        self.print_freq = print_freq  # 每多少个样本打印一次信息
        self.data = self._load_data()

        # 初始化检查数据集
        self._check_integrity()

        if self.verbose:
            print(f"[LabPicsDataset] Loaded {len(self.data)} valid samples from {self.data_dir}")

    def _load_data(self):
        data = []
        image_folder = os.path.join(self.data_dir, "Image")
        annotation_folder = os.path.join(self.data_dir, "Instance")

        # 允许的图片扩展名
        valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

        for name in os.listdir(image_folder):
            # 过滤掉非图片文件
            if not name.lower().endswith(valid_exts):
                continue

            img_path = os.path.join(image_folder, name)
            ann_path = os.path.join(annotation_folder, name.rsplit(".", 1)[0] + ".png")

            data.append({"image": img_path, "annotation": ann_path})
        return data

    def _check_integrity(self):
        """初始化时检查文件存在性和可读性"""
        missing_images, missing_anns, unreadable_images, unreadable_anns = [], [], [], []

        for entry in self.data:
            if not os.path.exists(entry["image"]):
                missing_images.append(entry["image"])
            else:
                if cv2.imread(entry["image"]) is None:
                    unreadable_images.append(entry["image"])

            if not os.path.exists(entry["annotation"]):
                missing_anns.append(entry["annotation"])
            else:
                if cv2.imread(entry["annotation"]) is None:
                    unreadable_anns.append(entry["annotation"])

        if missing_images:
            print(f"[ERROR] Missing image files ({len(missing_images)}):")
            for p in missing_images:
                print("   ", p)

        if unreadable_images:
            print(f"[ERROR] Unreadable image files ({len(unreadable_images)}):")
            for p in unreadable_images:
                print("   ", p)

        if missing_anns:
            print(f"[ERROR] Missing annotation files ({len(missing_anns)}):")
            for p in missing_anns:
                print("   ", p)

        if unreadable_anns:
            print(f"[ERROR] Unreadable annotation files ({len(unreadable_anns)}):")
            for p in unreadable_anns:
                print("   ", p)

        # 数据有问题就直接停止
        if missing_images or unreadable_images or missing_anns or unreadable_anns:
            raise RuntimeError("❌ Dataset integrity check failed. Please fix the above issues.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]

        # 读取并检查图像
        image = cv2.imread(entry["image"])
        image = image[..., ::-1]  # 转 RGB

        # 读取标注
        annotation = cv2.imread(entry["annotation"])

        # 调整大小
        r = min(1024 / image.shape[1], 1024 / image.shape[0])
        image = cv2.resize(image, (int(image.shape[1] * r), int(image.shape[0] * r)))
        annotation = cv2.resize(annotation, (int(annotation.shape[1] * r), int(annotation.shape[0] * r)),
                                interpolation=cv2.INTER_NEAREST)

        # 填充到 1024×1024
        if image.shape[0] < 1024:
            pad_h = 1024 - image.shape[0]
            image = np.concatenate([image, np.zeros([pad_h, image.shape[1], 3], dtype=np.uint8)], axis=0)
            annotation = np.concatenate([annotation, np.zeros([pad_h, annotation.shape[1], 3], dtype=np.uint8)], axis=0)
        if image.shape[1] < 1024:
            pad_w = 1024 - image.shape[1]
            image = np.concatenate([image, np.zeros([image.shape[0], pad_w, 3], dtype=np.uint8)], axis=1)
            annotation = np.concatenate([annotation, np.zeros([annotation.shape[0], pad_w, 3], dtype=np.uint8)], axis=1)

        # 合并材料和容器标签
        mat_map = annotation[:, :, 0]
        ves_map = annotation[:, :, 2]
        mat_map[mat_map == 0] = ves_map[mat_map == 0] * (mat_map.max() + 1)

        # 转成单一的二值 mask
        mask = (mat_map > 0).astype(np.uint8)

        # 随机点
        coords = np.argwhere(mask > 0)
        if len(coords) > 0:
            yx = coords[np.random.randint(len(coords))]
            point = [[yx[1], yx[0]]]
        else:
            point = [[np.random.randint(0, 1024), np.random.randint(0, 1024)]]

        if self.transform:
            image = self.transform(image)

        # 运行时输出
        if self.verbose and idx % self.print_freq == 0:
            print(f"[Dataset] idx={idx} | Image={entry['image']} | Mask sum={mask.sum()} | Point={point}")

        return image, mask, np.array(point, dtype=np.float32), np.ones([1])