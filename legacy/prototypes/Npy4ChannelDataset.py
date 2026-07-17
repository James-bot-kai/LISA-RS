import os
import random
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from model.llava import conversation as conversation_lib
from utils.utils import DEFAULT_IMAGE_TOKEN, ANSWER_LIST, SHORT_QUESTION_LIST

class NpyPotsdamDataset(Dataset):
    """
    Potsdam dataset (4-channel .npy patches) for LISA training.
    """
    def __init__(self, root, tokenizer, vision_tower, image_size=1024, clip_image_size=336, rgb_indices=[0, 1, 2]):
        """
        Args:
            root: 数据集根目录 (e.g., 'autodl-tmp/data/SegImage_Output_2')
            rgb_indices: Potsdam 4通道数据的 RGB 顺序。
                         如果你的 NPY 是 (IR, R, G, B)，则是 [1, 2, 3]。
                         如果是 (R, G, B, IR)，则是 [0, 1, 2]。请务必确认！
        """
        self.root = root
        self.image_size = image_size
        self.clip_size = clip_image_size
        self.tokenizer = tokenizer
        self.rgb_indices = rgb_indices

        # Potsdam ISPRS 6 classes
        # 0: Impervious surfaces (不透水表面)
        # 1: Building (建筑)
        # 2: Low vegetation (低植被)
        # 3: Tree (树)
        # 4: Car (车)
        # 5: Clutter/Background (杂物)
        self.classes = [
            'impervious surface', 
            'building', 
            'low vegetation', 
            'tree', 
            'car', 
            'Background'
        ]
        
        self.short_question_list = SHORT_QUESTION_LIST
        self.answer_list = ANSWER_LIST
        
        # 加载样本列表
        self.samples = self._load_samples()

        # --- 归一化参数 ---
        
        # 1. CLIP 均值/方差
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
        
        # 2. SAM 均值/方差 (4通道)
        # 假设数据已经是 0-255，之后归一化到 0-1
        self.sam_mean = torch.tensor([0.485, 0.456, 0.406, 0.449]).view(4, 1, 1) 
        self.sam_std = torch.tensor([0.229, 0.224, 0.225, 0.226]).view(4, 1, 1)

    def _load_samples(self):
        """
        扫描 images_4c_npy 文件夹，并匹配 masks_png 中的对应掩码。
        """
        samples = []
        
        # 根据你的描述修改路径
        image_dir = os.path.join(self.root, "images_4c_npy") 
        mask_dir = os.path.join(self.root, "masks") # 假设 Mask 在这里，如果是 masks_npy 请修改
        
        if not os.path.exists(image_dir):
             raise FileNotFoundError(f"Image directory not found: {image_dir}")
        if not os.path.exists(mask_dir):
             raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

        print(f"Scanning samples from {image_dir}...")

        # 遍历 .npy 文件
        files = os.listdir(image_dir)
        for name in files:
            if not name.endswith('.npy'):
                continue
            
            img_path = os.path.join(image_dir, name)
            
            # 假设 mask 文件名与 image 文件名一致，后缀为 .png
            # 例如: potsdam_2_10_0_0.npy -> potsdam_2_10_0_0.png
            mask_name = name.replace('.npy', '.png')
            mask_path = os.path.join(mask_dir, mask_name)
            
            if not os.path.exists(mask_path):
                # 尝试一下是不是也是 .npy 格式的 mask?
                mask_name_npy = name
                mask_path_npy = os.path.join(mask_dir, mask_name_npy)
                if os.path.exists(mask_path_npy):
                    mask_path = mask_path_npy
                else:
                    continue # 找不到对应的 mask，跳过

            # 预读取 Mask 以确定该图片包含哪些类别
            # 注意：如果 mask 也是 npy，这里需要改用 np.load
            if mask_path.endswith('.npy'):
                mask = np.load(mask_path)
            else:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if mask is None:
                continue

            unique_classes = np.unique(mask)
            
            # Potsdam 标签通常是 0-5。如果有 255 (ignore)，需要过滤掉
            valid_classes = [c for c in unique_classes if 0 <= c < len(self.classes)]
            
            for cls_idx in valid_classes:
                # 过滤掉 Clutter (idx=5) ? 取决于你的需求，通常可以保留
                if cls_idx == 5: continue 
                
                samples.append((img_path, mask_path, int(cls_idx)))
        
        print(f"Loaded {len(samples)} samples.")
        return samples

    def __len__(self):
        return len(self.samples)

    def preprocess_for_sam(self, img_tensor):
        return (img_tensor - self.sam_mean) / self.sam_std

    def preprocess_for_clip(self, img_tensor):
        img_rgb = img_tensor[self.rgb_indices, :, :]
        img_resized = F.interpolate(
            img_rgb.unsqueeze(0), 
            size=(self.clip_size, self.clip_size), 
            mode='bicubic', 
            align_corners=False
        ).squeeze(0)
        return (img_resized - self.clip_mean) / self.clip_std

    def __getitem__(self, idx):
        img_path, mask_path, cls_idx = self.samples[idx]

        # 1. Load Image (NPY)
        try:
            image_np = np.load(img_path) # [H, W, 4]
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return self.__getitem__(random.randint(0, len(self) - 1))

        # 2. Load Mask (PNG or NPY)
        if mask_path.endswith('.npy'):
            mask_np = np.load(mask_path)
        else:
            mask_np = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Ensure mask is int64
        mask_np = mask_np.astype(np.int64)

        # 3. Geometric Transform (Resize/Pad to 1024x1024)
        # 即使数据已经是 1024x1024 切片，为了代码健壮性（防止边缘切片尺寸不足），建议保留此步骤
        h, w = image_np.shape[:2]
        
        # 如果尺寸已经是 1024x1024 且不需要变换，可以直接跳过 resize
        if h != self.image_size or w != self.image_size:
            scale = self.image_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            
            image_np = cv2.resize(image_np, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            mask_np = cv2.resize(mask_np, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            
            pad_h = self.image_size - new_h
            pad_w = self.image_size - new_w
            if pad_h > 0 or pad_w > 0:
                image_np = np.pad(image_np, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
                mask_np = np.pad(mask_np, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0) # 0 is impervious surface? Check ignore index.
        
        # 4. To Tensor
        image_tensor = torch.from_numpy(image_np).float().permute(2, 0, 1) / 255.0 # [4, H, W]
        mask_tensor = torch.from_numpy(mask_np).long()

        # 5. Preprocess
        image_sam_tensor = self.preprocess_for_sam(image_tensor)
        image_clip_tensor = self.preprocess_for_clip(image_tensor)

        # 6. Prompt Construction
        cls_name = self.classes[cls_idx] # 直接使用 cls_idx 索引
        
        questions = []
        answers = []
        question_template = random.choice(self.short_question_list)
        questions.append(question_template.format(class_name=cls_name.lower()))
        answers.append(random.choice(self.answer_list))

        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], questions[0])
        conv.append_message(conv.roles[1], answers[0])
        conversations = [conv.get_prompt()]

        # 7. Binary Mask
        binary_mask = (mask_np == cls_idx).astype(np.float32)
        binary_mask_tensor = torch.from_numpy(binary_mask).unsqueeze(0)

        resize_info = (image_np.shape[0], image_np.shape[1]) # Actual size after resize/pad

        return (
            img_path,
            image_sam_tensor,
            image_clip_tensor,
            conversations,
            binary_mask_tensor,
            mask_tensor,
            resize_info,
            [cls_name],
            [cls_name],
            False
        )