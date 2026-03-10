import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader

# 引入你定义的 Dataset 类
# 假设你的 dataset 代码保存在 dataset.py 中，如果不是，请直接把 Dataset 类代码贴在上面
from utils.LISA_4C.Npy4ChannelDataset import NpyPotsdamDataset 

# --- 配置路径 ---
# 请修改为你实际的数据路径 autodl-tmp/data/SegImage_Output/images_4c_npy
DATA_ROOT = "/root/autodl-tmp/data/SegImage_Output" 

# --- 反归一化工具函数 ---
def denormalize_clip(img_tensor):
    """
    将 CLIP 归一化后的 Tensor [3, H, W] 还原回 [H, W, 3] 的 numpy 图像用于显示
    """
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    
    img = img_tensor * std + mean
    img = img.permute(1, 2, 0).numpy()
    img = np.clip(img, 0, 1)
    return img

def denormalize_sam(img_tensor, rgb_indices=[0, 1, 2]):
    """
    将 SAM 归一化后的 4通道 Tensor [4, H, W] 提取 RGB 并还原用于显示
    """
    # 这里使用的是 Dataset 里定义的 sam_mean/std
    mean = torch.tensor([0.485, 0.456, 0.406, 0.449]).view(4, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225, 0.226]).view(4, 1, 1)
    
    img = img_tensor * std + mean
    
    # 只取 RGB 通道进行显示
    img_rgb = img[rgb_indices, :, :]
    img_rgb = img_rgb.permute(1, 2, 0).numpy()
    img_rgb = np.clip(img_rgb, 0, 1)
    return img_rgb

def verify():
    print(f"Loading dataset from {DATA_ROOT}...")
    
    # 1. 实例化 Dataset
    # 注意：检查你的数据通道顺序。如果 Potsdam 是 IR-R-G-B，这里 rgb_indices 应该是 [1, 2, 3]
    # 如果是 R-G-B-IR，则是 [0, 1, 2]
    dataset = NpyPotsdamDataset(
        root=DATA_ROOT,
        tokenizer=None,       # 验证时不需要真实的 tokenizer
        vision_tower="dummy", # 验证时不需要真实的 vision tower
        image_size=1024,
        clip_image_size=336,
        rgb_indices=[0, 1, 2] # <--- 根据你的 NPY 实际情况修改这里！
    )

    print(f"Dataset length: {len(dataset)}")
    if len(dataset) == 0:
        print("Error: No samples found. Check your paths.")
        return

    # 2. 获取一个样本
    # 随机取样或者取第0个
    idx = 1
    sample = dataset[idx]
    
    (img_path, image_sam, image_clip, conversations, binary_mask, gt_mask, resize, questions, classes, inference) = sample

    print("\n--- Sample Info ---")
    print(f"Image Path: {img_path}")
    print(f"Prompt (Class): {classes}")
    print(f"Conversation: {conversations}")
    
    print("\n--- Tensor Shapes ---")
    print(f"SAM Input (4ch): {image_sam.shape} (Expected: [4, 1024, 1024])")
    print(f"CLIP Input (RGB): {image_clip.shape} (Expected: [3, 336, 336])")
    print(f"Binary Mask:     {binary_mask.shape} (Expected: [1, 1024, 1024])")
    print(f"GT Mask (Label): {gt_mask.shape}    (Expected: [1024, 1024])")

    # 3. 可视化检查
    plt.figure(figsize=(15, 5))

    # --- 显示 CLIP 输入 (LLaVA 看到的图) ---
    plt.subplot(1, 3, 1)
    vis_clip = denormalize_clip(image_clip)
    plt.imshow(vis_clip)
    plt.title(f"CLIP Input (336x336)\nCheck Color Correctness!")
    plt.axis('off')

    # --- 显示 SAM 输入 (SAM 看到的图) ---
    plt.subplot(1, 3, 2)
    # 传入 dataset.rgb_indices 以确保我们显示正确的通道
    vis_sam = denormalize_sam(image_sam, rgb_indices=dataset.rgb_indices) 
    plt.imshow(vis_sam)
    plt.title(f"SAM Input (1024x1024)\nRGB Channels extracted")
    plt.axis('off')

    # --- 显示 Mask ---
    plt.subplot(1, 3, 3)
    plt.imshow(binary_mask[0].numpy(), cmap='gray')
    plt.title(f"Target Mask: {classes[0]}")
    plt.axis('off')

    plt.tight_layout()
    output_file = "verify_result.png"
    plt.savefig(output_file)
    print(f"\nVisualization saved to {output_file}. Please open it to check.")
    # plt.show() # 如果你在本地运行可以直接 show，如果在服务器请看保存的图片

if __name__ == "__main__":
    verify()