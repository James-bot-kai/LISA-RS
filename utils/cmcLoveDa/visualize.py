import os
import random
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适合服务器
import matplotlib.pyplot as plt
import torch
from torchvision.transforms import ToPILImage
from torchvision import transforms
from transformers import AutoTokenizer, CLIPImageProcessor

from utils.cmcLoveDa.LoveDADatasetForTrain import LoveDADatasetForTrain

# -----------------------------
# 配置路径
# -----------------------------
MODEL_PATH = "/root/autodl-tmp/LISA/weight/LISA-7B-v1"
TOKENIZER_PATH = MODEL_PATH
LOCAL_CLIP_PATH = "/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336"
DATA_ROOT = "/root/autodl-tmp/data/LoveDA/Train"
OUTPUT_DIR = "./visualize_output"  # 保存可视化图片

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 初始化 tokenizer
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=False)
tokenizer.pad_token = tokenizer.unk_token
seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

# -----------------------------
# 初始化 transform
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
])

# -----------------------------
# 初始化 CLIP processor
# -----------------------------
if os.path.exists(os.path.join(LOCAL_CLIP_PATH, "preprocessor_config.json")):
    print(f"Loading local CLIP processor from {LOCAL_CLIP_PATH}")
    clip_processor = CLIPImageProcessor.from_pretrained(LOCAL_CLIP_PATH)
else:
    print("Local CLIP processor not found, fallback to official HuggingFace CLIP")
    clip_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

# -----------------------------
# 初始化 dataset
# -----------------------------
dataset = LoveDADatasetForTrain(
    root=DATA_ROOT,
    tokenizer=tokenizer,
    vision_tower=LOCAL_CLIP_PATH,
    transform=transform,
    image_size=512
)

to_pil = ToPILImage()

# -----------------------------
# 可视化函数（保存图片版本）
# -----------------------------
def visualize_sample_all_classes(dataset, image_idx=0, save_dir=OUTPUT_DIR):
    """
    可视化同一张图里所有类别的 mask
    :param dataset: LoveDADatasetForTrain (展开版本)
    :param image_idx: 选第几张图 (不是 sample_idx，而是 image 的顺序)
    """
    # 找到这张图的所有 sample
    image_path = None
    samples = []
    for idx, (entry, image_tensor, image_clip, prompt_text, mask_tensor,
              mask_squeezed, resize, cls_name_list, _) in enumerate(dataset):
        if image_path is None:
            image_path = entry["image_path"]
        if entry["image_path"] == image_path:
            samples.append((image_tensor, prompt_text, mask_tensor, cls_name_list))
        if len(samples) > 0 and entry["image_path"] != image_path:
            break  # 已经收集完一张图的所有类别，退出

    if not samples:
        print(f"Image idx {image_idx} not found in dataset")
        return

    # 原始图像（取第一个 sample）
    image_pil = to_pil(samples[0][0])

    # 绘制
    n_classes = len(samples)
    fig, axes = plt.subplots(1, n_classes+1, figsize=(5*(n_classes+1), 5))

    # 原图
    axes[0].imshow(image_pil)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # 每个类别
    for i, (image_tensor, prompt_text, mask_tensor, cls_name_list) in enumerate(samples, start=1):
        mask_np = mask_tensor.squeeze(0).numpy()
        axes[i].imshow(image_pil)
        axes[i].imshow(mask_np, cmap="jet", alpha=0.5)
        axes[i].set_title(f"{cls_name_list[0]}")
        axes[i].axis("off")

    plt.suptitle(f"All classes for {os.path.basename(image_path)}")

    # 保存
    save_path = os.path.join(save_dir, f"sample_all_classes_{image_idx}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved visualization to {save_path}")


# -----------------------------
# 可视化第一个样本
# -----------------------------
visualize_sample_all_classes(dataset, image_idx=3)
