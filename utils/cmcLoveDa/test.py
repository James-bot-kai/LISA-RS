import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# 配置你的路径
# --------------------------
image_path = "/root/autodl-tmp/data/LoveDA/Train/Urban/images_png/1366.png"
mask_path  = "/root/autodl-tmp/data/LoveDA/Train/Urban/masks_png/1366.png"

save_path = "viz_output.png"


# --------------------------
# 读取图像
# --------------------------
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# --------------------------
# 读取 mask
# --------------------------
mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

# 如果 mask 是三通道，转灰度
if len(mask.shape) == 3:
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

# --------------------------
# 提取 building 类别 (=2)
# --------------------------
building_mask = (mask == 2).astype(np.uint8)

# resize 保证一致
if building_mask.shape[:2] != image.shape[:2]:
    building_mask = cv2.resize(building_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

# --------------------------
# 可视化（红色叠加 building）
# --------------------------
plt.figure(figsize=(10, 10))
plt.imshow(image)
plt.imshow(building_mask, cmap="Reds", alpha=0.5)
plt.axis("off")
plt.title("Building Mask Overlay (=2)")
plt.savefig(save_path, bbox_inches="tight")
plt.close()

print(f"Saved to {save_path}")