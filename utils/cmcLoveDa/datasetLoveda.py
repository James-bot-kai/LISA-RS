import os
from PIL import Image
import torch
from torch.utils.data import Dataset

class LoveDADataset(Dataset):
    """
    LoveDA 遥感语义分割数据集
    数据结构一般是：
    LoveDA/
      ├── Train/
      │    ├── images_png/
      │    │      ├── xxx.png
      │    └── masks_png/
      │           ├── xxx.png
      ├── Val/
      │    ├── images_png/
      │    └── masks_png/
      └── Test/
           ├── images_png/
           └── masks_png/   (测试集可能没有标签)

    mask 标签是灰度图，每个像素表示类别 id
    """
    def __init__(self, root, transform=None):
        self.root = root
        self.image_dir = os.path.join(root, "images_png")
        self.mask_dir = os.path.join(root, "masks_png")
        self.transform = transform

        self.images = sorted(os.listdir(self.image_dir))
        self.masks = sorted(os.listdir(self.mask_dir)) if os.path.exists(self.mask_dir) else None

        assert self.masks is None or len(self.images) == len(self.masks), \
            "图像和标签数量不匹配"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 读取图像
        img_path = os.path.join(self.image_dir, self.images[idx])
        image = Image.open(img_path).convert("RGB")

        # 读取 mask
        if self.masks is not None:
            mask_path = os.path.join(self.mask_dir, self.masks[idx])
            mask = Image.open(mask_path).convert("L")  # 灰度图，类别 ID
        else:
            mask = None

        if self.transform is not None:
            image = self.transform(image)

        if mask is not None:
            mask = torch.as_tensor(torch.from_numpy(np.array(mask)), dtype=torch.long)
            return image, mask
        else:
            return image
