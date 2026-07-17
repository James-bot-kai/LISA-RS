import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

from utils.cmcLoveDa.LoveDADatasetForTrain import LoveDADatasetForTrain
from model.LISA import LISAForCausalLM
from utils.cmcLoveDa.diceLoss import dice_loss
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX)
from torch.utils.data.dataloader import default_collate

# ======================
# 配置
# ======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
ACCUM_STEPS = 2
LR = 1e-4
EPOCHS = 50
NUM_CLASSES = 7
MODEL_PATH = "/root/autodl-tmp/LISA/weight/LISA-7B-v1"
IMAGE_SIZE = 1024
vision_tower_path = "/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336"

# ======================
# Tokenizer & seg token
# ======================
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
tokenizer.pad_token = tokenizer.unk_token
seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

# ======================
# 数据集
# ======================
transform = transforms.Compose([transforms.ToTensor()])

def custom_collate_fn(batch):
    elem = batch[0]
    if isinstance(elem, tuple):
        return tuple(custom_collate_fn([b[i] for b in batch]) for i in range(len(elem)))
    elif isinstance(elem, torch.Tensor):
        return torch.stack(batch, dim=0)
    elif isinstance(elem, (str, int, float)) or (isinstance(elem, list) and not isinstance(elem[0], torch.Tensor)):
        return batch
    elif isinstance(elem, dict):
        return [b for b in batch]
    else:
        from torch.utils.data.dataloader import default_collate
        return default_collate(batch)

train_dataset = LoveDADatasetForTrain(
    root="/root/autodl-tmp/data/LoveDA/Train",
    tokenizer=tokenizer,
    vision_tower="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336",
    transform=transform,
    image_size=IMAGE_SIZE
)
val_dataset = LoveDADatasetForTrain(
    root="/root/autodl-tmp/data/LoveDA/Val",
    tokenizer=tokenizer,
    vision_tower="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336",
    transform=transform,
    image_size=IMAGE_SIZE
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=custom_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=custom_collate_fn)

# ======================
# 模型
# ======================


model = LISAForCausalLM.from_pretrained(
    MODEL_PATH,
    seg_token_idx=seg_token_idx,
    num_classes=NUM_CLASSES,
    vision_tower=vision_tower_path,
    low_cpu_mem_usage=True
).to(DEVICE)

# 初始化 vision_tower（新版接口）
model.get_model().initialize_vision_modules(model.get_model().config)
vision_tower = model.get_model().get_vision_tower()
vision_tower.to(DEVICE)

# 冻结 image encoder，只训练 mask decoder + text_hidden_fcs
for param in model.model.visual_model.image_encoder.parameters():
    param.requires_grad = False
for param in model.model.visual_model.mask_decoder.parameters():
    param.requires_grad = True
for param in model.model.text_hidden_fcs.parameters():
    param.requires_grad = True

# ======================
# 损失 & 优化器 & AMP
# ======================
criterion_bce = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
scaler = torch.cuda.amp.GradScaler()

# ======================
# 训练循环
# ======================
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(train_loader):
        entry, images, images_clip, conversations, masks, masks_squeezed, resize, classes, flag = batch

        images = images.to(DEVICE)
        images_clip = images_clip.to(DEVICE)
        masks = masks.to(DEVICE)

        # 构造 prompt
        input_texts = [
            f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN} segment the {cls_list[0]}."
            for cls_list in classes
        ]
        input_ids = tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True).input_ids.to(DEVICE)


        # def resize_pos_embed(self, new_img_size: int):
        #     if self.pos_embed is None:
        #         return
        #     patch_size = self.patch_embed.proj.kernel_size[0]  # 16
        #     old_grid_size = self.pos_embed.shape[1]
        #     new_grid_size = new_img_size // patch_size
        #
        #     pos_embed = self.pos_embed.permute(0, 3, 1, 2)  # [1, C, H, W]
        #     pos_embed = F.interpolate(
        #         pos_embed, size=(new_grid_size, new_grid_size), mode="bilinear", align_corners=False
        #     )
        #     self.pos_embed = pos_embed.permute(0, 2, 3, 1)
        #
        #
        # visual_encoder = model.get_model().visual_model
        # visual_encoder.resize_pos_embed(new_img_size=512)

        with torch.cuda.amp.autocast():
            outputs = model.model_forward(
                images=images,
                images_clip=images_clip,
                input_ids=input_ids,
                labels=None,
                attention_masks=None,
                offset=torch.arange(len(images)+1).to(DEVICE),
                masks_list=[m for m in masks],
                label_list=[m for m in masks],
                resize_list=[(m.shape[-2], m.shape[-1]) for m in masks],
            )
            pred_masks = outputs["pred_masks"]

            mask_loss = sum(criterion_bce(p, g) + dice_loss(p, g, num_masks=1) for p, g in zip(pred_masks, masks))
            mask_loss = mask_loss / len(pred_masks)

            loss = mask_loss / ACCUM_STEPS

        scaler.scale(loss).backward()

        if (step + 1) % ACCUM_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        train_loss += mask_loss.item()

    print(f"Epoch {epoch+1}, Train Loss: {train_loss/len(train_loader):.4f}")

    # ======================
    # 验证
    # ======================
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            entry, images, images_clip, conversations, masks, masks_squeezed, resize, questions, classes = batch
            images = images.to(DEVICE)
            images_clip = images_clip.to(DEVICE)
            masks = masks.to(DEVICE)

            input_texts = [
                f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN} segment the {cls_list[0]}."
                for cls_list in classes
            ]
            input_ids = tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True).input_ids.to(DEVICE)

            with torch.cuda.amp.autocast():
                outputs = model.model_forward(
                    images=images,
                    images_clip=images_clip,
                    input_ids=input_ids,
                    labels=None,
                    attention_masks=None,
                    offset=torch.arange(len(images)+1).to(DEVICE),
                    masks_list=[m for m in masks],
                    label_list=[m for m in masks],
                    resize_list=[(m.shape[-2], m.shape[-1]) for m in masks],
                )
                pred_masks = outputs["pred_masks"]

                mask_loss = sum(criterion_bce(p, g) + dice_loss(p, g, num_masks=1) for p, g in zip(pred_masks, masks))
                val_loss += mask_loss.item() / len(pred_masks)

    print(f"Epoch {epoch+1}, Val Loss: {val_loss/len(val_loader):.4f}")

    # ======================
    # 保存模型
    # ======================
    ckpt_path = f"lisa_loveda_epoch{epoch+1}.pth"
    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, ckpt_path)
    print(f"✅ Saved checkpoint: {ckpt_path}")
