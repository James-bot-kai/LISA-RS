import argparse
import os
import shutil
import sys
import time
from functools import partial
import cv2
import numpy as np
import json

import deepspeed
import torch
import tqdm
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.tensorboard import SummaryWriter
import torch.utils.data
import torch.utils.data.distributed
from torchvision import transforms

# -----------------------------------------------------------------------
# [修改] 导入你刚写的 JsonPotsdamReasoningDataset
# 确保你的 JsonPotsdamReasoningDataset 代码在 utils/dataset_json.py 或对应文件中
try:
    from Npy4CJsonDataset import JsonPotsdamReasoningDataset
except ImportError:
    print("Error: Could not import JsonPotsdamReasoningDataset. 请检查导入路径。")
    exit()

from model.LISA_4C import LISAForCausalLM
from model.llava import conversation as conversation_lib
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN,
                         AverageMeter, ProgressMeter, Summary, dict_to_cuda)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200


def parse_args(args):
    parser = argparse.ArgumentParser(description="LISA_4C Model Training with JSON & Resume")
    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
    parser.add_argument("--version", default="/root/autodl-tmp/LISA/weight/LISA-7B-v1")
    parser.add_argument("--vis_save_path", default="/root/autodl-tmp/vis_outpu_spca", type=str)
    parser.add_argument(
        "--precision", default="bf16", type=str, choices=["fp32", "bf16", "fp16"],
    )
    parser.add_argument("--image_size", default=1024, type=int, help="image size for SAM")
    parser.add_argument("--clip_image_size", default=336, type=int, help="image size for CLIP")
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--vision-tower", default="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336",
                        type=str)

    # [新增] JSON 数据集路径
    parser.add_argument("--train_json",
                        default="/root/autodl-tmp/data/SegImage_Output_3/step2_dataset_qwen_single_turn.json", type=str,
                        help="训练集 JSON 路径")
    parser.add_argument("--val_json",
                        default="/root/autodl-tmp/data/SegImage_Output/step2_dataset_qwen_single_turn.json", type=str,
                        help="验证集 JSON 路径 (如没有可用 train 代替测跑)")

    # [修改] 分离训练集和验证集的图片根目录
    parser.add_argument("--dataset_base_dir", default="/root/autodl-tmp/data/SegImage_Output_3/", type=str,
                        help="训练集图片文件的根目录")
    parser.add_argument("--val_dataset_base_dir", default="/root/autodl-tmp/data/SegImage_Output/", type=str,
                        help="验证集图片文件的根目录")

    parser.add_argument("--sam_in_channels", default=4, type=int, help="Input channels for SAM (e.g. 4 for RGB+IR)")

    parser.add_argument("--log_base_dir", default="/root/autodl-tmp/runs", type=str)
    parser.add_argument("--exp_name", default="lisa-potsdam-spca", type=str)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--steps_per_epoch", default=100, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--grad_accumulation_steps", default=4, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--lr", default=0.00003, type=float)
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=1.0, type=float)
    parser.add_argument("--bce_loss_weight", default=0.5, type=float)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)
    parser.add_argument("--no_eval", action="store_true", default=False)
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument("--vision_pretrained", default="/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth", type=str)
    parser.add_argument("--out_dim", default=256, type=int)

    # [关键] Resume 参数
    parser.add_argument("--resume", default="", type=str,
                        help="如果你想强制指定某个上一次训练的 checkpoint 路径，填在这里")
    parser.add_argument("--auto_resume", action="store_true", default=True,
                        help="如果设为 True，它会自动去 log_dir 下找 ckpt 继续训练")

    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--conv_type", default="llava_v1", type=str)

    return parser.parse_args(args)


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split('<image>')]

    def insert_separator(X, sep):
        return [ele for sublist in zip(X, [sep] * len(X)) for ele in sublist][:-1]

    input_ids = []
    offset = 0
    if len(prompt_chunks) > 0 and len(prompt_chunks[0]) > 0 and prompt_chunks[0][0] == tokenizer.bos_token_id:
        offset = 1
        input_ids.append(prompt_chunks[0][0])
    for x in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
        input_ids.extend(x[offset:])
    if return_tensors is not None:
        if return_tensors == 'pt':
            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f'Unsupported tensor type: {return_tensors}')
    return input_ids


def custom_collate_fn(batch, tokenizer=None, conv_type="llava_v1", use_mm_start_end=True, local_rank=-1):
    image_path_list, images_list, images_clip_list = [], [], []
    conversation_list, masks_list, label_list = [], [], []
    resize_list, questions_list, sampled_classes_list = [], [], []
    offset_list = [0]
    cnt = 0
    inferences = []

    for item in batch:
        (image_path, images, images_clip, conversations, masks, label,
         resize, questions, sampled_classes, inference) = item
        image_path_list.append(image_path)
        images_list.append(images)
        images_clip_list.append(images_clip)
        conversation_list.extend(conversations)
        label_list.append(label)
        masks_list.append(masks.float())
        resize_list.append(resize)
        questions_list.append(questions)
        sampled_classes_list.append(sampled_classes)
        cnt += len(conversations)
        offset_list.append(cnt)
        inferences.append(inference)

    if use_mm_start_end:
        for i in range(len(conversation_list)):
            replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
            conversation_list[i] = conversation_list[i].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors="pt") for prompt in conversation_list]
    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    attention_masks = input_ids.ne(tokenizer.pad_token_id)

    conv = conversation_lib.default_conversation.copy()
    targets = input_ids.clone()
    sep = conv.sep + conv.roles[1] + ": " if conv_type == "llava_v1" else "[/INST] "

    for conversation, target in zip(conversation_list, targets):
        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX

        for i, rou in enumerate(rounds):
            if rou == "": break
            parts = rou.split(sep)
            if len(parts) != 2: break
            parts[0] += sep

            if DEFAULT_IMAGE_TOKEN in conversation:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len: cur_len + instruction_len] = IGNORE_INDEX
            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

    if inferences[0] == False:
        truncate_len = tokenizer.model_max_length - 255
        if input_ids.shape[1] > truncate_len:
            input_ids = input_ids[:, :truncate_len]
            targets = targets[:, :truncate_len]
            attention_masks = attention_masks[:, :truncate_len]

    return {
        "image_paths": image_path_list,
        "images": torch.stack(images_list, dim=0),
        "images_clip": torch.stack(images_clip_list, dim=0),
        "input_ids": input_ids,
        "labels": targets,
        "attention_masks": attention_masks,
        "masks_list": masks_list,
        "label_list": label_list,
        "resize_list": resize_list,
        "offset": torch.LongTensor(offset_list),
        "questions_list": questions_list,
        "sampled_classes_list": sampled_classes_list,
        "inference": inferences[0],
        "conversation_list": conversation_list,
    }


def main(args):
    args = parse_args(args)

    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    args.log_txt_path = os.path.join(args.log_dir, "training_log.txt")

    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(args.log_dir)
        with open(args.log_txt_path, "a") as f:
            f.write(f"\n========== Start/Resume Training: {args.exp_name} ==========\n")
    else:
        writer = None

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version, cache_dir=None, model_max_length=args.model_max_length,
        padding_side="right", use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[SEG]")
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    if args.use_mm_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)

    model_args = {
        "train_mask_decoder": args.train_mask_decoder,
        "out_dim": args.out_dim,
        "ce_loss_weight": args.ce_loss_weight,
        "dice_loss_weight": args.dice_loss_weight,
        "bce_loss_weight": args.bce_loss_weight,
        "seg_token_idx": args.seg_token_idx,
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "use_mm_start_end": args.use_mm_start_end,
        "sam_in_channels": args.sam_in_channels,
    }

    torch_dtype = torch.bfloat16 if args.precision == "bf16" else (
        torch.half if args.precision == "fp16" else torch.float32)

    model = LISAForCausalLM.from_pretrained(
        args.version, torch_dtype=torch_dtype, low_cpu_mem_usage=True, **model_args
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=args.local_rank)

    if not args.eval_only:
        model.get_model().initialize_lisa_modules(model.get_model().config)

    for p in vision_tower.parameters(): p.requires_grad = False
    for p in model.get_model().mm_projector.parameters(): p.requires_grad = False

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]
    model.resize_token_embeddings(len(tokenizer))

    if args.lora_r > 0:
        def find_linear_layers(model, lora_target_modules):
            cls = torch.nn.Linear
            lora_module_names = set()
            for name, module in model.named_modules():
                if isinstance(module, cls) and all([x not in name for x in
                                                    ["visual_model", "vision_tower", "mm_projector", "text_hidden_fcs",
                                                     "side_network", "fusion_modules"]]) and any(
                    [x in name for x in lora_target_modules]):
                    lora_module_names.add(name)
            return sorted(list(lora_module_names))

        lora_target_modules = find_linear_layers(model, args.lora_target_modules.split(","))
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, target_modules=lora_target_modules,
            lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    model.resize_token_embeddings(len(tokenizer))

    # 设置可训练参数：包含 Side Network 和 Fusion Modules
    for n, p in model.named_parameters():
        if any(x in n for x in
               ["lm_head", "embed_tokens", "mask_decoder", "text_hidden_fcs", "side_network", "fusion_modules",
                "spectral_attn"]):
            p.requires_grad = True

    world_size = torch.cuda.device_count()
    args.distributed = world_size > 1

    print(f"Initializing Train Dataset from JSON: {args.train_json}")
    train_dataset = JsonPotsdamReasoningDataset(
        json_path=args.train_json,
        base_dir=args.dataset_base_dir,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        image_size=args.image_size,
        clip_image_size=args.clip_image_size,
        rgb_indices=[0, 1, 2]  # 确保这与你的 NPY 通道顺序一致！
    )

    if not args.no_eval:
        print(f"Initializing Val Dataset from JSON: {args.val_json}")
        val_dataset = JsonPotsdamReasoningDataset(
            json_path=args.val_json,
            base_dir=args.val_dataset_base_dir,
            tokenizer=tokenizer,
            vision_tower=args.vision_tower,
            image_size=args.image_size,
            clip_image_size=args.clip_image_size,
            rgb_indices=[0, 1, 2]
        )
        print(f"Training with {len(train_dataset)} examples and validating with {len(val_dataset)} examples.")
    else:
        val_dataset = None

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {"type": "AdamW",
                      "params": {"lr": args.lr, "weight_decay": 0.0, "betas": (args.beta1, args.beta2)}},
        "scheduler": {"type": "WarmupDecayLR",
                      "params": {"total_num_steps": args.epochs * args.steps_per_epoch, "warmup_min_lr": 0,
                                 "warmup_max_lr": args.lr, "warmup_num_steps": 100, "warmup_type": "linear"}},
        "fp16": {"enabled": args.precision == "fp16"},
        "bf16": {"enabled": args.precision == "bf16"},
        "gradient_clipping": 1.0,
        "zero_optimization": {"stage": 2, "contiguous_gradients": True, "overlap_comm": True, "reduce_scatter": True,
                              "reduce_bucket_size": 5e8, "allgather_bucket_size": 5e8},
    }

    # 在训练开始前，打印可训练参数的统计信息
    if args.local_rank == 0:
        print("\n========== 可训练参数检查 ==========")
        trainable_params = []
        frozen_params = []
        for n, p in model.named_parameters():
            if p.requires_grad:
                trainable_params.append((n, p.numel()))
            else:
                frozen_params.append((n, p.numel()))

        total_trainable = sum(x[1] for x in trainable_params)
        total_frozen = sum(x[1] for x in frozen_params)

        print(f"可训练参数: {total_trainable / 1e6:.2f}M")
        print(f"冻结参数:   {total_frozen / 1e6:.2f}M")
        print(f"可训练比例: {100 * total_trainable / (total_trainable + total_frozen):.2f}%")
        print("\n可训练模块列表（前15个）:")
        for n, size in trainable_params[:15]:
            print(f"  {n}: {size:,}")

        print("\n👀 专属旁路模块训练状态巡查 (部分):")
        side_params = [x for x in trainable_params if
                       any(k in x[0] for k in ["side_network", "fusion_modules", "spectral_attn"])]
        for n, size in side_params[:10]:  # 打印前10个自定义模块
            print(f"  [已激活] {n}: {size:,}")
        print("=====================================\n")

    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), training_data=train_dataset,
        collate_fn=partial(custom_collate_fn, tokenizer=tokenizer, conv_type=args.conv_type,
                           use_mm_start_end=args.use_mm_start_end, local_rank=args.local_rank),
        config=ds_config,
    )

    # ==========================================================
    # [强化] 断点续训 (Resume Training) 逻辑
    # ==========================================================
    if args.auto_resume and len(args.resume) == 0:
        resume_dir = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume_dir):
            args.resume = resume_dir

    if args.resume:
        print(f"尝试从 {args.resume} 恢复训练权重和优化器状态...")
        try:
            load_path, client_state = model_engine.load_checkpoint(args.resume, load_module_strict=False)
            with open(os.path.join(args.resume, "latest"), "r") as f:
                ckpt_dir = f.readlines()[0].strip()
            args.start_epoch = (int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch)
            print(f"✅ 成功加载 Checkpoint！将从 Epoch {args.start_epoch} 继续训练。")
        except Exception as e:
            print(f"⚠️ 恢复训练失败 (可能是找不到 checkpoint 文件): {e}\n模型将从 Epoch 0 重新开始训练。")
            args.start_epoch = 0

    if val_dataset is not None:
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=False)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False,
                                                 num_workers=args.workers, sampler=val_sampler,
                                                 collate_fn=partial(custom_collate_fn, tokenizer=tokenizer,
                                                                    conv_type=args.conv_type,
                                                                    use_mm_start_end=args.use_mm_start_end,
                                                                    local_rank=args.local_rank))

    train_iter = iter(train_loader)
    best_score, cur_ciou = 0.0, 0.0

    if args.eval_only:
        giou, ciou = validate(val_loader, model_engine, args.start_epoch, writer, args)
        exit()

    for epoch in range(args.start_epoch, args.epochs):
        # ======================================================
        # 🛠️ 修改 1：兼容 DeepSpeed 套娃，正确获取 sampler 并 set_epoch
        # ======================================================
        if hasattr(model_engine, 'training_dataloader') and hasattr(model_engine.training_dataloader, 'sampler'):
            model_engine.training_dataloader.sampler.set_epoch(epoch)
        elif hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        train_iter = train(train_loader, model_engine, epoch, scheduler, writer, train_iter, args)

        if not args.no_eval:
            giou, ciou = validate(val_loader, model_engine, epoch, writer, args)
            is_best = giou > best_score
            best_score = max(giou, best_score)
            cur_ciou = ciou if is_best else cur_ciou

            if args.local_rank == 0:
                if writer is not None:
                    writer.add_scalar("val/gIoU", giou, epoch)
                    writer.add_scalar("val/cIoU", ciou, epoch)
                val_log_msg = f"\n*** Epoch {epoch} Validation ***\n" f"Current gIoU: {giou:.4f} | Current cIoU: {ciou:.4f}\n" f"Best gIoU so far: {best_score:.4f} | Best cIoU so far: {cur_ciou:.4f}\n" f"********************************\n\n"
                with open(args.log_txt_path, "a") as f:
                    f.write(val_log_msg)

                save_dir = os.path.join(args.log_dir, "ckpt_model")
                if args.local_rank == 0:
                    if is_best:
                        torch.save({"epoch": epoch},
                                   os.path.join(args.log_dir, f"meta_log_giou{best_score:.3f}_ciou{cur_ciou:.3f}.pth"))
                    if os.path.exists(save_dir): shutil.rmtree(save_dir)

                torch.distributed.barrier()
                model_engine.save_checkpoint(save_dir)


def train(train_loader, model, epoch, scheduler, writer, train_iter, args):
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4f")
    ce_losses = AverageMeter("CeLoss", ":.4f")
    mask_bce_losses = AverageMeter("MaskBCELoss", ":.4f")
    mask_dice_losses = AverageMeter("MaskDICELoss", ":.4f")
    mask_losses = AverageMeter("MaskLoss", ":.4f")

    # ==============================================================
    # 🚀 [新增] 反向传播钩子：绕过 DeepSpeed 的梯度截断，捕获真实梯度
    # ==============================================================
    side_grad_norm = [0.0]

    def backward_hook(module, grad_input, grad_output):
        if grad_output[0] is not None:
            side_grad_norm[0] = grad_output[0].data.norm(2).item()

    if args.local_rank == 0:
        try:
            img_encoder = None
            for name, module in model.named_modules():
                if name.endswith('visual_model.image_encoder'):
                    img_encoder = module
                    break
            if img_encoder is not None:
                if not hasattr(img_encoder.side_network.final_proj, 'hook_is_registered'):
                    img_encoder.side_network.final_proj.register_full_backward_hook(backward_hook)
                    img_encoder.side_network.final_proj.hook_is_registered = True
        except Exception as e:
            print(f"⚠️ 挂载梯度探针失败: {e}")
    # ==============================================================

    progress = ProgressMeter(args.steps_per_epoch,
                             [batch_time, losses, ce_losses, mask_losses, mask_bce_losses, mask_dice_losses],
                             prefix=f"Epoch: [{epoch}]")
    model.train()
    end = time.time()

    for global_step in range(args.steps_per_epoch):
        for i in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except StopIteration:
                # ======================================================
                # 🛠️ 修改 2：兼容 DeepSpeed 套娃获取 sampler
                # ======================================================
                if hasattr(model, 'training_dataloader') and hasattr(model.training_dataloader, 'sampler'):
                    model.training_dataloader.sampler.set_epoch(epoch)
                elif hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
                    train_loader.sampler.set_epoch(epoch)

                train_iter = iter(train_loader)
                input_dict = next(train_iter)

            data_time.update(time.time() - end)
            input_dict = dict_to_cuda(input_dict)

            if args.precision == "fp16":
                input_dict["images"], input_dict["images_clip"] = input_dict["images"].half(), input_dict[
                    "images_clip"].half()
            elif args.precision == "bf16":
                input_dict["images"], input_dict["images_clip"] = input_dict["images"].bfloat16(), input_dict[
                    "images_clip"].bfloat16()
            else:
                input_dict["images"], input_dict["images_clip"] = input_dict["images"].float(), input_dict[
                    "images_clip"].float()

            if args.local_rank == 0 and global_step == 0 and i == 0:
                try:
                    sample_img = input_dict["images"][0].float()
                    ch_means = sample_img.mean(dim=(1, 2)).detach().cpu().numpy()
                    ch_stds = sample_img.std(dim=(1, 2)).detach().cpu().numpy()

                    print(f"\n=============================================")
                    print(f"🔍 [数据体检] 输入模型的 4 个波段数值状态：")
                    for c in range(len(ch_means)):
                        print(f"   Band_{c}: Mean = {ch_means[c]:.4f}, Std = {ch_stds[c]:.4f}")
                    print(f"=============================================\n")
                except Exception as e:
                    print(f"⚠️ 数据体检失败: {e}")

            output_dict = model(**input_dict)
            loss, ce_loss = output_dict["loss"], output_dict["ce_loss"]
            mask_bce_loss, mask_dice_loss, mask_loss = output_dict["mask_bce_loss"], output_dict["mask_dice_loss"], \
                output_dict["mask_loss"]

            losses.update(loss.item(), input_dict["images"].size(0))
            ce_losses.update(ce_loss.item(), input_dict["images"].size(0))
            mask_bce_losses.update(mask_bce_loss.item(), input_dict["images"].size(0))
            mask_dice_losses.update(mask_dice_loss.item(), input_dict["images"].size(0))
            mask_losses.update(mask_loss.item(), input_dict["images"].size(0))

            model.backward(loss)
            model.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if global_step % args.print_freq == 0:
            if args.distributed:
                batch_time.all_reduce()
                data_time.all_reduce()
                losses.all_reduce()
                ce_losses.all_reduce()
                mask_bce_losses.all_reduce()
                mask_dice_losses.all_reduce()
                mask_losses.all_reduce()

            if args.local_rank == 0:
                avg_mag = 0.0
                try:
                    img_encoder = None
                    for name, module in model.named_modules():
                        if name.endswith('visual_model.image_encoder'):
                            img_encoder = module
                            break

                    if img_encoder is not None:
                        step_idx = global_step + epoch * args.steps_per_epoch

                        if writer is not None:
                            if hasattr(img_encoder.side_network, 'spectral_attn') and hasattr(
                                    img_encoder.side_network.spectral_attn, 'current_attn'):
                                attn_vals = img_encoder.side_network.spectral_attn.current_attn
                                for b_idx in range(len(attn_vals)):
                                    writer.add_scalar(f"SPCA_Weights/Band_{b_idx}", attn_vals[b_idx].item(), step_idx)

                            gate_vals = []
                            for layer_idx, fusion_mod in enumerate(img_encoder.fusion_modules):
                                if hasattr(fusion_mod, 'current_gate'):
                                    g_val = fusion_mod.current_gate.item()
                                    writer.add_scalar(f"Fusion_Gates/Layer_{layer_idx}", g_val, step_idx)
                                    gate_vals.append(g_val)

                            if gate_vals:
                                avg_gate = sum(gate_vals) / len(gate_vals)
                                writer.add_scalar("Fusion_Gates/Average", avg_gate, step_idx)
                                avg_mag = avg_gate

                            writer.add_scalar("Gradients/SideNetwork_Flow", side_grad_norm[0], step_idx)
                    else:
                        print("⚠️ 警告: 在模型结构中没有搜到 image_encoder！")

                except Exception as e:
                    print(f"⚠️ 监控探头采集报错: {e}")

                progress.display(global_step + 1)
                log_msg = f"Epoch: [{epoch}][{global_step + 1}/{args.steps_per_epoch}] " \
                          f"Loss: {losses.avg:.4f}, CE: {ce_losses.avg:.4f}, " \
                          f"Mask DICE: {mask_dice_losses.avg:.4f} | Avg_Gate_Open: {avg_mag:.6f}\n"
                with open(args.log_txt_path, "a") as f:
                    f.write(log_msg)

                print(f"   🚀 [实时监控] 平均融合门开启度: {avg_mag:.6f}")

                if writer is not None:
                    step_idx = global_step + epoch * args.steps_per_epoch
                    writer.add_scalar("train/loss", losses.avg, step_idx)
                    writer.add_scalar("train/ce_loss", ce_losses.avg, step_idx)
                    writer.add_scalar("train/mask_bce_loss", mask_bce_losses.avg, step_idx)
                    writer.add_scalar("train/mask_dice_loss", mask_dice_losses.avg, step_idx)
                    writer.add_scalar("train/mask_loss", mask_losses.avg, step_idx)

            batch_time.reset()
            data_time.reset()
            losses.reset()
            ce_losses.reset()
            mask_bce_losses.reset()
            mask_dice_losses.reset()
            mask_losses.reset()

    return train_iter


def validate(val_loader, model_engine, epoch, writer, args):
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    class_inter_dict = {}
    class_union_dict = {}

    vis_dir = os.path.join(args.vis_save_path, f"epoch_{epoch}")
    heatmap_base_dir = "/root/autodl-tmp/vis_heatmaps"
    if args.local_rank == 0:
        os.makedirs(vis_dir, exist_ok=True)
        os.makedirs(heatmap_base_dir, exist_ok=True)

    model_engine.eval()

    for batch_idx, input_dict in enumerate(tqdm.tqdm(val_loader)):
        image_paths = input_dict.get("image_paths", [])
        batch_classes = input_dict.get("sampled_classes_list", [])

        torch.cuda.empty_cache()
        input_dict = dict_to_cuda(input_dict)

        if args.precision == "fp16":
            input_dict["images"], input_dict["images_clip"] = input_dict["images"].half(), input_dict[
                "images_clip"].half()
        elif args.precision == "bf16":
            input_dict["images"], input_dict["images_clip"] = input_dict["images"].bfloat16(), input_dict[
                "images_clip"].bfloat16()
        else:
            input_dict["images"], input_dict["images_clip"] = input_dict["images"].float(), input_dict[
                "images_clip"].float()

        input_dict["inference"] = True
        input_dict["vis_save_path"] = os.path.join(heatmap_base_dir,
                                                   f"epoch_{epoch}_batch_{batch_idx}") if batch_idx < 5 else None

        with torch.no_grad():
            output_dict = model_engine(**input_dict)

        pred_masks, gt_masks = output_dict["pred_masks"], output_dict["gt_masks"]

        for i, (pred_mask, gt_mask) in enumerate(zip(pred_masks, gt_masks)):
            if args.local_rank == 0:
                try:
                    if i >= len(image_paths): continue
                    img_path = image_paths[i]
                    cls_name = batch_classes[i][0] if i < len(batch_classes) and isinstance(batch_classes[i],
                                                                                            list) else (
                        str(batch_classes[i]) if i < len(batch_classes) else "Unknown")

                    ori_image = None
                    if img_path.endswith('.npy'):
                        try:
                            ori_image = np.load(img_path)
                            if ori_image.shape[0] in [3, 4]: ori_image = ori_image.transpose(1, 2, 0)
                            ori_image = cv2.cvtColor(ori_image[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
                        except:
                            continue
                    else:
                        ori_image = cv2.imread(img_path)

                    if ori_image is None: continue
                    w, h = ori_image.shape[1], ori_image.shape[0]

                    pred_mask_vis = (pred_mask > 0).float().cpu().numpy().squeeze()
                    gt_mask_vis = (gt_mask > 0.5).float().cpu().numpy().squeeze()

                    pred_mask_vis = cv2.resize((pred_mask_vis * 255).astype(np.uint8), (w, h),
                                               interpolation=cv2.INTER_NEAREST)
                    gt_mask_vis = cv2.resize((gt_mask_vis * 255).astype(np.uint8), (w, h),
                                             interpolation=cv2.INTER_NEAREST)

                    inter = np.logical_and(pred_mask_vis > 0, gt_mask_vis > 0).sum()
                    union = np.logical_or(pred_mask_vis > 0, gt_mask_vis > 0).sum()
                    this_iou = inter / (union + 1e-6)

                    intersection_meter.update(inter)
                    union_meter.update(union)
                    acc_iou_meter.update(this_iou, n=1)

                    if cls_name not in class_inter_dict: class_inter_dict[cls_name], class_union_dict[cls_name] = 0, 0
                    class_inter_dict[cls_name] += inter
                    class_union_dict[cls_name] += union

                    print(
                        f"   -> [Val] Class: {cls_name:<10} | IoU: {this_iou:.4f} | Img: {os.path.basename(img_path)}")

                    vis_img = ori_image.copy()
                    color_mask = np.zeros_like(vis_img)
                    color_mask[pred_mask_vis > 0] = [0, 255, 0]
                    mask_indices = pred_mask_vis > 0
                    if mask_indices.any():
                        vis_img[mask_indices] = cv2.addWeighted(vis_img[mask_indices], 0.5, color_mask[mask_indices],
                                                                0.5, 0)

                    cv2.rectangle(vis_img, (5, 5), (400, 45), (0, 0, 0), -1)
                    cv2.putText(vis_img, f"{cls_name} | IoU: {this_iou:.2f}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (255, 255, 255), 2)
                    save_name = os.path.basename(img_path).replace('.npy', f'_{cls_name}.jpg') if img_path.endswith(
                        '.npy') else os.path.splitext(os.path.basename(img_path))[0] + f"_{cls_name}.jpg"
                    cv2.imwrite(os.path.join(vis_dir, save_name), vis_img)

                except Exception as e:
                    print(f"Visualization Error: {e}")
                    continue

    if args.local_rank == 0:
        print(f"\n=============================================")
        print(f"Validation Done. Images saved to: {vis_dir}")
        print(f"Overall Average gIoU: {acc_iou_meter.avg:.4f}")
        print(f"Overall Average cIoU: {intersection_meter.sum / (union_meter.sum + 1e-6):.4f}")
        print(f"\n---------- Class-wise cIoU ----------")
        for c_name in sorted(class_inter_dict.keys()):
            c_ciou = class_inter_dict[c_name] / (class_union_dict[c_name] + 1e-6)
            print(f"Category: {c_name:<15} | cIoU: {c_ciou:.4f}")
        print(f"=============================================\n")

    return acc_iou_meter.avg, intersection_meter.sum / (union_meter.sum + 1e-6)


if __name__ == "__main__":
    main(sys.argv[1:])