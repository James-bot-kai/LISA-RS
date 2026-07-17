"""Experimental LISA-RS fine-tuning recipe.

This entry point extends ``train_spca.py`` with separate SPCA learning rates,
EMA validation weights, label smoothing, and synchronized flips.  It uses
DeepSpeed's linear warmup/decay scheduler.  The paper's canonical recipe is
``train_spca.py``; use this script only when reproducing the optimization
experiment.

Use ``python scripts/train.py --variant optimized --help`` for arguments.
"""

import argparse
import os
import sys
import time
from copy import deepcopy
from functools import partial

import deepspeed
import numpy as np
import torch
import torch.nn as nn
import tqdm
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.tensorboard import SummaryWriter
import torch.utils.data
import torch.utils.data.distributed

from model.LISA_4C import LISAForCausalLM
from model.llava import conversation as conversation_lib
from utils.utils import (
    DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN,
    AverageMeter, ProgressMeter, Summary, dict_to_cuda,
)
from utils.LISA_4C.distributed import DistributedEvalSampler
from utils.LISA_4C.checkpointing import (
    is_primary,
    latest_model_state_path,
    save_deepspeed_checkpoint,
)
from utils.LISA_4C.Npy4CJsonDataset import JsonPotsdamReasoningDataset
from utils.LISA_4C.reproducibility import save_run_config, seed_everything
from utils.LISA_4C.defaults import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RUN_DIR,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_VISION_TOWER,
    add_bool_argument,
    parse_rgb_indices,
)

from utils.LISA_4C._spca_eval import enhanced_validate as _enhanced_validate

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200


# ====================================================================
# 数据增强（遥感专用）
# ====================================================================

def apply_augmentation(images_sam, images_clip, masks_list, resize_list):
    """
    对 batch 数据做随机翻转增强。
    - 水平翻转 50%
    - 垂直翻转 30%

    对所有输入（SAM图、CLIP图、Mask）同步应用相同的翻转。
    """
    batch_size = images_sam.shape[0]
    for i in range(batch_size):
        valid_height, valid_width = resize_list[i]
        sam_content = images_sam[i, :, :valid_height, :valid_width]

        # 水平翻转
        if torch.rand(1).item() < 0.5:
            # Flip only the unpadded SAM content so padding stays bottom/right,
            # matching the resize metadata used by SAM postprocessing.
            images_sam[i, :, :valid_height, :valid_width] = torch.flip(
                sam_content, dims=[2]
            )
            sam_content = images_sam[i, :, :valid_height, :valid_width]
            images_clip[i] = torch.flip(images_clip[i], dims=[2])  # width
            if isinstance(masks_list[i], torch.Tensor):
                masks_list[i] = torch.flip(masks_list[i], dims=[2])

        # 垂直翻转
        if torch.rand(1).item() < 0.3:
            images_sam[i, :, :valid_height, :valid_width] = torch.flip(
                sam_content, dims=[1]
            )
            images_clip[i] = torch.flip(images_clip[i], dims=[1])  # height
            if isinstance(masks_list[i], torch.Tensor):
                masks_list[i] = torch.flip(masks_list[i], dims=[1])

    return images_sam, images_clip, masks_list


# ====================================================================
# EMA (Exponential Moving Average)
# ====================================================================

class ModelEMA:
    """
    指数滑动平均模型权重。

    在训练过程中维护一份参数的 EMA 副本，
    验证时切换到 EMA 权重，通常能稳定提升 0.5~2% mIoU。
    """

    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._register()

    def _register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    def update(self):
        """每个 step 后调用，更新 EMA shadow"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
                self.shadow[name] = new_average.clone().detach()

    def apply_shadow(self):
        """把 EMA shadow 权重应用到模型上（验证前调用）"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].clone()

    def restore(self):
        """恢复原始权重（验证后调用）"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name].clone()
        self.backup = {}


# ====================================================================
# 参数解析
# ====================================================================

def parse_args(args):
    parser = argparse.ArgumentParser(description="LISA_4C Optimized Fine-tuning")
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--version", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--vis_save_path", default=os.path.join(DEFAULT_OUTPUT_DIR, "optimized"), type=str)
    parser.add_argument("--precision", default="bf16", type=str, choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--clip_image_size", default=336, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--vision-tower", default=DEFAULT_VISION_TOWER, type=str)
    parser.add_argument("--rgb_indices", default=(0, 1, 2), type=parse_rgb_indices,
                        help="source NPY channels used as RGB")

    # ── 数据集 ──
    parser.add_argument("--train_json", required=True, help="训练集 JSON 路径")
    parser.add_argument("--val_json", required=True, help="验证集 JSON 路径")
    parser.add_argument("--dataset_base_dir", required=True, help="训练集图片根目录")
    parser.add_argument("--val_dataset_base_dir", required=True, help="验证集图片根目录")
    parser.add_argument("--sam_in_channels", default=4, type=int)

    # ── 训练配置 ──
    parser.add_argument("--log_base_dir", default=DEFAULT_RUN_DIR, type=str)
    parser.add_argument("--exp_name", default="lisa-optimized", type=str)
    parser.add_argument("--epochs", default=80, type=int, help="续训的总 epoch 数")
    parser.add_argument("--steps_per_epoch", default=100, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--grad_accumulation_steps", default=4, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)

    # ── 优化器 ──
    parser.add_argument("--lr", default=1e-5, type=float,
                        help="基础学习率（续训建议 1e-5，比从头训练 3e-5 低）")
    parser.add_argument("--spca_lr_mul", default=10.0, type=float,
                        help="SPCA 学习率倍率（10.0 表示 10× base LR）")
    parser.add_argument("--warmup_epochs", default=5, type=int,
                        help="linear warmup epoch 数")
    parser.add_argument("--weight_decay", default=0.01, type=float,
                        help="AdamW weight decay（仅对非 SPCA 参数）")
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.999, type=float)

    # ── 损失权重 ──
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=1.0, type=float)
    parser.add_argument("--bce_loss_weight", default=0.5, type=float)
    parser.add_argument("--label_smoothing", default=0.05, type=float,
                        help="BCE label smoothing (0.0 = 不启用, 建议 0.05)")

    # ── LoRA ──
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)

    # ── Checkpoint ──
    parser.add_argument("--vision_pretrained", default=DEFAULT_SAM_CHECKPOINT, type=str)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--resume", default="", type=str, help="续训起点 checkpoint 目录")
    add_bool_argument(parser, "auto_resume", default=True,
                      help="automatically resume from log_dir/exp_name/ckpt_model")
    parser.add_argument("--reinit_spca", action="store_true", default=False,
                        help="加载 ckpt 后重置 SPCA 为 xavier 初始化")

    # ── EMA ──
    add_bool_argument(parser, "use_ema", default=True, help="use EMA weights for validation")
    parser.add_argument("--ema_decay", default=0.999, type=float,
                        help="EMA decay rate")

    # ── 验证 & 保存 ──
    parser.add_argument("--val_every", default=1, type=int,
                        help="每 N 个 epoch 验证一次")
    # ── 其他 ──
    parser.add_argument("--no_eval", action="store_true", default=False)
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument("--print_freq", default=1, type=int)
    add_bool_argument(parser, "train_mask_decoder", default=True, help="train the SAM mask decoder")
    add_bool_argument(parser, "use_mm_start_end", default=True, help="use multimodal start/end tokens")
    parser.add_argument("--conv_type", default="llava_v1", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--deterministic", action="store_true")

    return parser.parse_args(args)


# ====================================================================
# Tokenizer & Collate (与 train_spca.py 一致)
# ====================================================================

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


# ====================================================================
# 主训练逻辑
# ====================================================================

def main(args):
    args = parse_args(args)
    if args.no_eval and args.eval_only:
        raise ValueError("--no_eval and --eval_only are mutually exclusive")
    seed_everything(args.seed, int(os.environ.get("RANK", "0")), args.deterministic)

    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    if args.auto_resume and not args.resume:
        resume_dir = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume_dir):
            args.resume = resume_dir
    args.log_txt_path = os.path.join(args.log_dir, "training_log.txt")

    if is_primary():
        os.makedirs(args.log_dir, exist_ok=True)
        save_run_config(args, os.path.join(args.log_dir, "config.json"))
        writer = SummaryWriter(args.log_dir)
        with open(args.log_txt_path, "a") as f:
            f.write(f"\n========== Optimized Fine-tuning: {args.exp_name} ==========\n")
            f.write(f"Config: lr={args.lr}, spca_lr_mul={args.spca_lr_mul}, "
                    f"epochs={args.epochs}, ema={args.use_ema}, "
                    f"label_smoothing={args.label_smoothing}\n")
    else:
        writer = None

    # ── Tokenizer ─────────────────────────────────────────
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version, cache_dir=None, model_max_length=args.model_max_length,
        padding_side="right", use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[SEG]")
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    if args.use_mm_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)

    # ── Model ─────────────────────────────────────────────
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
    vision_tower.to(dtype=torch_dtype, device=torch.device("cuda", args.local_rank))

    if not args.eval_only:
        model.get_model().initialize_lisa_modules(model.get_model().config)

    for p in vision_tower.parameters(): p.requires_grad = False
    for p in model.get_model().mm_projector.parameters(): p.requires_grad = False

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]
    model.resize_token_embeddings(len(tokenizer))

    # ── LoRA ─────────────────────────────────────────────
    if args.lora_r > 0:
        def find_linear_layers(model, lora_target_modules):
            cls = torch.nn.Linear
            lora_module_names = set()
            for name, module in model.named_modules():
                if (isinstance(module, cls) and
                    all(x not in name for x in ["visual_model", "vision_tower", "mm_projector",
                                                 "text_hidden_fcs", "side_network", "fusion_modules"]) and
                    any(x in name for x in lora_target_modules)):
                    lora_module_names.add(name)
            return sorted(list(lora_module_names))

        lora_target_modules = find_linear_layers(model, args.lora_target_modules.split(","))
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    model.resize_token_embeddings(len(tokenizer))

    # ── 可训练参数 ───────────────────────────────────────
    for n, p in model.named_parameters():
        if any(x in n for x in ["lm_head", "embed_tokens", "mask_decoder",
                                 "text_hidden_fcs", "side_network", "fusion_modules",
                                 "spectral_attn"]):
            p.requires_grad = True

    # ── 手动加载 checkpoint（绕开 DeepSpeed 优化器校验）──
    if args.resume:
        ckpt_file = latest_model_state_path(args.resume)
        if ckpt_file:
            args.warm_start_checkpoint = ckpt_file
            if is_primary():
                print(f"★ 先移动模型到 GPU 释放 CPU RAM...")
            model = model.to(torch.device("cuda", args.local_rank))
            if is_primary():
                print(f"★ 手动加载模型权重: {ckpt_file}")
            loaded = torch.load(ckpt_file, map_location="cpu")
            if isinstance(loaded, dict) and "module" in loaded:
                loaded = loaded["module"]
            if not isinstance(loaded, dict):
                raise TypeError("warm-start checkpoint does not contain a state dictionary")
            matched = set(model.state_dict()).intersection(loaded)
            if not any("side_network.spectral_attn" in key for key in matched):
                raise RuntimeError("warm-start checkpoint is incompatible with the LISA-RS model")
            missing, unexpected = model.load_state_dict(loaded, strict=False)
            del loaded
            model = model.cpu()
            if is_primary():
                print(
                    f"   state_dict 加载完毕: matched={len(matched)}, "
                    f"missing={len(missing)}, unexpected={len(unexpected)}"
                )

            if args.reinit_spca:
                n_reset = 0
                for name, m in model.named_modules():
                    if name.endswith("spectral_attn") and hasattr(m, "mlp"):
                        for sub in m.mlp.modules():
                            if isinstance(sub, nn.Linear):
                                nn.init.xavier_uniform_(sub.weight, gain=1.0)
                                nn.init.constant_(sub.bias, 0.0)
                                n_reset += 1
                if is_primary():
                    print(f"   ★ 已重置 {n_reset} 个 SPCA Linear 层")

            # 阻止 DeepSpeed 重复加载
            args.resume = ""
            args.auto_resume = False
        else:
            if is_primary():
                print(f"⚠ 未找到 mp_rank_00_model_states.pt，回退到 DeepSpeed 加载")

    # ── 打印可训练参数 ───────────────────────────────────
    if is_primary():
        trainable_params = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
        total_trainable = sum(x[1] for x in trainable_params)
        print(f"\n  可训练参数: {total_trainable / 1e6:.2f}M")

    # ── Dataset ──────────────────────────────────────────
    print(f"\n=> 加载训练集: {args.train_json}")
    train_dataset = JsonPotsdamReasoningDataset(
        json_path=args.train_json, base_dir=args.dataset_base_dir,
        tokenizer=tokenizer, vision_tower=args.vision_tower,
        image_size=args.image_size, clip_image_size=args.clip_image_size,
        rgb_indices=args.rgb_indices,
    )

    if not args.no_eval:
        print(f"=> 加载验证集: {args.val_json}")
        val_dataset = JsonPotsdamReasoningDataset(
            json_path=args.val_json, base_dir=args.val_dataset_base_dir,
            tokenizer=tokenizer, vision_tower=args.vision_tower,
            image_size=args.image_size, clip_image_size=args.clip_image_size,
            rgb_indices=args.rgb_indices,
        )
        print(f"   训练集: {len(train_dataset)}  |  验证集: {len(val_dataset)}")
    else:
        val_dataset = None
        print(f"   训练集: {len(train_dataset)}  |  验证已禁用")

    # ── DeepSpeed 配置（linear warmup + decay）────────────
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = args.warmup_epochs * args.steps_per_epoch

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "betas": (args.beta1, args.beta2),
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": total_steps,
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": warmup_steps,
                "warmup_type": "linear",
            },
        },
        "fp16": {"enabled": args.precision == "fp16"},
        "bf16": {"enabled": args.precision == "bf16"},
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": 3,
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "stage3_max_live_parameters": 1e9,
            "stage3_max_reuse_distance": 1e9,
            "stage3_prefetch_bucket_size": 5e8,
            "stage3_param_persistence_threshold": 1e6,
            "reduce_bucket_size": 5e8,
            "allgather_bucket_size": 5e8,
            "offload_optimizer": {"device": "cpu"},
            "offload_param": {"device": "cpu"},
        },
    }

    # ── SPCA 单独 lr param group ────────────────────────
    if args.spca_lr_mul != 1.0:
        spca_params, other_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            if "spectral_attn" in n:
                spca_params.append(p)
            else:
                other_params.append(p)
        if is_primary():
            print(f"\n★ SPCA 高 LR: spca({len(spca_params)} params) lr={args.lr * args.spca_lr_mul}, "
                  f"other({len(other_params)} params) lr={args.lr}")
        model_params_for_ds = [
            {"params": other_params, "lr": args.lr},
            {"params": spca_params, "lr": args.lr * args.spca_lr_mul},
        ]
    else:
        model_params_for_ds = list(model.parameters())

    # ── DeepSpeed 初始化 ─────────────────────────────────
    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model_params_for_ds,
        training_data=train_dataset,
        collate_fn=partial(
            custom_collate_fn, tokenizer=tokenizer, conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end, local_rank=args.local_rank,
        ),
        config=ds_config,
    )
    args.distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )

    # ── 修正 SPCA scheduler lr ──────────────────────────
    if args.spca_lr_mul != 1.0:
        underlying = optimizer.optimizer if hasattr(optimizer, "optimizer") else optimizer
        if len(underlying.param_groups) >= 2:
            spca_target_lr = args.lr * args.spca_lr_mul
            underlying.param_groups[1]["lr"] = spca_target_lr
            for attr in ("max_lrs", "warmup_max_lrs"):
                if hasattr(scheduler, attr):
                    lrs = getattr(scheduler, attr)
                    while len(lrs) < 2:
                        lrs.append(spca_target_lr)
                    lrs[1] = spca_target_lr
            if hasattr(scheduler, "base_lrs"):
                while len(scheduler.base_lrs) < 2:
                    scheduler.base_lrs.append(spca_target_lr)
                scheduler.base_lrs[1] = spca_target_lr
            if is_primary():
                print(f"  ✓ SPCA scheduler lr 已修正为 {spca_target_lr}")

    # ── EMA ──────────────────────────────────────────────
    ema = ModelEMA(model_engine, decay=args.ema_decay) if args.use_ema else None
    if is_primary() and ema is not None:
        print(f"★ EMA 已启用 (decay={args.ema_decay})")

    # ── Auto Resume ──────────────────────────────────────
    if args.auto_resume and len(args.resume) == 0:
        resume_dir = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume_dir):
            args.resume = resume_dir
    if is_primary():
        save_run_config(args, os.path.join(args.log_dir, "config.json"))

    if args.resume:
        try:
            load_path, client_state = model_engine.load_checkpoint(
                args.resume, load_module_strict=False,
                load_optimizer_states=False,
                load_lr_scheduler_states=False,
                load_module_only=True,
            )
            args.start_epoch = 0
            print(f"✅ 已加载模型权重，optimizer/scheduler 全新启动")
        except Exception as e:
            print(f"⚠ 恢复失败: {e}")
            args.start_epoch = 0

    # ── 验证 DataLoader ──────────────────────────────────
    if val_dataset is not None:
        val_sampler = DistributedEvalSampler(val_dataset)
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=args.val_batch_size, shuffle=False,
            num_workers=args.workers, sampler=val_sampler,
            collate_fn=partial(
                custom_collate_fn, tokenizer=tokenizer, conv_type=args.conv_type,
                use_mm_start_end=args.use_mm_start_end, local_rank=args.local_rank,
            ),
        )
    else:
        val_loader = None

    # ── Eval Only ────────────────────────────────────────
    if args.eval_only:
        if val_loader is None:
            raise ValueError("--eval_only cannot be combined with --no_eval")
        if ema is not None:
            ema.apply_shadow()
        giou, ciou = validate(val_loader, model_engine, 0, writer, args)
        if ema is not None:
            ema.restore()
        if writer is not None:
            writer.close()
        return

    # ── 训练循环 ─────────────────────────────────────────
    train_iter = iter(train_loader)
    best_giou = -1.0

    for epoch in range(args.start_epoch, args.epochs):
        # Set epoch for distributed sampler
        if hasattr(model_engine, 'training_dataloader') and hasattr(model_engine.training_dataloader, 'sampler'):
            model_engine.training_dataloader.sampler.set_epoch(epoch)
        elif hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        # ── Train ──────────────────────────────────────
        train_iter = train_one_epoch(
            train_loader, model_engine, epoch, scheduler, writer,
            train_iter, args, ema,
        )

        # ── Validate ───────────────────────────────────
        if (epoch + 1) % args.val_every == 0 and not args.no_eval:
            # 使用 EMA 权重做验证
            if ema is not None:
                ema.apply_shadow()

            giou, ciou = validate(val_loader, model_engine, epoch, writer, args)

            if ema is not None:
                ema.restore()

            is_best = giou > best_giou
            best_giou = max(giou, best_giou)

            if is_primary():
                val_log = (
                    f"\n*** Epoch {epoch} Validation ***\n"
                    f"gIoU: {giou:.4f} | cIoU: {ciou:.4f} | Best gIoU: {best_giou:.4f}\n"
                )
                with open(args.log_txt_path, "a") as f:
                    f.write(val_log)

            checkpoint_state = {
                "epoch": epoch,
                "best_giou": best_giou,
                "ciou": ciou,
                "selection_metric": "gIoU",
                "uses_ema_for_validation": ema is not None,
            }
            # The latest checkpoint always stores the raw training weights.
            save_deepspeed_checkpoint(
                model_engine,
                os.path.join(args.log_dir, "ckpt_model"),
                checkpoint_state,
            )
            if is_best:
                # Store the exact EMA weights that produced the reported best
                # metric, rather than saving the restored raw weights.
                if ema is not None:
                    ema.apply_shadow()
                save_deepspeed_checkpoint(
                    model_engine,
                    os.path.join(args.log_dir, "best_model"),
                    checkpoint_state,
                )
                if ema is not None:
                    ema.restore()
        else:
            save_deepspeed_checkpoint(
                model_engine,
                os.path.join(args.log_dir, "ckpt_model"),
                {
                    "epoch": epoch,
                    "best_giou": max(best_giou, 0.0),
                    "selection_metric": "gIoU" if best_giou >= 0 else None,
                    "uses_ema_for_validation": ema is not None,
                },
            )

    # ── 训练结束 ─────────────────────────────────────────
    if is_primary():
        print(f"\n{'='*60}")
        print(f"  训练完成！Best gIoU: {best_giou:.4f}")
        print(f"  Checkpoint: {args.log_dir}/ckpt_model")
        print(f"{'='*60}")
    if writer is not None:
        writer.close()


# ====================================================================
# 训练一个 Epoch
# ====================================================================

def train_one_epoch(train_loader, model, epoch, scheduler, writer, train_iter, args, ema=None):
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4f")
    ce_losses = AverageMeter("CeLoss", ":.4f")
    mask_bce_losses = AverageMeter("MaskBCELoss", ":.4f")
    mask_dice_losses = AverageMeter("MaskDICELoss", ":.4f")
    mask_losses = AverageMeter("MaskLoss", ":.4f")

    progress = ProgressMeter(
        args.steps_per_epoch,
        [batch_time, losses, ce_losses, mask_losses, mask_bce_losses, mask_dice_losses],
        prefix=f"Epoch: [{epoch}]",
    )
    model.train()
    end = time.time()

    for global_step in range(args.steps_per_epoch):
        for i in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except StopIteration:
                if hasattr(model, 'training_dataloader') and hasattr(model.training_dataloader, 'sampler'):
                    model.training_dataloader.sampler.set_epoch(epoch)
                elif hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
                    train_loader.sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                input_dict = next(train_iter)

            data_time.update(time.time() - end)
            input_dict = dict_to_cuda(input_dict)

            # Precision
            if args.precision == "fp16":
                input_dict["images"] = input_dict["images"].half()
                input_dict["images_clip"] = input_dict["images_clip"].half()
            elif args.precision == "bf16":
                input_dict["images"] = input_dict["images"].bfloat16()
                input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
            else:
                input_dict["images"] = input_dict["images"].float()
                input_dict["images_clip"] = input_dict["images_clip"].float()

            # 数据增强（仅训练时）
            if model.training:
                input_dict["images"], input_dict["images_clip"], input_dict["masks_list"] = \
                    apply_augmentation(
                        input_dict["images"], input_dict["images_clip"],
                        input_dict["masks_list"], input_dict["resize_list"],
                    )

            # Label smoothing for BCE mask loss
            if args.label_smoothing > 0:
                masks = input_dict["masks_list"]
                input_dict["masks_list"] = [
                    m * (1 - args.label_smoothing) + 0.5 * args.label_smoothing
                    for m in masks
                ]

            output_dict = model(**input_dict)
            loss = output_dict["loss"]
            ce_loss = output_dict["ce_loss"]
            mask_bce_loss = output_dict["mask_bce_loss"]
            mask_dice_loss = output_dict["mask_dice_loss"]
            mask_loss = output_dict["mask_loss"]

            losses.update(loss.item(), input_dict["images"].size(0))
            ce_losses.update(ce_loss.item(), input_dict["images"].size(0))
            mask_bce_losses.update(mask_bce_loss.item(), input_dict["images"].size(0))
            mask_dice_losses.update(mask_dice_loss.item(), input_dict["images"].size(0))
            mask_losses.update(mask_loss.item(), input_dict["images"].size(0))

            model.backward(loss)
            model.step()

            # EMA update
            if ema is not None:
                ema.update()

        batch_time.update(time.time() - end)
        end = time.time()

        # Logging
        if global_step % args.print_freq == 0:
            if args.distributed:
                batch_time.all_reduce()
                data_time.all_reduce()
                losses.all_reduce()
                ce_losses.all_reduce()
                mask_bce_losses.all_reduce()
                mask_dice_losses.all_reduce()
                mask_losses.all_reduce()

            if is_primary():
                progress.display(global_step + 1)
                step_idx = global_step + epoch * args.steps_per_epoch

                log_msg = (
                    f"Epoch: [{epoch}][{global_step + 1}/{args.steps_per_epoch}] "
                    f"Loss: {losses.avg:.4f}, CE: {ce_losses.avg:.4f}, "
                    f"Mask BCE: {mask_bce_losses.avg:.4f}, "
                    f"Mask DICE: {mask_dice_losses.avg:.4f}\n"
                )
                with open(args.log_txt_path, "a") as f:
                    f.write(log_msg)

                # TensorBoard
                if writer is not None:
                    writer.add_scalar("train/loss", losses.avg, step_idx)
                    writer.add_scalar("train/ce_loss", ce_losses.avg, step_idx)
                    writer.add_scalar("train/mask_bce_loss", mask_bce_losses.avg, step_idx)
                    writer.add_scalar("train/mask_dice_loss", mask_dice_losses.avg, step_idx)
                    writer.add_scalar("train/mask_loss", mask_losses.avg, step_idx)

                    # 记录 SPCA 权重
                    try:
                        img_encoder = None
                        for name, module in model.named_modules():
                            if name.endswith('visual_model.image_encoder'):
                                img_encoder = module
                                break
                        if img_encoder is not None and hasattr(img_encoder.side_network, 'spectral_attn'):
                            attn = img_encoder.side_network.spectral_attn
                            if hasattr(attn, 'current_attn'):
                                for b_idx in range(len(attn.current_attn)):
                                    writer.add_scalar(
                                        f"SPCA_Weights/Band_{b_idx}",
                                        attn.current_attn[b_idx].item(), step_idx,
                                    )

                        # 记录 Fusion Gate
                        if img_encoder is not None:
                            gate_vals = []
                            for layer_idx, fusion_mod in enumerate(img_encoder.fusion_modules):
                                if hasattr(fusion_mod, 'current_gate'):
                                    g_val = fusion_mod.current_gate.item()
                                    writer.add_scalar(f"Fusion_Gates/Layer_{layer_idx}", g_val, step_idx)
                                    gate_vals.append(g_val)
                            if gate_vals:
                                writer.add_scalar("Fusion_Gates/Average", sum(gate_vals) / len(gate_vals), step_idx)
                    except Exception as e:
                        pass

                # 打印 SPCA 权重
                try:
                    img_encoder = None
                    for name, module in model.named_modules():
                        if name.endswith('visual_model.image_encoder'):
                            img_encoder = module
                            break
                    if img_encoder is not None and hasattr(img_encoder.side_network, 'spectral_attn'):
                        attn = img_encoder.side_network.spectral_attn
                        if hasattr(attn, 'current_attn'):
                            w = attn.current_attn.detach().cpu().numpy()
                            w_str = " ".join(f"B{i}={v:.4f}" for i, v in enumerate(w))
                            print(f"   📡 SPCA 波段权重: {w_str}")
                except Exception:
                    pass

            batch_time.reset()
            data_time.reset()
            losses.reset()
            ce_losses.reset()
            mask_bce_losses.reset()
            mask_dice_losses.reset()
            mask_losses.reset()

    return train_iter


# ====================================================================
# 验证（委托给 _spca_eval）
# ====================================================================

def validate(val_loader, model_engine, epoch, writer, args):
    return _enhanced_validate(val_loader, model_engine, epoch, writer, args)


if __name__ == "__main__":
    main(sys.argv[1:])
