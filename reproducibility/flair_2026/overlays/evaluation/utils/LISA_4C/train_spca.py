import argparse
import os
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

from model.LISA_4C import LISAForCausalLM
from model.llava import conversation as conversation_lib
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN,
                         AverageMeter, ProgressMeter, Summary, dict_to_cuda)
from utils.LISA_4C.distributed import DistributedEvalSampler
from utils.LISA_4C.checkpointing import (
    CHECKPOINT_MODES,
    is_primary,
    latest_model_state_path,
    save_training_checkpoint,
)
from utils.LISA_4C.Npy4CJsonDataset import JsonPotsdamReasoningDataset
from utils.LISA_4C.reproducibility import (
    save_run_config,
    save_runtime_summary,
    seed_everything,
)
from utils.LISA_4C.defaults import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RUN_DIR,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_VISION_TOWER,
    NIR_CONTROL_MODES,
    add_bool_argument,
    parse_rgb_indices,
)

from utils.LISA_4C._spca_eval import enhanced_validate as _enhanced_validate

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200


def parse_args(args):
    parser = argparse.ArgumentParser(description="LISA_4C Model Training with JSON & Resume")
    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
    parser.add_argument("--version", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--vis_save_path", default=os.path.join(DEFAULT_OUTPUT_DIR, "validation"), type=str)
    parser.add_argument(
        "--precision", default="bf16", type=str, choices=["fp32", "bf16", "fp16"],
    )
    parser.add_argument("--image_size", default=1024, type=int, help="image size for SAM")
    parser.add_argument("--clip_image_size", default=336, type=int, help="image size for CLIP")
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--vision-tower", default=DEFAULT_VISION_TOWER,
                        type=str)
    parser.add_argument("--rgb_indices", default=(0, 1, 2), type=parse_rgb_indices,
                        help="source NPY channels used as RGB, e.g. 1,2,3 for NIR-R-G-B")
    parser.add_argument(
        "--nir_mode", default="real", choices=NIR_CONTROL_MODES,
        help="fourth-channel control used for causal NIR experiments",
    )
    parser.add_argument(
        "--nir_shuffle_seed", default=None, type=int,
        help="image-level donor permutation seed for shuffled NIR; defaults to --seed",
    )

    # [新增] JSON 数据集路径
    parser.add_argument("--train_json", required=True, type=str, help="训练集 JSON 路径")
    parser.add_argument("--val_json", required=True, type=str, help="验证集 JSON 路径")

    # [修改] 分离训练集和验证集的图片根目录
    parser.add_argument("--dataset_base_dir", required=True, type=str,
                        help="训练集图片文件的根目录")
    parser.add_argument("--val_dataset_base_dir", required=True, type=str,
                        help="验证集图片文件的根目录")

    parser.add_argument(
        "--sam_in_channels", default=4, type=int, choices=(1, 2, 4),
        help=(
            "channels exposed to the spectral side path: 1=NIR, "
            "2=red+NIR, 4=RGB+NIR; the frozen SAM path always receives RGB"
        ),
    )

    parser.add_argument("--log_base_dir", default=DEFAULT_RUN_DIR, type=str)
    parser.add_argument("--exp_name", default="lisa-potsdam-spca", type=str)
    parser.add_argument(
        "--checkpoint_mode", default="deepspeed", choices=CHECKPOINT_MODES,
        help="deepspeed=resume-capable, trainable=compact inference artifact, none=smoke test",
    )
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--steps_per_epoch", default=100, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--grad_accumulation_steps", default=4, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument(
        "--max_val_visualizations", default=32, type=int,
        help="maximum validation overlays saved per evaluation (0 disables)",
    )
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
    parser.add_argument(
        "--eval_every", default=1, type=int,
        help="validate every N epochs and always on the final epoch",
    )
    parser.add_argument("--vision_pretrained", default=DEFAULT_SAM_CHECKPOINT, type=str)
    parser.add_argument("--out_dim", default=256, type=int)

    # [关键] Resume 参数
    parser.add_argument("--resume", default="", type=str,
                        help="如果你想强制指定某个上一次训练的 checkpoint 路径，填在这里")
    add_bool_argument(parser, "auto_resume", default=True,
                      help="automatically resume from log_dir/exp_name/ckpt_model")

    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    add_bool_argument(parser, "train_mask_decoder", default=True, help="train the SAM mask decoder")
    add_bool_argument(parser, "use_mm_start_end", default=True, help="use multimodal start/end tokens")
    parser.add_argument("--conv_type", default="llava_v1", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--deterministic", action="store_true",
                        help="request deterministic PyTorch kernels (slower)")

    # ── SPCA 单独高 lr 续训专用 ────────────────────────────
    parser.add_argument("--spca_lr_mul", default=1.0, type=float,
                        help="SPCA 参数学习率倍率（10.0 表示用 10× lr 单独训练 SPCA）")
    parser.add_argument("--reinit_spca", action="store_true", default=False,
                        help="加载 ckpt 后用 xavier(gain=1.0) 重置 SPCA mlp，让它从可训练状态重启")

    parsed = parser.parse_args(args)
    if parsed.nir_shuffle_seed is None:
        parsed.nir_shuffle_seed = parsed.seed
    if parsed.eval_every < 1:
        parser.error("--eval_every must be at least 1")
    if parsed.max_val_visualizations < 0:
        parser.error("--max_val_visualizations must be non-negative")
    return parsed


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
    run_wall_start = time.time()
    if args.no_eval and args.eval_only:
        raise ValueError("--no_eval and --eval_only are mutually exclusive")
    seed_everything(args.seed, int(os.environ.get("RANK", "0")), args.deterministic)

    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    if args.auto_resume and not args.resume and args.checkpoint_mode == "deepspeed":
        resume_dir = os.path.join(args.log_dir, "ckpt_model")
        if latest_model_state_path(resume_dir) is not None:
            args.resume = resume_dir
    args.log_txt_path = os.path.join(args.log_dir, "training_log.txt")

    if is_primary():
        os.makedirs(args.log_dir, exist_ok=True)
        save_run_config(args, os.path.join(args.log_dir, "config.json"))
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
    vision_tower.to(dtype=torch_dtype, device=torch.device("cuda", args.local_rank))

    seed_everything(args.seed + 104729)  # independent SAM/text initialization stream
    if not args.eval_only:
        model.get_model().initialize_lisa_modules(model.get_model().config)

    for p in vision_tower.parameters(): p.requires_grad = False
    for p in model.get_model().mm_projector.parameters(): p.requires_grad = False

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]
    seed_everything(args.seed + 130363)  # shared new-token initialization stream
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
        seed_everything(args.seed + 155921)  # shared language-LoRA initialization stream
        model = get_peft_model(model, lora_config)

    model.resize_token_embeddings(len(tokenizer))

    # 设置可训练参数：包含 Side Network 和 Fusion Modules
    for n, p in model.named_parameters():
        if any(x in n for x in
               ["lm_head", "embed_tokens", "mask_decoder", "text_hidden_fcs", "side_network", "fusion_modules",
                "spectral_attn"]):
            p.requires_grad = True

    finalize_capacity_model(model, args)

    # ─────────────────────────────────────────────────────────────
    # 关键：SPCA 高 lr 续训时，提前手动加载模型权重 + 重置 SPCA
    #   原因：DeepSpeed bf16 ZeRO-2 的 load_checkpoint 即使 load_module_only=True
    #         也会试图读 optimizer state 来恢复 fp32 master，导致 param_group
    #         形状校验失败。所以我们绕过 DS 的 ckpt 机制，直接 torch.load。
    # ─────────────────────────────────────────────────────────────
    if args.spca_lr_mul != 1.0 and args.resume:
        ckpt_file = latest_model_state_path(args.resume)
        if ckpt_file:
            args.warm_start_checkpoint = ckpt_file
            if is_primary():
                print(f"★ 先移动模型到 GPU 释放 CPU RAM...")
            # 先把模型移到 GPU，腾出 CPU 内存给 torch.load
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
            # 把模型移回 CPU，等 DeepSpeed 接管
            model = model.cpu()
            if is_primary():
                print(
                    f"   state_dict 加载完毕: matched={len(matched)}, "
                    f"missing={len(missing)}, unexpected={len(unexpected)}"
                )
                if len(unexpected) > 0:
                    print(f"   sample unexpected: {unexpected[0]}")

            # 检查 SPCA 是否真的被加载（abs.mean 应该 ≈ 0.052 if it's the old ckpt）
            for n, p in model.named_parameters():
                if is_primary() and "spectral_attn.mlp.0.weight" in n:
                    print(f"   ★ 加载后 SPCA mlp[0].weight abs.mean = {p.float().abs().mean().item():.5f}")
                    break

            # 这里就重置 SPCA，避免后面 deepspeed load_checkpoint 再覆盖
            if args.reinit_spca:
                import torch.nn as _nn
                n_reset = 0
                for name, m in model.named_modules():
                    if name.endswith("spectral_attn") and hasattr(m, "mlp"):
                        for sub in m.mlp.modules():
                            if isinstance(sub, _nn.Linear):
                                _nn.init.xavier_uniform_(sub.weight, gain=1.0)
                                _nn.init.constant_(sub.bias, 0.0)
                                n_reset += 1
                if is_primary():
                    print(f"   ★ 已重置 {n_reset} 个 SPCA Linear 层 (xavier gain=1.0, bias=0)")

            # 阻止后面 DeepSpeed 的 load_checkpoint 和重复 reinit
            args.resume = ""
            args.auto_resume = False
            args.reinit_spca = False   # 已在此处 reset，避免 DS init 后再 reset 一次
        else:
            if is_primary():
                print(f"⚠ 没在 {args.resume} 找到 mp_rank_00_model_states.pt，回退到 DeepSpeed 加载")

    print(f"Initializing Train Dataset from JSON: {args.train_json}")
    train_dataset = JsonPotsdamReasoningDataset(
        json_path=args.train_json,
        base_dir=args.dataset_base_dir,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        image_size=args.image_size,
        clip_image_size=args.clip_image_size,
        rgb_indices=args.rgb_indices,
        nir_mode=args.nir_mode,
        nir_shuffle_seed=args.nir_shuffle_seed,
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
            rgb_indices=args.rgb_indices,
            nir_mode=args.nir_mode,
            nir_shuffle_seed=args.nir_shuffle_seed,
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
    if is_primary():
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

    # ────────────────────────────────────────────────────────
    # SPCA 单独 lr：把 trainable params 分两组，spectral_attn 单独一组
    # ────────────────────────────────────────────────────────
    if args.spca_lr_mul != 1.0:
        spca_params, other_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "spectral_attn" in n:
                spca_params.append(p)
            else:
                other_params.append(p)
        if is_primary():
            print(f"\n★ SPCA 高 lr 训练模式：")
            print(f"  spca_params:  {len(spca_params)} 个张量,  lr = {args.lr * args.spca_lr_mul}")
            print(f"  other_params: {len(other_params)} 个张量,  lr = {args.lr}")
        model_params_for_ds = [
            {"params": other_params,  "lr": args.lr},
            {"params": spca_params,   "lr": args.lr * args.spca_lr_mul},
        ]
    else:
        model_params_for_ds = list(model.parameters())

    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model, model_parameters=model_params_for_ds, training_data=train_dataset,
        collate_fn=partial(custom_collate_fn, tokenizer=tokenizer, conv_type=args.conv_type,
                           use_mm_start_end=args.use_mm_start_end, local_rank=args.local_rank),
        config=ds_config,
    )
    # Dedicated sampler/worker RNGs keep data exposure independent of model RNG consumption.
    capacity_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=1, rank=0, shuffle=True, seed=args.seed, drop_last=False)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=capacity_sampler,
        num_workers=args.workers, pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed + 100000),
        collate_fn=partial(custom_collate_fn, tokenizer=tokenizer, conv_type=args.conv_type,
                           use_mm_start_end=args.use_mm_start_end, local_rank=args.local_rank))
    model_engine.training_dataloader = train_loader
    args.distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )

    # Keep optimizer and scheduler parameter groups identical on every rank.
    underlying = optimizer.optimizer if hasattr(optimizer, "optimizer") else optimizer
    if is_primary():
        print("\n" + "★" * 60)
        print("DeepSpeed 初始化后的实际 param_groups 和 lr：")
        for gi, group in enumerate(underlying.param_groups):
            n_params = sum(p.numel() for p in group["params"])
            print(f"  group {gi}: lr={group['lr']:.6g}  params={len(group['params'])}  total_numel={n_params:,}")

    # DeepSpeed's scheduler otherwise flattens both groups to one max LR.
    if args.spca_lr_mul != 1.0 and len(underlying.param_groups) >= 2:
        spca_target_lr = args.lr * args.spca_lr_mul
        underlying.param_groups[1]["lr"] = spca_target_lr
        for attr in ("max_lrs", "warmup_max_lrs"):
            if hasattr(scheduler, attr):
                lrs = getattr(scheduler, attr)
                while len(lrs) < 2:
                    lrs.append(spca_target_lr)
                lrs[1] = spca_target_lr
                if is_primary():
                    print(f"  ✓ 已设置 scheduler.{attr} = {lrs}")
        if hasattr(scheduler, "base_lrs"):
            while len(scheduler.base_lrs) < 2:
                scheduler.base_lrs.append(spca_target_lr)
            scheduler.base_lrs[1] = spca_target_lr
            if is_primary():
                print(f"  ✓ 已设置 scheduler.base_lrs = {scheduler.base_lrs}")
        if hasattr(scheduler, "min_lrs"):
            while len(scheduler.min_lrs) < 2:
                scheduler.min_lrs.append(0.0)
        if is_primary():
            print(f"  ✓ SPCA group 实际 lr = {underlying.param_groups[1]['lr']:.6g}")

    if is_primary():
        print("★" * 60 + "\n")

    # ==========================================================
    # [强化] 断点续训 (Resume Training) 逻辑
    # ==========================================================
    if args.auto_resume and len(args.resume) == 0:
        resume_dir = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume_dir):
            args.resume = resume_dir
    if is_primary():
        save_run_config(args, os.path.join(args.log_dir, "config.json"))

    resume_best_score, resume_best_ciou = -1.0, 0.0
    if args.resume:
        # SPCA 高 lr 续训：必须只加载模型权重，不加载旧优化器/scheduler
        #   旧 optimizer 状态没有 SPCA 单独的 param group，且 scheduler lr 在衰减末期
        module_only = (args.spca_lr_mul != 1.0)
        print(f"尝试从 {args.resume} 恢复训练权重"
              + ("（仅模型权重，重新开始优化器）" if module_only else "（包含优化器+scheduler）") + " ...")
        try:
            load_path, client_state = model_engine.load_checkpoint(
                args.resume,
                load_module_strict=False,
                load_optimizer_states=not module_only,
                load_lr_scheduler_states=not module_only,
                load_module_only=module_only,
            )
            if module_only:
                args.start_epoch = 0
                print(f"✅ 已加载模型权重，optimizer/scheduler 全新启动。从 Epoch 0 训练。")
            else:
                client_state = client_state or {}
                if "epoch" in client_state:
                    args.start_epoch = int(client_state["epoch"]) + 1
                else:
                    with open(os.path.join(args.resume, "latest"), "r") as f:
                        ckpt_dir = f.readlines()[0].strip()
                    args.start_epoch = int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
                resume_best_score = float(client_state.get("best_giou", -1.0))
                resume_best_ciou = float(client_state.get("best_ciou", 0.0))
                print(f"✅ 成功加载 Checkpoint！将从 Epoch {args.start_epoch} 继续训练。")
        except Exception as e:
            print(f"⚠️ 恢复训练失败 (可能是找不到 checkpoint 文件): {e}\n模型将从 Epoch 0 重新开始训练。")
            args.start_epoch = 0

    # ────────────────────────────────────────────────────────
    # 续训专用：重置 SPCA 权重为 xavier(gain=1.0)
    # 必须在 load_checkpoint 之后调用，否则会被 ckpt 覆盖回去
    # ────────────────────────────────────────────────────────
    if args.reinit_spca:
        import torch.nn as _nn
        n_reset = 0
        # 通过 PEFT 包装拿到底层 LISA
        unwrapped = model_engine.module
        for name, m in unwrapped.named_modules():
            if name.endswith("spectral_attn") and hasattr(m, "mlp"):
                for sub in m.mlp.modules():
                    if isinstance(sub, _nn.Linear):
                        _nn.init.xavier_uniform_(sub.weight, gain=1.0)
                        _nn.init.constant_(sub.bias, 0.0)
                        n_reset += 1
        if is_primary():
            print(f"★ 已重置 {n_reset} 个 SPCA Linear 层（xavier_uniform, gain=1.0, bias=0）")

    if val_dataset is not None:
        val_sampler = DistributedEvalSampler(val_dataset)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False,
                                                 num_workers=args.workers, sampler=val_sampler,
                                                 collate_fn=partial(custom_collate_fn, tokenizer=tokenizer,
                                                                    conv_type=args.conv_type,
                                                                    use_mm_start_end=args.use_mm_start_end,
                                                                    local_rank=args.local_rank))

    train_iter = iter(train_loader)
    best_score, cur_ciou = resume_best_score, resume_best_ciou

    if args.eval_only:
        giou, ciou = validate(val_loader, model_engine, args.start_epoch, writer, args)
        if writer is not None:
            writer.close()
        if is_primary():
            save_runtime_summary(args.log_dir, run_wall_start, mode="eval_only")
        return

    for epoch in range(args.start_epoch, args.epochs):
        # ======================================================
        # 🛠️ 修改 1：兼容 DeepSpeed 套娃，正确获取 sampler 并 set_epoch
        # ======================================================
        if hasattr(model_engine, 'training_dataloader') and hasattr(model_engine.training_dataloader, 'sampler'):
            model_engine.training_dataloader.sampler.set_epoch(epoch)
        elif hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        train_iter = train(train_loader, model_engine, epoch, scheduler, writer, train_iter, args)

        should_evaluate = not args.no_eval and (
            (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs
        )
        if should_evaluate:
            giou, ciou = validate(val_loader, model_engine, epoch, writer, args)
            is_best = giou > best_score
            best_score = max(giou, best_score)
            cur_ciou = ciou if is_best else cur_ciou

            if is_primary():
                val_log_msg = f"\n*** Epoch {epoch} Validation ***\n" f"Current gIoU: {giou:.4f} | Current cIoU: {ciou:.4f}\n" f"Best gIoU so far: {best_score:.4f} | Best cIoU so far: {cur_ciou:.4f}\n" f"********************************\n\n"
                with open(args.log_txt_path, "a") as f:
                    f.write(val_log_msg)

            checkpoint_state = {
                "epoch": epoch,
                "best_giou": best_score,
                "best_ciou": cur_ciou,
                "selection_metric": "gIoU",
            }
            save_training_checkpoint(
                model_engine,
                os.path.join(args.log_dir, "ckpt_model"),
                checkpoint_state,
                args.checkpoint_mode,
            )
            if is_best:
                save_training_checkpoint(
                    model_engine,
                    os.path.join(args.log_dir, "best_model"),
                    checkpoint_state,
                    args.checkpoint_mode,
                )
        elif args.no_eval:
            save_training_checkpoint(
                model_engine,
                os.path.join(args.log_dir, "ckpt_model"),
                {"epoch": epoch, "selection_metric": None},
                args.checkpoint_mode,
            )

    if writer is not None:
        writer.close()
    if is_primary():
        save_runtime_summary(
            args.log_dir,
            run_wall_start,
            mode="train",
            start_epoch=args.start_epoch,
            end_epoch=args.epochs,
            optimizer_steps=max(0, args.epochs - args.start_epoch) * args.steps_per_epoch,
            examples_seen=(
                max(0, args.epochs - args.start_epoch)
                * args.steps_per_epoch
                * args.grad_accumulation_steps
                * args.batch_size
            ),
        )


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

    if is_primary():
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

            if is_primary() and global_step == 0 and i == 0:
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
            check_capacity_step(model, args, loss)
            model.step()
            if is_primary():
                with open(os.path.join(args.log_dir, "input_order.jsonl"), "a") as trace:
                    trace.write(json.dumps({"epoch": epoch, "step": global_step,
                                            "micro": i, "paths": input_dict["image_paths"],
                                            "classes": input_dict["sampled_classes_list"]}) + "\n")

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

            if is_primary():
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
    """
    统一评估入口。

    直接委托给 _spca_eval.enhanced_validate —— 它完整保留了原本的
    可视化 / 日志行为（per-sample IoU 打印、cv2 叠加图保存到 vis_dir 等），
    并在此之上累加每类 TP/FP/FN/TN，额外输出 mIoU / mAcc / mF1 /
    mPrecision / mRecall / overall PixelAcc，同步写 TensorBoard 和
    args.log_txt_path。返回值仍为 (giou, ciou)，与 main 里的调用约定一致。
    """
    return _enhanced_validate(val_loader, model_engine, epoch, writer, args)


if __name__ == "__main__":
    main(sys.argv[1:])
