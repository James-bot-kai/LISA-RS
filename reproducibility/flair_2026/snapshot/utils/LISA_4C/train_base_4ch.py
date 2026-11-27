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
from deepspeed.utils import safe_get_full_grad
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.tensorboard import SummaryWriter
import torch.utils.data
import torch.utils.data.distributed
from torchvision import transforms

from model.LISAbaseline4ch import LISAForCausalLM
from model.native4_init import NIR_KERNEL_INITIALIZATIONS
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

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200


def parse_args(args):
    parser = argparse.ArgumentParser(description="LISA Baseline Model Training with JSON & Resume")
    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
    parser.add_argument("--version", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--vis_save_path", default=os.path.join(DEFAULT_OUTPUT_DIR, "baseline_4ch"), type=str)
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
                        help="source NPY channels used as RGB")
    parser.add_argument(
        "--nir_mode", default="real", choices=NIR_CONTROL_MODES,
        help="fourth-channel control used for causal NIR experiments",
    )
    parser.add_argument(
        "--nir_shuffle_seed", default=None, type=int,
        help="image-level donor permutation seed for shuffled NIR; defaults to --seed",
    )
    parser.add_argument(
        "--nir_kernel_init", default="red", choices=NIR_KERNEL_INITIALIZATIONS,
        help="initialization of the added NIR patch-embedding kernel",
    )
    parser.add_argument(
        "--sam_unfreeze_first_blocks", default=0, type=int,
        help="number of earliest SAM image-encoder blocks to fine-tune in the native 4-ch baseline",
    )
    add_bool_argument(
        parser,
        "sam_gradient_checkpointing",
        default=True,
        help="checkpoint SAM encoder blocks so gradients can reach the trainable 4-ch patch embedding",
    )
    add_bool_argument(
        parser,
        "verify_nir_gradient",
        default=True,
        help="fail the first training step if the added NIR patch kernel receives no valid gradient",
    )

    parser.add_argument("--train_json", required=True, type=str, help="训练集 JSON 路径")
    parser.add_argument("--val_json", required=True, type=str, help="验证集 JSON 路径")

    parser.add_argument("--dataset_base_dir", required=True, type=str,
                        help="训练集图片文件的根目录")
    parser.add_argument("--val_dataset_base_dir", required=True, type=str,
                        help="验证集图片文件的根目录")

    parser.add_argument("--log_base_dir", default=DEFAULT_RUN_DIR, type=str)
    parser.add_argument("--exp_name", default="lisa-potsdam-naive4ch", type=str)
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

    parser.add_argument("--resume", default="", type=str)
    add_bool_argument(parser, "auto_resume", default=True,
                      help="automatically resume from log_dir/exp_name/ckpt_model")

    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    add_bool_argument(parser, "train_mask_decoder", default=True, help="train the SAM mask decoder")
    add_bool_argument(parser, "use_mm_start_end", default=True, help="use multimodal start/end tokens")
    parser.add_argument("--conv_type", default="llava_v1", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--deterministic", action="store_true")

    parsed = parser.parse_args(args)
    if parsed.nir_shuffle_seed is None:
        parsed.nir_shuffle_seed = parsed.seed
    if parsed.sam_unfreeze_first_blocks < 0:
        parser.error("--sam_unfreeze_first_blocks must be non-negative")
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
        # 保留完整4通道给4ch模型
        images_list.append(images[:4, :, :])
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
        "nir_kernel_init": args.nir_kernel_init,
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

    # ★ LISAbaseline4ch 的 initialize_lisa_modules 自带 4ch 扩展
    model.get_model().initialize_lisa_modules(model.get_model().config)
    model.get_model().visual_model.image_encoder.use_gradient_checkpointing = (
        args.sam_gradient_checkpointing
    )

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
                                                    ["visual_model", "vision_tower", "mm_projector",
                                                     "text_hidden_fcs"]]) and any(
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

    # ★ 加入 patch_embed 使 4ch 卷积层可训练
    for n, p in model.named_parameters():
        if any(x in n for x in ["lm_head", "embed_tokens", "mask_decoder", "text_hidden_fcs", "patch_embed"]):
            p.requires_grad = True

    sam_blocks = model.get_model().visual_model.image_encoder.blocks
    if args.sam_unfreeze_first_blocks > len(sam_blocks):
        raise ValueError(
            f"--sam_unfreeze_first_blocks={args.sam_unfreeze_first_blocks} exceeds "
            f"the encoder depth ({len(sam_blocks)})"
        )
    for block in sam_blocks[:args.sam_unfreeze_first_blocks]:
        block.train()
        for parameter in block.parameters():
            parameter.requires_grad = True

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

    if is_primary():
        print("\n========== Baseline 可训练参数检查 ==========")
        trainable_params = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
        total_trainable = sum(x[1] for x in trainable_params)
        print(f"可训练参数: {total_trainable / 1e6:.2f}M")
        print("\n可训练模块列表（前15个）:")
        for n, size in trainable_params[:15]:
            print(f"  {n}: {size:,}")
        print("=============================================\n")

    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), training_data=train_dataset,
        collate_fn=partial(custom_collate_fn, tokenizer=tokenizer, conv_type=args.conv_type,
                           use_mm_start_end=args.use_mm_start_end, local_rank=args.local_rank),
        config=ds_config,
    )
    args.distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )

    if args.auto_resume and len(args.resume) == 0:
        resume_dir = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume_dir):
            args.resume = resume_dir
    if is_primary():
        save_run_config(args, os.path.join(args.log_dir, "config.json"))

    resume_best_score, resume_best_ciou = -1.0, 0.0
    if args.resume:
        print(f"尝试从 {args.resume} 恢复训练权重和优化器状态...")
        try:
            load_path, client_state = model_engine.load_checkpoint(args.resume, load_module_strict=False)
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
            print(f"⚠️ 恢复训练失败: {e}\n模型将从 Epoch 0 重新开始训练。")
            args.start_epoch = 0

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
                val_log_msg = (f"\n*** Epoch {epoch} Validation ***\n"
                               f"Current gIoU: {giou:.4f} | Current cIoU: {ciou:.4f}\n"
                               f"Best gIoU so far: {best_score:.4f} | Best cIoU so far: {cur_ciou:.4f}\n"
                               f"********************************\n\n")
                with open(args.log_txt_path, "a") as f:
                    f.write(val_log_msg)

            checkpoint_state = {
                "epoch": epoch,
                "best_giou": best_score,
                "best_ciou": cur_ciou,
                "selection_metric": "gIoU",
            }
            save_training_checkpoint(
                model_engine, os.path.join(args.log_dir, "ckpt_model"), checkpoint_state,
                args.checkpoint_mode,
            )
            if is_best:
                save_training_checkpoint(
                    model_engine, os.path.join(args.log_dir, "best_model"), checkpoint_state,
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

            if (
                args.verify_nir_gradient
                and epoch == args.start_epoch
                and global_step == 0
                and i == 0
            ):
                unwrapped = getattr(model, "module", model)
                nir_weight = next(
                    parameter
                    for name, parameter in unwrapped.named_parameters()
                    if name.endswith("visual_model.image_encoder.patch_embed.proj.weight")
                )
                # ZeRO-1/2 may move the reduced gradient out of ``.grad`` and
                # into the parameter's high-precision partition immediately
                # after backward. ``safe_get_full_grad`` handles both ordinary
                # PyTorch parameters and DeepSpeed-managed parameters, avoiding
                # a false "no gradient" failure under ZeRO-2.
                gradient = safe_get_full_grad(nir_weight)
                if gradient is None:
                    raise RuntimeError(
                        "native 4-ch NIR patch kernel has no gradient after DeepSpeed backward; "
                        "the baseline is not trainable"
                    )
                nir_gradient = gradient[:, 3:4].detach().float()
                gradient_norm = float(nir_gradient.norm().item())
                if not torch.isfinite(nir_gradient).all() or gradient_norm == 0.0:
                    raise RuntimeError(
                        f"native 4-ch NIR patch-kernel gradient is invalid (norm={gradient_norm})"
                    )
                if is_primary():
                    print(
                        "✅ Native 4-ch NIR kernel gradient verified: "
                        f"L2={gradient_norm:.6g}"
                    )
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

            if is_primary():
                progress.display(global_step + 1)
                log_msg = (f"Epoch: [{epoch}][{global_step + 1}/{args.steps_per_epoch}] "
                           f"Loss: {losses.avg:.4f}, CE: {ce_losses.avg:.4f}, "
                           f"Mask DICE: {mask_dice_losses.avg:.4f}\n")
                with open(args.log_txt_path, "a") as f:
                    f.write(log_msg)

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
    """Use the shared metric implementation for comparable baselines."""

    from utils.LISA_4C._spca_eval import enhanced_validate

    return enhanced_validate(val_loader, model_engine, epoch, writer, args)


if __name__ == "__main__":
    main(sys.argv[1:])
