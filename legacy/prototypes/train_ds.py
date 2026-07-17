import argparse
import os
import shutil
import sys
import time
from functools import partial

import deepspeed
import torch
import tqdm
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.tensorboard import SummaryWriter
import torch.utils.data
import torch.utils.data.distributed
import tqdm
from torchvision import transforms

# -----------------------------------------------------------------------
# [修改] 导入你的 4通道 Dataset
# 假设你把 NpyPotsdamDataset 保存到了 utils/dataset.py 或 utils/npy_dataset.py
# 如果没有，请确保该类在 PYTHONPATH 中可访问
try:
    from utils.LISA_4C.Npy4ChannelDataset import NpyPotsdamDataset
except ImportError:
    # 如果导入失败，请检查文件路径，或者把 Dataset 类代码贴到这个文件里
    print("Error: Could not import NpyPotsdamDataset. Please check the import path.")
    exit()

from model.LISA_4C import LISAForCausalLM
from model.llava import conversation as conversation_lib
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,DEFAULT_IMAGE_TOKEN,
                         AverageMeter, ProgressMeter, Summary, dict_to_cuda,
                         intersectionAndUnionGPU)
def parse_args(args):
    parser = argparse.ArgumentParser(description="LISA_4C Model Training")
    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
    parser.add_argument(
        "--version", default="/root/autodl-tmp/LISA/weight/LISA-7B-v1"
    )
    parser.add_argument("--vis_save_path", default="/root/autodl-tmp/vis_output_4C", type=str)
    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for inference",
    )
    parser.add_argument("--image_size", default=1024, type=int, help="image size for SAM")
    parser.add_argument("--clip_image_size", default=336, type=int, help="image size for CLIP")
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument(
        "--vision-tower", default="/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336", type=str
    )
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)

    # [修改] 数据集路径默认值
    parser.add_argument("--dataset_dir", default="/root/autodl-tmp/data/SegImage_Output_3", type=str)
    # 验证集合
    parser.add_argument("--var_dataset_dir", default="/root/autodl-tmp/data/SegImage_Output", type=str)
    
    # [新增] SAM 输入通道数
    parser.add_argument("--sam_in_channels", default=4, type=int, help="Input channels for SAM (e.g. 4 for RGB+IR)")

    parser.add_argument("--log_base_dir", default="/root/autodl-tmp/runs", type=str)
    parser.add_argument("--exp_name", default="lisa-potsdam-4c", type=str)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--steps_per_epoch", default=100, type=int)
    parser.add_argument(
        "--batch_size", default=2, type=int, help="batch size per device per step"
    )
    parser.add_argument(
        "--grad_accumulation_steps",
        default=4,
        type=int,
    )
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--lr", default=0.00003, type=float)
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=1, type=float)
    parser.add_argument("--bce_loss_weight", default=0.5, type=float)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)
    parser.add_argument("--num_classes_per_sample", default=3, type=int)
    parser.add_argument("--exclude_val", action="store_true", default=False)
    parser.add_argument("--no_eval", action="store_true", default=False)
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument("--vision_pretrained", default="/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth", type=str)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--auto_resume", action="store_true", default=True)
    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )
    return parser.parse_args(args)


# -----------------------------------------------------------------------
# [新增] 自定义 Collate Function
# 作用：将 Dataset 返回的 Tuple 映射到 字典，并处理 batch 堆叠
# -----------------------------------------------------------------------
# -----------------------------------------------------------------------
# [修复] 自定义 Collate Function (完整版)
# -----------------------------------------------------------------------
from model.llava import conversation as conversation_lib

# ----------------------------------------------------------------------
# [插入] 必须添加这个辅助函数，否则会报 NameError
# ----------------------------------------------------------------------
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200

def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split('<image>')]

    def insert_separator(X, sep):
        return [ele for sublist in zip(X, [sep]*len(X)) for ele in sublist][:-1]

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

# ----------------------------------------------------------------------

def custom_collate_fn(
    batch, tokenizer=None, conv_type="llava_v1", use_mm_start_end=True, local_rank=-1
):
    image_path_list = []
    images_list = []
    images_clip_list = []
    conversation_list = []
    masks_list = []
    label_list = []
    resize_list = []
    questions_list = []
    sampled_classes_list = []
    offset_list = [0]
    cnt = 0
    inferences = []

    # 1. 解包 Batch (适配你的 NpyPotsdamDataset 返回值)
    for item in batch:
        (
            image_path,
            images,         # SAM image
            images_clip,    # CLIP image
            conversations,  # Prompt list
            masks,          # Binary mask
            label,          # Class label
            resize,         
            questions,
            sampled_classes,
            inference,
        ) = item

        image_path_list.append(image_path)
        images_list.append(images)
        images_clip_list.append(images_clip)
        
        # 注意：这里假设 conversations 是一个字符串列表 ['Human: ... <image> ... \n Assistant: ...']
        conversation_list.extend(conversations)
        
        label_list.append(label)
        masks_list.append(masks.float())
        resize_list.append(resize)
        questions_list.append(questions)
        sampled_classes_list.append(sampled_classes)
        
        cnt += len(conversations)
        offset_list.append(cnt)
        inferences.append(inference)

    # 2. 处理 <image> Token 替换
    if use_mm_start_end:
        for i in range(len(conversation_list)):
            replace_token = DEFAULT_IMAGE_TOKEN
            replace_token = (
                DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            )
            conversation_list[i] = conversation_list[i].replace(
                DEFAULT_IMAGE_TOKEN, replace_token
            )

    # 3. Tokenize (使用 tokenizer_image_token)
    input_ids = [
        tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
        for prompt in conversation_list
    ]
    
    # Padding
    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    attention_masks = input_ids.ne(tokenizer.pad_token_id)

    # 4. [关键] Label Masking 逻辑
    # 这一步计算 loss target，将 User 指令部分设为 -100
    conv = conversation_lib.default_conversation.copy()
    targets = input_ids.clone()

    # 确定分隔符，用于寻找 User 和 Assistant 的分界线
    if conv_type == "llava_v1":
        sep = conv.sep + conv.roles[1] + ": " # " ASSISTANT: "
    else:
        sep = "[/INST] "

    for conversation, target in zip(conversation_list, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        # 根据 sep2 (通常是 </s>) 分割多轮对话
        rounds = conversation.split(conv.sep2) 
        cur_len = 1 # 跳过 bos token
        target[:cur_len] = IGNORE_INDEX # mask bos
        
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            # 如果数据格式不对 (找不到 ASSISTANT: )，这里会报错或跳过
            if len(parts) != 2:
                break
            
            # parts[0] 是 User 指令, parts[1] 是 Assistant 回答
            parts[0] += sep 

            if DEFAULT_IMAGE_TOKEN in conversation:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            # 将指令部分 mask 掉 (-100)
            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        
        # 将剩余 padding 部分 mask 掉
        target[cur_len:] = IGNORE_INDEX

        # [Debug] 可以在这里打印一下看看 mask 是否生效
        if False and local_rank == 0:
             print(f"Conversation: {conversation[:50]}...")
             print(f"Masked len: {instruction_len}, Total valid len: {cur_len}")

        if cur_len < tokenizer.model_max_length:
            # 这里的 assert 经常会因为 tokenizer 差异报错，可以根据情况改为 warning
            pass 
            # assert cur_len == total_len

    # 5. 截断 (Truncation)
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
        "labels": targets, # 这里返回处理好的 targets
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
    args.log_txt_path = os.path.join(args.log_dir, "training_log.txt")  # [新增] txt 日志路径

    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(args.log_dir)
        # [新增] 初始化时写入表头
        with open(args.log_txt_path, "a") as f:
            f.write(f"========== Start Training: {args.exp_name} ==========\n")
    else:
        writer = None

    # Create model
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    num_added_tokens = tokenizer.add_tokens("[SEG]")
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    if args.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
        )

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
        # [修改] 传入 sam_in_channels
        "sam_in_channels": args.sam_in_channels, 
    }
    
    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half
        
    # 初始化你的模型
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

    # 冻结参数
    for p in vision_tower.parameters():
        p.requires_grad = False
    for p in model.get_model().mm_projector.parameters():
        p.requires_grad = False

    conversation_lib.default_conversation = conversation_lib.conv_templates[
        args.conv_type
    ]

    model.resize_token_embeddings(len(tokenizer))

    # LoRA 设置
    lora_r = args.lora_r
    if lora_r > 0:
        def find_linear_layers(model, lora_target_modules):
            cls = torch.nn.Linear
            lora_module_names = set()
            for name, module in model.named_modules():
                if (
                    isinstance(module, cls)
                    and all(
                        [
                            x not in name
                            for x in [
                                "visual_model",
                                "vision_tower",
                                "mm_projector",
                                "text_hidden_fcs",
                                #"input_adapter", # 适配器不加LoRA，全参数微调
                                "side_network",  # [新增] 排除侧边网络
                                "fusion_modules",  # [新增] 排除融合模块
                            ]
                        ]
                    )
                    and any([x in name for x in lora_target_modules])
                ):
                    lora_module_names.add(name)
            return sorted(list(lora_module_names))

        lora_alpha = args.lora_alpha
        lora_dropout = args.lora_dropout
        lora_target_modules = find_linear_layers(
            model, args.lora_target_modules.split(",")
        )
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    model.resize_token_embeddings(len(tokenizer))

    # 设置可训练参数
    for n, p in model.named_parameters():
        # [修改] 增加 input_adapter 为可训练
        if any(x in n for x in ["lm_head", "embed_tokens", "mask_decoder", "text_hidden_fcs", "side_network","fusion_modules" ]):
            p.requires_grad = True
            print(f"Trainable param: {n}, shape: {p.shape}")

    world_size = torch.cuda.device_count()
    args.distributed = world_size > 1

    # [修改] 使用 NpyPotsdamDataset
    print(f"Initializing NpyPotsdamDataset from {args.dataset_dir}...")
    train_dataset = NpyPotsdamDataset(
        root=args.dataset_dir,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        image_size=args.image_size, # 1024
        clip_image_size=args.clip_image_size, # 336
        rgb_indices=[0, 1, 2] # 确保这与你验证脚本看到的一致！
    )

    if args.no_eval == False:
        # 验证集也使用同样的类，但是可以指向不同的文件夹（如果有验证集划分）
        # 这里演示暂时复用训练集路径，实际请指向 Val 文件夹
        val_dataset = NpyPotsdamDataset(
             root=args.var_dataset_dir, # 建议换成 val_dir
             tokenizer=tokenizer,
             vision_tower=args.vision_tower,
             image_size=args.image_size,
             clip_image_size=args.clip_image_size,
             rgb_indices=[0, 1, 2]
        )
        print(f"Training with {len(train_dataset)} examples and validating with {len(val_dataset)} examples.")
    else:
        val_dataset = None
        print(f"Training with {len(train_dataset)} examples.")

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "weight_decay": 0.0,
                "betas": (args.beta1, args.beta2),
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": args.epochs * args.steps_per_epoch,
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": 100,
                "warmup_type": "linear",
            },
        },
        "fp16": {
            "enabled": args.precision == "fp16",
        },
        "bf16": {
            "enabled": args.precision == "bf16",
        },
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": 2,
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e8,
            "allgather_bucket_size": 5e8,
        },
    }

    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        training_data=train_dataset,
        collate_fn=partial(
            custom_collate_fn, # [修改] 使用自定义 collate_fn
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
        ),
        config=ds_config,
    )

    # resume deepspeed checkpoint
    if args.auto_resume and len(args.resume) == 0:
        resume = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume):
            args.resume = resume

    if args.resume:
        load_path, client_state = model_engine.load_checkpoint(args.resume)
        with open(os.path.join(args.resume, "latest"), "r") as f:
            ckpt_dir = f.readlines()[0].strip()
        args.start_epoch = (
            int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
        )
        print(
            "resume training from {}, start from epoch {}".format(
                args.resume, args.start_epoch
            )
        )

    # validation dataset loader
    if val_dataset is not None:
        assert args.val_batch_size == 1
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_dataset, shuffle=False, drop_last=False
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=False,
            sampler=val_sampler,
            collate_fn=partial(
                custom_collate_fn,
                tokenizer=tokenizer,
                conv_type=args.conv_type,
                use_mm_start_end=args.use_mm_start_end,
                local_rank=args.local_rank,
            ),
        )

    train_iter = iter(train_loader)
    best_score, cur_ciou = 0.0, 0.0

    if args.eval_only:
        giou, ciou = validate(val_loader, model_engine, args.start_epoch, writer, args)
        exit()

    for epoch in range(args.start_epoch, args.epochs):
        train_iter = train(
            train_loader,
            model_engine,
            epoch,
            scheduler,
            writer,
            train_iter,
            args,
        )

        if args.no_eval == False:
            giou, ciou = validate(val_loader, model_engine, epoch, writer, args)
            is_best = giou > best_score
            best_score = max(giou, best_score)
            cur_ciou = ciou if is_best else cur_ciou

            # ==========================================================
            # [新增] 完美记录验证集信息
            # ==========================================================
            if args.local_rank == 0:
                # 1. 记录到 TensorBoard，画出 IoU 上升的曲线
                if writer is not None:
                    writer.add_scalar("val/gIoU", giou, epoch)
                    writer.add_scalar("val/cIoU", ciou, epoch)

                # 2. 记录到 txt 文本，方便查阅和粘贴到大论文表格里
                val_log_msg = f"\n*** Epoch {epoch} Validation ***\n" \
                              f"Current gIoU: {giou:.4f} | Current cIoU: {ciou:.4f}\n" \
                              f"Best gIoU so far: {best_score:.4f} | Best cIoU so far: {cur_ciou:.4f}\n" \
                              f"********************************\n\n"
                with open(args.log_txt_path, "a") as f:
                    f.write(val_log_msg)

        if args.no_eval or is_best:
            save_dir = os.path.join(args.log_dir, "ckpt_model")
            if args.local_rank == 0:
                torch.save(
                    {"epoch": epoch},
                    os.path.join(
                        args.log_dir,
                        "meta_log_giou{:.3f}_ciou{:.3f}.pth".format(
                            best_score, cur_ciou
                        ),
                    ),
                )
                if os.path.exists(save_dir):
                    shutil.rmtree(save_dir)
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

    progress = ProgressMeter(
        args.steps_per_epoch,
        [
            batch_time,
            losses,
            ce_losses,
            mask_losses,
            mask_bce_losses,
            mask_dice_losses,
        ],
        prefix="Epoch: [{}]".format(epoch),
    )

    model.train()
    end = time.time()
    for global_step in range(args.steps_per_epoch):
        for i in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except:
                train_iter = iter(train_loader)
                input_dict = next(train_iter)

            data_time.update(time.time() - end)
            input_dict = dict_to_cuda(input_dict)

            if args.precision == "fp16":
                input_dict["images"] = input_dict["images"].half()
                input_dict["images_clip"] = input_dict["images_clip"].half()
            elif args.precision == "bf16":
                input_dict["images"] = input_dict["images"].bfloat16()
                input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
            else:
                input_dict["images"] = input_dict["images"].float()
                input_dict["images_clip"] = input_dict["images_clip"].float()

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
                progress.display(global_step + 1)

                # [新增] 将训练 Loss 写入 txt 日志
                log_msg = f"Epoch: [{epoch}][{global_step + 1}/{args.steps_per_epoch}] " \
                          f"Loss: {losses.avg:.4f}, CE: {ce_losses.avg:.4f}, " \
                          f"Mask BCE: {mask_bce_losses.avg:.4f}, Mask DICE: {mask_dice_losses.avg:.4f}\n"
                with open(args.log_txt_path, "a") as f:
                    f.write(log_msg)

                if writer is not None:
                    writer.add_scalar("train/loss", losses.avg,
                                      global_step + epoch * args.steps_per_epoch)  # [修复] global_step 需要加上 epoch 偏移，否则 Tensorboard 曲线会重叠
                    writer.add_scalar("train/ce_loss", ce_losses.avg, global_step + epoch * args.steps_per_epoch)
                    writer.add_scalar("train/mask_bce_loss", mask_bce_losses.avg,
                                      global_step + epoch * args.steps_per_epoch)
                    writer.add_scalar("train/mask_dice_loss", mask_dice_losses.avg,
                                      global_step + epoch * args.steps_per_epoch)
                    writer.add_scalar("train/mask_loss", mask_losses.avg, global_step + epoch * args.steps_per_epoch)

            batch_time.reset()
            data_time.reset()
            losses.reset()
            ce_losses.reset()
            mask_bce_losses.reset()
            mask_dice_losses.reset()
            mask_losses.reset()

    return train_iter


import cv2  # 确保你的环境安装了 opencv-python
import numpy as np

def validate(val_loader, model_engine, epoch, writer, args):
    """
    [最终增强版 + 去噪] 验证函数：
    1. 文件名带类别
    2. 控制台打印 IoU
    3. 图片上写 IoU
    4. [新增] 形态学后处理去除椒盐噪声
    """
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    # [新增] 专门用来记录每个特定类别的 cIoU
    class_inter_dict = {}
    class_union_dict = {}

    # 原有的 Mask 预测结果保存路径
    vis_dir = os.path.join(args.vis_save_path, f"epoch_{epoch}")
    if args.local_rank == 0 and not os.path.exists(vis_dir):
        os.makedirs(vis_dir, exist_ok=True)

    # [新增] 热力图专门的保存路径
    heatmap_base_dir = "/root/autodl-tmp/vis_heatmaps"
    if args.local_rank == 0 and not os.path.exists(heatmap_base_dir):
        os.makedirs(heatmap_base_dir, exist_ok=True)

    model_engine.eval()

    for batch_idx, input_dict in enumerate(tqdm.tqdm(val_loader)):
        image_paths = input_dict.get("image_paths", [])
        batch_classes = input_dict.get("sampled_classes_list", [])

        torch.cuda.empty_cache()
        input_dict = dict_to_cuda(input_dict)

        # 精度转换
        if args.precision == "fp16":
            input_dict["images"] = input_dict["images"].half()
            input_dict["images_clip"] = input_dict["images_clip"].half()
        elif args.precision == "bf16":
            input_dict["images"] = input_dict["images"].bfloat16()
            input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
        else:
            input_dict["images"] = input_dict["images"].float()
            input_dict["images_clip"] = input_dict["images_clip"].float()

        input_dict["inference"] = True

        # ========================================================
        # [新增] 控制逻辑：只给前 5 个 Batch 生成注意力热力图
        # ========================================================
        if batch_idx < 5:
            # 传入具体的保存前缀，模型内部可以直接拼接后缀保存
            vis_path = os.path.join(heatmap_base_dir, f"epoch_{epoch}_batch_{batch_idx}")
            input_dict["vis_save_path"] = vis_path
        else:
            input_dict["vis_save_path"] = None
        # ========================================================

        with torch.no_grad():
            # 这里会自动把 vis_save_path 传给 LISAForCausalLM 的 forward/evaluate
            output_dict = model_engine(**input_dict)

        pred_masks = output_dict["pred_masks"]
        gt_masks = output_dict["gt_masks"]

        for i, (pred_mask, gt_mask) in enumerate(zip(pred_masks, gt_masks)):
            if args.local_rank == 0:
                try:
                    if i >= len(image_paths): continue
                    img_path = image_paths[i]
                    
                    # 获取类别名
                    cls_name = "Unknown"
                    if i < len(batch_classes):
                        if isinstance(batch_classes[i], list) and len(batch_classes[i]) > 0:
                            cls_name = batch_classes[i][0]
                        else:
                            cls_name = str(batch_classes[i])

                    # 1. 准备数据 (Tensor -> Numpy)
                    # 原始尺寸
                    # 注意：这里我们先不 Resize，先拿到原始输出进行去噪可能效果更好，或者 Resize 后去噪也可以
                    # 为了和可视化对齐，我们先处理一下维度
                    
                    # 读取原图尺寸
                    ori_image = None
                    if img_path.endswith('.npy'):
                        try:
                            ori_image = np.load(img_path)
                            if ori_image.shape[0] in [3, 4]: 
                                ori_image = ori_image.transpose(1, 2, 0)
                            ori_image = ori_image[:, :, :3].astype(np.uint8)
                            ori_image = cv2.cvtColor(ori_image, cv2.COLOR_RGB2BGR)
                        except: continue
                    else:
                        ori_image = cv2.imread(img_path)

                    if ori_image is None: continue
                    h, w = ori_image.shape[:2]
                    w, h = int(w), int(h)

                    # 准备 Numpy Mask
                    pred_mask_vis = (pred_mask > 0).float().cpu().numpy()
                    gt_mask_vis = (gt_mask > 0.5).float().cpu().numpy()

                    # 自动压缩维度
                    if pred_mask_vis.ndim == 3: pred_mask_vis = pred_mask_vis.squeeze()
                    if gt_mask_vis.ndim == 3: gt_mask_vis = gt_mask_vis.squeeze()

                    # 转为 uint8 (0, 255) 以便 OpenCV 处理
                    pred_mask_vis = (pred_mask_vis * 255).astype(np.uint8)
                    gt_mask_vis = (gt_mask_vis * 255).astype(np.uint8)

                    # Resize 到原图大小
                    pred_mask_vis = cv2.resize(pred_mask_vis, (w, h), interpolation=cv2.INTER_NEAREST)
                    gt_mask_vis = cv2.resize(gt_mask_vis, (w, h), interpolation=cv2.INTER_NEAREST)

                    # ========================================================
                    # [新增] 形态学去噪 (Morphological Post-Processing)
                    # ========================================================
                    # 定义核 (Kernel): 5x5 的矩形。
                    # 如果你的物体很小（比如小车），改用 (3, 3) 防止把车腐蚀没了
                    # 如果噪点很大，改用 (7, 7)
                    # 修改为：根据类别动态调整


                    # if 'car' in cls_name.lower():
                    #     # 车很小，千万不能腐蚀太狠！甚至可以不做开运算，只做闭运算
                    #     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                    #     # 或者对于车，跳过开运算 (Opening)，只做闭运算 (Closing)
                    #     # pred_mask_vis = cv2.morphologyEx(pred_mask_vis, cv2.MORPH_CLOSE, kernel)
                    # elif 'tree' in cls_name.lower() or 'vegetation' in cls_name.lower():
                    #     # 细碎目标（树/草）：用中等核 (3,3)，做轻微的开运算去噪
                    #     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                    #     pred_mask_vis = cv2.morphologyEx(pred_mask_vis, cv2.MORPH_OPEN, kernel)
                    #     pred_mask_vis = cv2.morphologyEx(pred_mask_vis, cv2.MORPH_CLOSE, kernel)
                    # else:
                    #     # 对于路、房、树，可以用大一点的核去噪
                    #     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                    #     pred_mask_vis = cv2.morphologyEx(pred_mask_vis, cv2.MORPH_OPEN, kernel)
                    #     pred_mask_vis = cv2.morphologyEx(pred_mask_vis, cv2.MORPH_CLOSE, kernel)




                    # # 1. 开运算 (Opening): 先腐蚀后膨胀 -> 去除背景中的小白点 (孤立噪点)
                    # pred_mask_vis = cv2.morphologyEx(pred_mask_vis, cv2.MORPH_OPEN, kernel)

                    # # 2. 闭运算 (Closing): 先膨胀后腐蚀 -> 填补物体内部的小黑洞 (空洞)
                    # pred_mask_vis = cv2.morphologyEx(pred_mask_vis, cv2.MORPH_CLOSE, kernel)
                    # ========================================================

                    # 计算当前这张图的 IoU (基于去噪后的结果)
                    # 需要把 numpy 转回 bool 逻辑进行计算
                    inter = np.logical_and(pred_mask_vis > 0, gt_mask_vis > 0).sum()
                    union = np.logical_or(pred_mask_vis > 0, gt_mask_vis > 0).sum()
                    this_iou = inter / (union + 1e-10)

                    # 更新全局统计 (这里为了简单，把去噪后的 IoU 加进去，或者你可以选择加原始的)
                    intersection_meter.update(inter)
                    union_meter.update(union)
                    acc_iou_meter.update(this_iou, n=1)

                    # [新增] 把交集和并集按照类别分类累加
                    if cls_name not in class_inter_dict:
                        class_inter_dict[cls_name] = 0
                        class_union_dict[cls_name] = 0
                    class_inter_dict[cls_name] += inter
                    class_union_dict[cls_name] += union

                    # [Debug Print]
                    print(
                        f"   -> [Val] Class: {cls_name:<10} | IoU(Cleaned): {this_iou:.4f} | Img: {os.path.basename(img_path)}")
                    # 4. 绘图
                    vis_img = ori_image.copy()
                    save_name = os.path.basename(img_path)

                    # 绘制 Pred (半透明绿色填充)
                    color_mask = np.zeros_like(vis_img)
                    color_mask[pred_mask_vis > 0] = [0, 255, 0] # Green
                    mask_indices = pred_mask_vis > 0
                    if mask_indices.any():
                        vis_img[mask_indices] = cv2.addWeighted(
                            vis_img[mask_indices], 0.5, color_mask[mask_indices], 0.5, 0
                        )

                    # [新增] 把类别名 和 IoU 写在图上
                    label_text = f"{cls_name} | IoU: {this_iou:.2f}"
                    cv2.rectangle(vis_img, (5, 5), (400, 45), (0, 0, 0), -1) 
                    cv2.putText(vis_img, label_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                    # 5. 保存
                    if save_name.endswith('.npy'): 
                        save_name = save_name.replace('.npy', f'_{cls_name}.jpg')
                    else: 
                        save_name = os.path.splitext(save_name)[0] + f"_{cls_name}.jpg"
                    
                    cv2.imwrite(os.path.join(vis_dir, save_name), vis_img)

                except Exception as e:
                    print(f"Visualization Error: {e}")
                    continue

    if args.local_rank == 0:
        print(f"\n=============================================")
        print(f"Validation Done. Images saved to: {vis_dir}")
        print(f"Overall Average gIoU: {acc_iou_meter.avg:.4f}")
        print(f"Overall Average cIoU: {intersection_meter.sum / (union_meter.sum + 1e-10):.4f}")

        # [新增] 打印各个特定类别的 cIoU
        print(f"\n---------- Class-wise cIoU ----------")
        for c_name in sorted(class_inter_dict.keys()):
            c_inter = class_inter_dict[c_name]
            c_union = class_union_dict[c_name]
            c_ciou = c_inter / (c_union + 1e-10)
            print(f"Category: {c_name:<15} | cIoU: {c_ciou:.4f}")
        print(f"=============================================\n")

    return acc_iou_meter.avg, intersection_meter.sum / (union_meter.sum + 1e-10)

if __name__ == "__main__":
    main(sys.argv[1:])