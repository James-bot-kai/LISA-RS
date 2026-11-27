from contextlib import nullcontext
from typing import List

import torch
import torch.nn as nn

from .llava.model.language_model.llava_llama import (LlavaLlamaForCausalLM,
                                                     LlavaLlamaModel)
from .segmentation_losses import dice_loss, sigmoid_ce_loss
from .segment_anything import build_sam_vit_h
from .native4_init import initialize_nir_kernel


class LisaMetaModel:
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(LisaMetaModel, self).__init__(config)

        self.config = config
        if not hasattr(self.config, "nir_kernel_init"):
            self.config.nir_kernel_init = kwargs.get("nir_kernel_init", "red")
        #用于决定是否训练mask_decoder
        if not hasattr(self.config, "train_mask_decoder"):
            self.config.train_mask_decoder = kwargs["train_mask_decoder"]
            self.config.out_dim = kwargs["out_dim"]
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
        else:
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
            # 不在 init 时扩展 4ch（加载 3ch 权重后再由训练脚本手动扩展）

    def initialize_lisa_modules(self, config):
        self.visual_model = build_sam_vit_h(self.vision_pretrained)

        # ========== naive 4ch 核心改动 ==========
        # SAM 预训练权重是3通道，需要扩展到4通道
        old_proj = self.visual_model.image_encoder.patch_embed.proj
        old_weight = old_proj.weight.data  # [768, 3, 16, 16]

        new_proj = nn.Conv2d(
            in_channels=4,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
            bias=(old_proj.bias is not None)
        )

        # 前3通道复制预训练权重
        new_proj.weight.data[:, :3, :, :] = old_weight
        # 第4通道使用显式、可记录的初始化策略，便于公平性/敏感性实验。
        initialize_nir_kernel(
            new_proj.weight[:, 3:, :, :],
            old_weight,
            config.nir_kernel_init,
        )
        if old_proj.bias is not None:
            new_proj.bias.data = old_proj.bias.data.clone()

        self.visual_model.image_encoder.patch_embed.proj = new_proj
        # ========================================

        # 先冻结视觉模型；训练脚本随后按实验配置解冻 patch embedding
        # 以及可选的前若干 SAM block。
        for param in self.visual_model.parameters():
            param.requires_grad = False

        if config.train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for param in self.visual_model.mask_decoder.parameters():
                param.requires_grad = True

        in_dim = config.hidden_size
        out_dim = config.out_dim
        text_fc = [
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim),
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_fc)])
        self.text_hidden_fcs.train()
        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True
#设置 LISA 模型
class LisaModel(LisaMetaModel, LlavaLlamaModel):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(LisaModel, self).__init__(config, **kwargs)

        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


class LISAForCausalLM(LlavaLlamaForCausalLM):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        if not hasattr(config, "train_mask_decoder"):
            #是否使用图像的开始和结束
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            #设置视觉塔
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14-336"
            )
        else:
            config.mm_vision_tower = config.vision_tower
        #提取分割索引
        self.seg_token_idx = kwargs.pop("seg_token_idx")


        #调用LLaVA进行初始化 clip视觉塔 默认的llava
        super().__init__(config)


        #创建LISA模型，主要是为了传入config
        self.model = LisaModel(config, **kwargs)

        # 在 LISAForCausalLM.__init__ 中 加入新的模块
        # sam_embed_dim = self.model.visual_model.mask_decoder.transformer_dim
        # self.rs_aca = RS_ACA(in_channels=sam_embed_dim)
        # self.rs_aca.train()
        # for p in self.rs_aca.parameters():
        #     p.requires_grad = True

        #定义语言模型的词表，隐藏状态映射到词表
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_visual_embs(self, pixel_values: torch.FloatTensor):
        image_encoder = self.model.visual_model.image_encoder
        # The native four-channel patch embedding is trainable in the fair
        # baseline. An unconditional no_grad block would silently prevent the
        # added NIR kernel (and any explicitly unfrozen SAM blocks) from ever
        # receiving gradients. Retain the low-memory inference path only when
        # autograd is disabled or the whole encoder is genuinely frozen.
        encoder_has_trainable_parameters = any(
            parameter.requires_grad for parameter in image_encoder.parameters()
        )
        track_encoder_gradients = (
            torch.is_grad_enabled() and encoder_has_trainable_parameters
        )
        context = nullcontext() if track_encoder_gradients else torch.no_grad()
        with context:
            image_embeddings_list = []
            #SAM处理每一张图片
            for i in range(pixel_values.shape[0]):
                torch.cuda.empty_cache()
                image_embeddings = image_encoder(
                    #每张图片增加batch维度
                    pixel_values[i].unsqueeze(0)
                )
                image_embeddings_list.append(image_embeddings)
            torch.cuda.empty_cache()
            image_embeddings = torch.cat(image_embeddings_list, 0)
            # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
            #检查 SAM encoder 输出是否正常
            # assert not torch.isnan(image_embeddings).any(), "SAM encoder output has NaN!"
            # assert not torch.isinf(image_embeddings).any(), "SAM encoder output has Inf!"

            # image_embeddings = self.rs_aca(image_embeddings)

            # #检查 RS_ACA 输出是否正常
            # if torch.isnan(image_embeddings).any():
            #     print("⚠️ RS_ACA output contains NaN!")
            #     print("Input stats:", image_embeddings_list[0].mean(), image_embeddings_list[0].std())
            #     raise ValueError("RS_ACA produced NaN embeddings")
            # if torch.isinf(image_embeddings).any():
            #     print("⚠️ RS_ACA output contains Inf!")
            #     raise ValueError("RS_ACA produced Inf embeddings")
            # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        return image_embeddings

    def forward(self, **kwargs):
        #如果有past_key_values，说明是transformers的generate调用，直接调用父类的forward，进行生成推理
        if "past_key_values" in kwargs:
            return super().forward(**kwargs)
        #否则的话进行自定义的model_forward，进行训练
        return self.model_forward(**kwargs)

    def model_forward(
        self,
        images: torch.FloatTensor,   #用于SAM视觉编码器
        images_clip: torch.FloatTensor,  #用于CLIP
        input_ids: torch.LongTensor,
        labels: torch.LongTensor,   #语言模型的标签
        attention_masks: torch.LongTensor,  #注意力的掩码
        offset: torch.LongTensor,   #每个样本输入的偏移量
        masks_list: List[torch.FloatTensor], # 每个样本的真实分割掩码列表
        label_list: List[torch.Tensor], # 每个样本的标签（用于后处理）
        resize_list: List[tuple],    # 每个样本调整后的尺寸（h, w）
        inference: bool = False,
        **kwargs,
    ):
        # 获取图像嵌入（通过SAM的image_encoder）
        image_embeddings = self.get_visual_embs(images)
        batch_size = image_embeddings.shape[0]
        assert batch_size == len(offset) - 1 # offset的长度应为batch_size+1

        # 创建一个mask，标记输入序列中哪些位置是分割token（从第二个token开始比较，因为第一个通常是BOS）
        seg_token_mask = input_ids[:, 1:] == self.seg_token_idx
        # 在seg_token_mask的末尾补一个0（因为输入序列长度比原始输入少1）
        seg_token_mask = torch.cat(
            [
                seg_token_mask,
                torch.zeros(
                    (seg_token_mask.shape[0], 1),
                    dtype=torch.bool,
                    device=seg_token_mask.device,
                ),
            ],
            dim=1,
        )
        # hack for IMAGE_TOKEN_INDEX (we suppose that there is only one image, and it is in the front)
        # 由于LLaVA模型会在输入序列前面添加图像token（默认255个），这里在seg_token_mask前面补255个0，这个地方可能会有问题，可能不是255
        seg_token_mask = torch.cat(
            [
                torch.zeros(
                    (seg_token_mask.shape[0], 255),
                    dtype=torch.bool,
                    device=seg_token_mask.device,
                ),
                seg_token_mask,
            ],
            dim=1,
        )

        if inference:
            n_batch = 1
            length = input_ids.shape[0]
            assert images_clip.shape[0] == 1
            images_clip_extend = images_clip.expand(length, -1, -1, -1).contiguous()

            output_hidden_states = []
            for i in range(n_batch):
                start_i, end_i = i * length, min((i + 1) * length, input_ids.shape[0])
                output_i = super().forward(
                    images=images_clip_extend[: end_i - start_i],
                    attention_mask=attention_masks[start_i:end_i],
                    input_ids=input_ids[start_i:end_i],
                    output_hidden_states=True,
                )
                output_hidden_states.append(output_i.hidden_states)
                torch.cuda.empty_cache()

            output_hidden_states_list = []
            output_hidden_states_level = torch.cat(output_hidden_states, dim=0)
            output_hidden_states_list.append(output_hidden_states_level)
            output_hidden_states = output_hidden_states_list
            output = None

        else:
            images_clip_list = []
            # 根据offset将images_clip扩展，以匹配输入序列的长度
            for i in range(len(offset) - 1):
                start_i, end_i = offset[i], offset[i + 1]
                # 将第i张图像复制 (end_i - start_i) 次，因为输入序列中这个图像被重复用于多个token
                images_clip_i = (
                    images_clip[i]
                    .unsqueeze(0)
                    .expand(end_i - start_i, -1, -1, -1)
                    .contiguous()
                )
                images_clip_list.append(images_clip_i)
            images_clip = torch.cat(images_clip_list, dim=0)
            #调用LLaVA的forword
            output = super().forward(
                images=images_clip,
                attention_mask=attention_masks,
                input_ids=input_ids,
                labels=labels,
                output_hidden_states=True,
            )
            #最后的隐藏层
            output_hidden_states = output.hidden_states

        hidden_states = []
        # 将语言模型的隐藏状态通过一个投影层（文本到分割prompt的投影）
        assert len(self.model.text_hidden_fcs) == 1
        hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states[-1]))

        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

        # 先对齐 mask 长度，通过seg_token_mask对last_hidden_state进行索引，得到所有的分割token对应的隐藏状态
        if seg_token_mask.shape[1] != last_hidden_state.shape[1]:
            diff = last_hidden_state.shape[1] - seg_token_mask.shape[1]
            if diff > 0:
                pad = torch.zeros((seg_token_mask.shape[0], diff), dtype=torch.bool, device=seg_token_mask.device)
                seg_token_mask = torch.cat([pad, seg_token_mask], dim=1)
            elif diff < 0:
                seg_token_mask = seg_token_mask[:, :last_hidden_state.shape[1]]

        pred_embeddings = last_hidden_state[seg_token_mask]
        seg_token_counts = seg_token_mask.int().sum(-1)  # [bs, ]

        seg_token_offset = seg_token_counts.cumsum(-1)
        seg_token_offset = torch.cat([seg_token_offset.new_zeros(1), seg_token_offset], dim=0)

        seg_token_offset = seg_token_offset[offset]

        pred_embeddings_ = []
        for i in range(len(seg_token_offset) - 1):
            start_i, end_i = seg_token_offset[i], seg_token_offset[i + 1]
            pred_embeddings_.append(pred_embeddings[start_i:end_i])
        pred_embeddings = pred_embeddings_

        multimask_output = False
        pred_masks = []
        for i in range(len(pred_embeddings)):
            if pred_embeddings[i].shape[0] == 0:
                pred_masks.append(
                    image_embeddings.new_zeros((1, *label_list[i].shape[-2:]))
                )
                continue
            (
                sparse_embeddings,
                dense_embeddings,
            ) = self.model.visual_model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
                text_embeds=pred_embeddings[i].unsqueeze(1),
            )
            sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
            low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                image_embeddings=image_embeddings[i].unsqueeze(0),
                image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )
            pred_mask = self.model.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[i],
                original_size=label_list[i].shape,
            )
            pred_masks.append(pred_mask[:, 0])

        model_output = output
        gt_masks = masks_list

        if inference:
            return {
                "pred_masks": pred_masks,
                "gt_masks": gt_masks,
            }

        output = model_output.logits

        ce_loss = model_output.loss
        ce_loss = ce_loss * self.ce_loss_weight
        mask_bce_loss = 0
        mask_dice_loss = 0
        num_masks = 0
        for batch_idx in range(len(pred_masks)):
            gt_mask = gt_masks[batch_idx]
            pred_mask = pred_masks[batch_idx]

            assert (
                gt_mask.shape[0] == pred_mask.shape[0]
            ), "gt_mask.shape: {}, pred_mask.shape: {}".format(
                gt_mask.shape, pred_mask.shape
            )
            mask_bce_loss += (
                sigmoid_ce_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                * gt_mask.shape[0]
            )
            mask_dice_loss += (
                dice_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                * gt_mask.shape[0]
            )
            num_masks += gt_mask.shape[0]

        mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
        mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
        mask_loss = mask_bce_loss + mask_dice_loss

        loss = ce_loss + mask_loss

        return {
            "loss": loss,
            "ce_loss": ce_loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_loss": mask_loss,
        }

    def evaluate(
            self,
            images_clip,
            images,
            input_ids,
            resize_list,
            original_size_list,
            max_new_tokens=32,
            tokenizer=None,
    ):
        with torch.no_grad():
            outputs = self.generate(
                images=images_clip,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )

            output_hidden_states = outputs.hidden_states[-1]  # shape: [B, T, D]
            output_ids = outputs.sequences  # shape: [B, T]

            # 构造 seg_token_mask，跳过第一个token（通常是 <bos>）
            seg_token_mask = output_ids[:, 1:] == self.seg_token_idx  # shape: [B, T-1]

            # pad false 到前面，使 mask 长度和 hidden state 匹配
            diff = output_hidden_states.shape[1] - seg_token_mask.shape[1]
            if diff > 0:
                seg_token_mask = torch.cat([
                    torch.zeros((seg_token_mask.shape[0], diff), dtype=torch.bool).to(seg_token_mask.device),
                    seg_token_mask
                ], dim=1)

            # projection
            hidden_states = self.model.text_hidden_fcs[0](output_hidden_states)  # shape: [B, T, D]
            last_hidden_state = hidden_states

            pred_embeddings = last_hidden_state[seg_token_mask]  # shape: [total_tokens, D]

            # 按 batch 分开每张图对应的嵌入
            seg_token_counts = seg_token_mask.int().sum(-1)  # [B,]
            seg_token_offset = seg_token_counts.cumsum(-1)
            seg_token_offset = torch.cat(
                [torch.zeros(1, dtype=torch.long).to(seg_token_offset.device), seg_token_offset], dim=0)

            pred_embeddings_ = []
            for i in range(len(seg_token_offset) - 1):
                start_i, end_i = seg_token_offset[i], seg_token_offset[i + 1]
                pred_embeddings_.append(pred_embeddings[start_i:end_i])
            pred_embeddings = pred_embeddings_

            # 获取图像嵌入
            image_embeddings = self.get_visual_embs(images)

            multimask_output = False
            pred_masks = []
            for i in range(len(pred_embeddings)):
                if pred_embeddings[i].shape[0] == 0:
                    pred_masks.append(
                        image_embeddings.new_zeros((1, *original_size_list[i]))
                    )
                    continue
                (
                    sparse_embeddings,
                    dense_embeddings,
                ) = self.model.visual_model.prompt_encoder(
                    points=None,
                    boxes=None,
                    masks=None,
                    text_embeds=pred_embeddings[i].unsqueeze(1),
                )

                sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
                low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                    image_embeddings=image_embeddings[i].unsqueeze(0),
                    image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=multimask_output,
                )
                pred_mask = self.model.visual_model.postprocess_masks(
                    low_res_masks,
                    input_size=resize_list[i],
                    original_size=original_size_list[i],
                )
                pred_masks.append(pred_mask[:, 0])

        return output_ids, pred_masks
