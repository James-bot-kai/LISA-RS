import os
import torch
import transformers
from peft import LoraConfig, get_peft_model
import numpy as np
from PIL import Image  # 🎯 【新增】用于保存 Debug 用的单通道图像

# 导入你的 Dataset 和 模型 (确保路径和 train_ds_json.py 里一致)
from Npy4CJsonDataset import JsonPotsdamReasoningDataset
from model.LISA_4C import LISAForCausalLM
from model.llava import conversation as conversation_lib
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN
from model.llava.mm_utils import tokenizer_image_token


def main():
    # ==========================================
    # 1. 核心参数配置
    # ==========================================
    base_version = "/root/autodl-tmp/LISA/weight/LISA-7B-v1"
    vision_pretrained = "/root/autodl-tmp/LISA/weight/sam_vit_h_4b8939.pth"
    vision_tower = "/root/autodl-tmp/LISA/weight/openai/clip-vit-large-patch14-336"

    ckpt_pt_path = "/root/autodl-tmp/runs/lisa-potsdam-4c-json-v2/ckpt_model/global_step5300/pytorch_model.bin"

    val_json = "/root/autodl-tmp/data/SegImage_Output/step2_dataset_qwen_single_turn.json"
    val_base_dir = "/root/autodl-tmp/data/SegImage_Output/"

    # 🎯 目标类别
    target_class = "tree"
    # 🎯 想生成多少张该类别的热力图？
    max_images_to_generate = 5

    vis_save_dir = "/root/autodl-tmp/vis_heatmaps"
    os.makedirs(vis_save_dir, exist_ok=True)

    # ==========================================
    # 2. 初始化 Tokenizer 和 模型架构
    # ==========================================
    print("=> 正在加载 Tokenizer 和模型架构...")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_version, cache_dir=None, model_max_length=512, padding_side="right", use_fast=False
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[SEG]")
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)

    model_args = {
        "train_mask_decoder": True, "out_dim": 256, "seg_token_idx": seg_token_idx,
        "vision_pretrained": vision_pretrained, "vision_tower": vision_tower,
        "use_mm_start_end": True, "sam_in_channels": 4,
    }
    model = LISAForCausalLM.from_pretrained(
        base_version, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, **model_args
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.get_model().initialize_vision_modules(model.get_model().config)
    model.get_model().initialize_lisa_modules(model.get_model().config)

    lora_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.resize_token_embeddings(len(tokenizer))

    # ==========================================
    # 3. 加载权重
    # ==========================================
    print(f"=> 正在从 {ckpt_pt_path} 加载训练权重...")
    state_dict = torch.load(ckpt_pt_path, map_location="cpu")
    if 'module' in state_dict:
        state_dict = state_dict['module']
    model.load_state_dict(state_dict, strict=False)
    model = model.cuda().bfloat16()
    model.eval()

    # ==========================================
    # 4. 加载 Dataset 并循环处理多张图片
    # ==========================================
    print("=> 正在验证集中搜索目标图片...")
    dataset = JsonPotsdamReasoningDataset(
        json_path=val_json, base_dir=val_base_dir, tokenizer=tokenizer,
        vision_tower=vision_tower, image_size=1024, clip_image_size=336, rgb_indices=[0, 1, 2]
    )

    processed_count = 0

    for i in range(len(dataset)):
        item = dataset[i]
        sampled_classes = item[8]
        conversations_raw = item[3][0]  # 原始对话文本

        # 【核心修复】：不仅图片里要有该类，而且当前的 Prompt 必须是在问这个类！
        if target_class in str(sampled_classes) and target_class.lower() in conversations_raw.lower():
            image_path = item[0]

            # 取图片文件名（去掉后缀）作为区分
            img_basename = os.path.basename(image_path).split('.')[0]
            save_prefix = os.path.join(vis_save_dir, f"demo_{target_class}_{img_basename}_idx{i}")

            print(f"\n✅ [{processed_count + 1}/{max_images_to_generate}] 成功锁定测试图片: {img_basename}")

            # 🛠️ 【核心排查】：把输入进模型的 4个通道拆开，存成图片供你肉眼检查对齐情况
            img_tensor = item[1].float().cpu()  # 形状预期为 [4, H, W]

            def norm_tensor_to_img(t):
                t = (t - t.min()) / (t.max() - t.min() + 1e-8)
                return (t.numpy() * 255).astype(np.uint8)

            try:
                # 保存前 3 个通道 (RGB)
                rgb_np = norm_tensor_to_img(img_tensor[:3])
                rgb_np = np.transpose(rgb_np, (1, 2, 0))  # 转为 H, W, C
                Image.fromarray(rgb_np).save(f"{save_prefix}_DEBUG_input_RGB.png")

                # 保存第 4 个通道 (NIR)
                nir_np = norm_tensor_to_img(img_tensor[3:4])[0]  # 取出 H, W
                Image.fromarray(nir_np, mode='L').save(f"{save_prefix}_DEBUG_input_NIR.png")
                print("   👉 调试图像已保存，请对比 _RGB.png 和 _NIR.png 检查输入是否完全重合。")
            except Exception as e:
                print(f"   ⚠️ 调试图像保存失败，可能是张量形状不匹配: {e}")

            # 准备推理数据
            images = item[1].unsqueeze(0).bfloat16().cuda()
            images_clip = item[2].unsqueeze(0).bfloat16().cuda()
            resize_list = [item[6]]
            original_size_list = [item[5].shape]

            replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
            conversations = conversations_raw.replace(DEFAULT_IMAGE_TOKEN, replace_token)
            conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
            conv = conversation_lib.default_conversation.copy()

            parts = conversations.split(conv.roles[1] + ": ")
            prompt = parts[0] + conv.roles[1] + ": "

            # 📢 【核心排查】：强制打印最终喂给模型的 Prompt，确认它在抓取正确的特征
            print(f"   💬 模型的真实 Prompt: \n   {prompt}")

            input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()

            # 执行推理
            print(f"   => 正在执行特征提取...")
            with torch.no_grad():
                output_ids, pred_masks = model.evaluate(
                    images_clip=images_clip,
                    images=images,
                    input_ids=input_ids,
                    resize_list=resize_list,
                    original_size_list=original_size_list,
                    max_new_tokens=32,
                    tokenizer=tokenizer,
                    vis_save_path=save_prefix
                )

            print(f"   👉 热力图已保存至: {save_prefix}_xxx.png")

            # 更新计数器并检查是否达到最大生成数量
            processed_count += 1
            if processed_count >= max_images_to_generate:
                print(f"\n🛑 已达到设定的最大生成数量 ({max_images_to_generate}张)，停止搜索。")
                break

    if processed_count == 0:
        print(f"❌ 没有在验证集中找到任何当前 Prompt 正在询问 '{target_class}' 的图片！")
    else:
        print(f"\n🎉 完美收工！共计生成了 {processed_count} 组 {target_class} 的热力图。")


if __name__ == "__main__":
    main()