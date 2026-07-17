"""
消融实验训练脚本：+SPCA（旁路主干 + 光谱感知通道注意力，无 MSSB/ZGFM/Zero-Init）

消融表对应位置：
    Variant  | SSN | SPCA | MSSB | ZGFM | Zero-Init
    +SPCA    |  √  |  √   |  ×   |  ×   |    ×

与 train_spca.py 的差异（全部在模块导入期完成，main/train 逻辑 0 改动）：
    1. 把 train_spca.LISAForCausalLM 替换为 LISAForCausalLMSPCA：
       旁路中 multi_scale_spectral=Identity,
       fusion_modules=SimpleFusionModule(Kaiming)；
       spectral_attn 保持 SpectralChannelAttention
    2. 默认 --exp_name 注入为 "lisa-abl-spca"

用法：
    deepspeed scripts/train.py --variant ablation-spca \\
        --train_json data/potsdam/train.json \\
        --val_json data/potsdam/val.json \\
        --dataset_base_dir data/potsdam \\
        --val_dataset_base_dir data/potsdam \\
        --epochs 200 --batch_size 2 --exp_name lisa-abl-spca
"""

import sys
from utils.LISA_4C import train_spca
from utils.LISA_4C._spca_eval import enhanced_validate
from model.LISA_4C_abl_spca import LISAForCausalLMSPCA

# ---- 运行期替换 ----
train_spca.LISAForCausalLM = LISAForCausalLMSPCA
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-abl-spca"]
    return argv


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    train_spca.main(_inject_default_exp_name(argv))


if __name__ == "__main__":
    main()
