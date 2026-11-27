"""
消融实验训练脚本：+ZGFM（全量旁路主干 + 门控融合，无 Zero-Init）

消融表对应位置：
    Variant  | SSN | SPCA | MSSB | ZGFM | Zero-Init
    +ZGFM    |  √  |  √   |  √   |  √   |    ×

与 train_spca.py 的差异（全部在模块导入期完成，main/train 逻辑 0 改动）：
    1. 把 train_spca.LISAForCausalLM 替换为 LISAForCausalLMZGFM：
       fusion_modules=GatedFusionModuleNoZeroInit（门控结构完整，但用
       Kaiming uniform 初始化代替 Zero-Init + 强负偏置）；
       SSN、SPCA、MSSB 均保持激活
    2. 默认 --exp_name 注入为 "lisa-abl-zgfm"

用法：
    deepspeed scripts/train.py --variant ablation-zgfm \\
        --train_json data/potsdam/train.json \\
        --val_json data/potsdam/val.json \\
        --dataset_base_dir data/potsdam \\
        --val_dataset_base_dir data/potsdam \\
        --epochs 200 --batch_size 2 --exp_name lisa-abl-zgfm
"""

import sys
from utils.LISA_4C import train_spca
from utils.LISA_4C._spca_eval import enhanced_validate
from model.LISA_4C_abl_zgfm import LISAForCausalLMZGFM

# ---- 运行期替换 ----
train_spca.LISAForCausalLM = LISAForCausalLMZGFM
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-abl-zgfm"]
    return argv


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    train_spca.main(_inject_default_exp_name(argv))


if __name__ == "__main__":
    main()
