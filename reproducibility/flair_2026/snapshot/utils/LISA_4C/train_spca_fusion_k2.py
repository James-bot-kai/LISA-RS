"""
消融实验训练脚本：LISA_4C 融合频率 k=2（16 个融合点）。

与 train_spca.py（k=4 基准，8 个融合点）的差异：
    仅替换模型类为 LISAForCausalLMFusionK2，SideTunedImageEncoder
    使用 fusion_freq=2，每 2 个 ViT block 插入一次 ZGFM，融合点翻倍。

train/validate 逻辑 0 改动。

用法：
    deepspeed scripts/train.py --variant fusion-k2 \
        --train_json data/potsdam/train.json \
        --val_json data/potsdam/val.json \
        --dataset_base_dir data/potsdam \
        --val_dataset_base_dir data/potsdam \
        --epochs 200 --batch_size 2
"""

import sys
from utils.LISA_4C import train_spca
from utils.LISA_4C._spca_eval import enhanced_validate
from model.LISA_4C_fusion_k2 import LISAForCausalLMFusionK2

train_spca.LISAForCausalLM = LISAForCausalLMFusionK2
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-potsdam-spca-fusion-k2"]
    return argv


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    train_spca.main(_inject_default_exp_name(argv))


if __name__ == "__main__":
    main()
