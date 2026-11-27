"""
消融实验训练脚本：LISA_4C 仅在前半段（块 3,7,11,15）融合。

与 train_spca.py（k=4 全局，8 个融合点）的差异：
    仅替换模型类为 LISAForCausalLMFusionEarly，ZGFM 只插入在
    ViT-H 前 16 个块的末尾（索引 3,7,11,15），共 4 个融合点。

消融目的：验证早期层光谱融合的贡献（局部纹理 / 光谱对比度阶段）。

train/validate 逻辑 0 改动。

用法：
    deepspeed scripts/train.py --variant fusion-early \
        --train_json data/potsdam/train.json \
        --val_json data/potsdam/val.json \
        --dataset_base_dir data/potsdam \
        --val_dataset_base_dir data/potsdam \
        --epochs 200 --batch_size 2
"""

import sys
from utils.LISA_4C import train_spca
from utils.LISA_4C._spca_eval import enhanced_validate
from model.LISA_4C_fusion_early import LISAForCausalLMFusionEarly

train_spca.LISAForCausalLM = LISAForCausalLMFusionEarly
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-potsdam-spca-fusion-early"]
    return argv


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    train_spca.main(_inject_default_exp_name(argv))


if __name__ == "__main__":
    main()
