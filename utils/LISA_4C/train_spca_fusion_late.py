"""
消融实验训练脚本：LISA_4C 仅在后半段（块 19,23,27,31）融合。

与 train_spca.py（k=4 全局，8 个融合点）的差异：
    仅替换模型类为 LISAForCausalLMFusionLate，ZGFM 只插入在
    ViT-H 后 16 个块（索引 19,23,27,31），共 4 个融合点。

消融目的：验证后期层光谱融合的贡献（语义概念 / 对象抽象阶段）。

train/validate 逻辑 0 改动。

用法：
    deepspeed scripts/train.py --variant fusion-late \
        --train_json data/potsdam/train.json \
        --val_json data/potsdam/val.json \
        --dataset_base_dir data/potsdam \
        --val_dataset_base_dir data/potsdam \
        --epochs 200 --batch_size 2
"""

import sys
from utils.LISA_4C import train_spca
from utils.LISA_4C._spca_eval import enhanced_validate
from model.LISA_4C_fusion_late import LISAForCausalLMFusionLate

train_spca.LISAForCausalLM = LISAForCausalLMFusionLate
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-potsdam-spca-fusion-late"]
    return argv


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    train_spca.main(_inject_default_exp_name(argv))


if __name__ == "__main__":
    main()
