"""
消融实验训练脚本：LISA_4C 仅在前半段（块 3,7,11,15）融合。

与 train_spca.py（k=4 全局，8 个融合点）的差异：
    仅替换模型类为 LISAForCausalLMFusionEarly，ZGFM 只插入在
    ViT-H 前 16 个块的末尾（索引 3,7,11,15），共 4 个融合点。

消融目的：验证早期层光谱融合的贡献（局部纹理 / 光谱对比度阶段）。

train/validate 逻辑 0 改动。

用法：
    cd utils/LISA_4C
    deepspeed train_spca_fusion_early.py \
        --train_json /root/autodl-tmp/.../step2_dataset_qwen_single_turn.json \
        --val_json   /root/autodl-tmp/.../step2_dataset_qwen_single_turn.json \
        --dataset_base_dir  /root/autodl-tmp/data/SegImage_Output_3 \
        --val_dataset_base_dir /root/autodl-tmp/data/SegImage_Output \
        --epochs 200 --batch_size 2
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import train_spca  # noqa: E402
from _spca_eval import enhanced_validate  # noqa: E402

from model.LISA_4C_fusion_early import LISAForCausalLMFusionEarly  # noqa: E402

train_spca.LISAForCausalLM = LISAForCausalLMFusionEarly
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-potsdam-spca-fusion-early"]
    return argv


if __name__ == "__main__":
    argv = _inject_default_exp_name(sys.argv[1:])
    train_spca.main(argv)
