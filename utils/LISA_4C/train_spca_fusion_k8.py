"""
消融实验训练脚本：LISA_4C 融合频率 k=8（4 个融合点）。

与 train_spca.py（k=4 基准，8 个融合点）的差异：
    仅替换模型类为 LISAForCausalLMFusionK8，SideTunedImageEncoder
    使用 fusion_freq=8，每 8 个 ViT block 插入一次 ZGFM，融合点减半。
    融合点（0-indexed）：7, 15, 23, 31。

train/validate 逻辑 0 改动。

用法：
    cd utils/LISA_4C
    deepspeed train_spca_fusion_k8.py \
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

from model.LISA_4C_fusion_k8 import LISAForCausalLMFusionK8  # noqa: E402

train_spca.LISAForCausalLM = LISAForCausalLMFusionK8
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-potsdam-spca-fusion-k8"]
    return argv


if __name__ == "__main__":
    argv = _inject_default_exp_name(sys.argv[1:])
    train_spca.main(argv)
