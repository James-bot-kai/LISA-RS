"""
消融实验训练脚本：+MSSB（旁路主干 + SPCA + 多尺度光谱块，无 ZGFM/Zero-Init）

消融表对应位置：
    Variant  | SSN | SPCA | MSSB | ZGFM | Zero-Init
    +MSSB    |  √  |  √   |  √   |  ×   |    ×

与 train_spca.py 的差异（全部在模块导入期完成，main/train 逻辑 0 改动）：
    1. 把 train_spca.LISAForCausalLM 替换为 LISAForCausalLMMSSB：
       fusion_modules=SimpleFusionModule(Kaiming)；
       spectral_attn 保持 SpectralChannelAttention，
       multi_scale_spectral 保持 MultiScaleSpectralBlock
    2. 默认 --exp_name 注入为 "lisa-abl-mssb"

用法：
    cd utils/LISA_4C
    deepspeed train_abl_mssb.py \\
        --train_json /root/autodl-tmp/.../step2_dataset_qwen_single_turn.json \\
        --val_json   /root/autodl-tmp/.../step2_dataset_qwen_single_turn.json \\
        --dataset_base_dir  /root/autodl-tmp/data/SegImage_Output_3 \\
        --val_dataset_base_dir /root/autodl-tmp/data/SegImage_Output \\
        --epochs 200 --batch_size 2 --exp_name lisa-abl-mssb
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import train_spca  # noqa: E402
from _spca_eval import enhanced_validate  # noqa: E402

from model.LISA_4C_abl_mssb import LISAForCausalLMMSSB  # noqa: E402

# ---- 运行期替换 ----
train_spca.LISAForCausalLM = LISAForCausalLMMSSB
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-abl-mssb"]
    return argv


if __name__ == "__main__":
    argv = _inject_default_exp_name(sys.argv[1:])
    train_spca.main(argv)
