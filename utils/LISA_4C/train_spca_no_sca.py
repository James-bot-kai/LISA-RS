"""
消融实验训练脚本：LISA_4C 去掉 SpectralChannelAttention（基于 train_spca.py 改写）。

与 train_spca.py 的差异（全部在模块导入期完成，main/train 逻辑 0 改动）：
    1. 把 train_spca.LISAForCausalLM 替换为 LISAForCausalLMNoSCA，
       即旁路 SpectralSideNetwork 中 self.spectral_attn = nn.Identity；
    2. 把 train_spca.validate 替换为 _spca_eval.enhanced_validate，
       在原有 gIoU / cIoU / 每类 cIoU 之外新增 mIoU / mAcc / mF1
       以及 mPrecision / mRecall / overall pixel accuracy；
    3. 未手动指定 --exp_name 时，自动注入默认值 "lisa-potsdam-spca-no-sca"，
       避免 log/ckpt 目录与 baseline 互相覆盖。

注意：SPCA（光谱感知通道注意力）被置为 Identity 后，train_spca.train 里
的 `spectral_attn.current_attn` 监控代码会自动跳过（hasattr 保护），无需手改。

用法（与 train_spca.py 完全一致，只是换执行文件名）：
    cd utils/LISA_4C
    deepspeed train_spca_no_sca.py \
        --train_json /root/autodl-tmp/.../step2_dataset_qwen_single_turn.json \
        --val_json   /root/autodl-tmp/.../step2_dataset_qwen_single_turn.json \
        --dataset_base_dir  /root/autodl-tmp/data/SegImage_Output_3 \
        --val_dataset_base_dir /root/autodl-tmp/data/SegImage_Output \
        --epochs 200 --batch_size 2
"""

import os
import sys

# 为了让 `import train_spca` 和 `from _spca_eval import ...`
# 都能在当前目录下解析，把本文件所在目录加到 sys.path 最前面。
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import train_spca  # noqa: E402
from _spca_eval import enhanced_validate  # noqa: E402

from model.LISA_4C_no_sca import LISAForCausalLMNoSCA  # noqa: E402


# ---- 运行期替换 ----
# train_spca.main 内部通过模块级名字 `LISAForCausalLM.from_pretrained(...)` 构建模型，
# 通过模块级名字 `validate(...)` 做验证。Python 在调用点按名字动态查表，
# 因此这里改写模块属性即可完成模型与评估函数的替换，完全不需要复制 main/train。
train_spca.LISAForCausalLM = LISAForCausalLMNoSCA
train_spca.validate = enhanced_validate


def _inject_default_exp_name(argv):
    if not any(a == "--exp_name" or a.startswith("--exp_name=") for a in argv):
        argv = list(argv) + ["--exp_name", "lisa-potsdam-spca-no-sca"]
    return argv


if __name__ == "__main__":
    argv = _inject_default_exp_name(sys.argv[1:])
    train_spca.main(argv)
