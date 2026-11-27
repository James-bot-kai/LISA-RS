"""Safe DeepSpeed checkpoint helpers.

DeepSpeed requires every distributed rank to call ``save_checkpoint``.  The
helpers centralize directory cleanup and barriers so training scripts cannot
accidentally deadlock by saving from rank zero only.
"""

from __future__ import annotations

import glob
import os
import re
import shutil

import torch
import torch.distributed as dist


_GLOBAL_STEP_RE = re.compile(r"^global_step(\d+)$")
CHECKPOINT_MODES = ("deepspeed", "trainable", "none")
TRAINABLE_STATE_FILENAME = "trainable_state.pt"


def latest_model_state_path(checkpoint_dir: str) -> str | None:
    """Return the numerically latest DeepSpeed rank-zero model state file."""

    candidates = glob.glob(
        os.path.join(checkpoint_dir, "global_step*", "mp_rank_00_model_states.pt")
    )
    if not candidates:
        return None

    def step_number(path: str) -> int:
        tag = os.path.basename(os.path.dirname(path))
        match = _GLOBAL_STEP_RE.fullmatch(tag)
        return int(match.group(1)) if match else -1

    return max(candidates, key=lambda path: (step_number(path), path))


def resolve_model_state_path(path: str) -> str:
    """Resolve a model-state file or a DeepSpeed checkpoint directory."""

    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        raise FileNotFoundError(f"checkpoint path does not exist: {path}")

    trainable_state = os.path.join(path, TRAINABLE_STATE_FILENAME)
    if os.path.isfile(trainable_state):
        return trainable_state

    latest_file = os.path.join(path, "latest")
    if os.path.isfile(latest_file):
        with open(latest_file, "r", encoding="utf-8") as handle:
            tag = os.path.basename(handle.readline().strip())
        tagged_state = os.path.join(path, tag, "mp_rank_00_model_states.pt")
        if tag and os.path.isfile(tagged_state):
            return tagged_state

    model_state = latest_model_state_path(path)
    if model_state is None:
        raise FileNotFoundError(f"no DeepSpeed model state found under: {path}")
    return model_state


def is_primary() -> bool:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    # DeepSpeed sets RANK before torch.distributed is initialized. This keeps
    # multi-node launchers from opening the same log file on every node.
    return int(os.environ.get("RANK", "0")) == 0


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def reset_directory(path: str) -> None:
    barrier()
    if is_primary() and os.path.exists(path):
        shutil.rmtree(path)
    barrier()


def save_deepspeed_checkpoint(model_engine, path: str, client_state: dict) -> None:
    """Replace one checkpoint directory; this function must run on every rank."""

    reset_directory(path)
    model_engine.save_checkpoint(path, client_state=client_state)
    barrier()


def save_trainable_checkpoint(model_engine, path: str, client_state: dict) -> None:
    """Save trainable parameters and their stateful module buffers.

    This format is intended for inference and paper artifacts. It omits the
    optimizer/scheduler state and therefore cannot resume an interrupted run.
    The canonical experiments use ZeRO-2, where trainable parameters remain
    available on rank zero. Buffers owned by trainable modules (for example,
    BatchNorm running statistics) are included because they affect evaluation
    even though they are not optimizer parameters.
    """

    reset_directory(path)
    if is_primary():
        os.makedirs(path, exist_ok=True)
        module = getattr(model_engine, "module", model_engine)
        trainable_parameters = {
            name: parameter.detach().cpu().clone()
            for name, parameter in module.named_parameters()
            if parameter.requires_grad
        }
        if not trainable_parameters:
            raise RuntimeError("cannot save a trainable-only checkpoint with no trainable tensors")

        trainable_module_names = {
            name.rpartition(".")[0] for name in trainable_parameters
        }
        trainable_buffers = {
            name: buffer.detach().cpu().clone()
            for name, buffer in module.named_buffers()
            if name.rpartition(".")[0] in trainable_module_names
        }
        state = {**trainable_parameters, **trainable_buffers}
        total_numel = sum(parameter.numel() for parameter in module.parameters())
        trainable_numel = sum(
            parameter.numel() for parameter in module.parameters() if parameter.requires_grad
        )
        torch.save(
            {
                "format": "lisa-rs-trainable-v2",
                "module": state,
                "client_state": dict(client_state),
                "parameter_counts": {
                    "total": total_numel,
                    "trainable": trainable_numel,
                    "saved_parameter_tensors": len(trainable_parameters),
                    "saved_buffer_tensors": len(trainable_buffers),
                    "saved_buffer_numel": sum(
                        buffer.numel() for buffer in trainable_buffers.values()
                    ),
                },
            },
            os.path.join(path, TRAINABLE_STATE_FILENAME),
        )
    barrier()


def save_training_checkpoint(
    model_engine,
    path: str,
    client_state: dict,
    mode: str = "deepspeed",
) -> None:
    """Dispatch checkpoint persistence according to an experiment's mode."""

    if mode == "deepspeed":
        save_deepspeed_checkpoint(model_engine, path, client_state)
    elif mode == "trainable":
        save_trainable_checkpoint(model_engine, path, client_state)
    elif mode == "none":
        barrier()
    else:
        raise ValueError(f"unsupported checkpoint mode {mode!r}; expected one of {CHECKPOINT_MODES}")
