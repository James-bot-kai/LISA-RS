"""Single-rank atomic publication of the existing compact inference format.

This does not add optimizer or data-cursor state and is not an exact-resume
format. The previous published checkpoint remains intact if saving fails.
"""
import os
import tempfile

import torch.distributed as dist

from .checkpointing import TRAINABLE_STATE_FILENAME, save_training_checkpoint


def save_training_checkpoint_atomic(model_engine, path, client_state, mode="deepspeed"):
    if mode != "trainable":
        return save_training_checkpoint(model_engine, path, client_state, mode)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() != 1:
        raise RuntimeError("atomic compact writer is restricted to single-rank runs")
    destination = os.path.abspath(path)
    parent = os.path.dirname(destination)
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compact-stage-", dir=parent) as staging:
        save_training_checkpoint(model_engine, staging, client_state, mode)
        source = os.path.join(staging, TRAINABLE_STATE_FILENAME)
        with open(source, "rb") as handle:
            os.fsync(handle.fileno())
        os.makedirs(destination, exist_ok=True)
        os.replace(source, os.path.join(destination, TRAINABLE_STATE_FILENAME))
