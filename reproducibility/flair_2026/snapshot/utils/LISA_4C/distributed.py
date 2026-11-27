"""Small distributed helpers used by the research training scripts."""

from __future__ import annotations

import math

import torch.distributed as dist
from torch.utils.data import Sampler


class DistributedEvalSampler(Sampler[int]):
    """Shard evaluation data without padding or duplicating samples.

    ``torch.utils.data.DistributedSampler`` pads indices when the dataset size
    is not divisible by the world size. That behavior is useful for training,
    but it biases validation metrics by evaluating some samples twice.
    """

    def __init__(self, dataset, num_replicas: int | None = None, rank: int | None = None):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank {rank} must be in [0, {num_replicas})")

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        remaining = max(0, len(self.dataset) - self.rank)
        return math.ceil(remaining / self.num_replicas)

    def set_epoch(self, epoch: int):
        """Match the training sampler interface; evaluation order is stable."""

        del epoch
