import unittest
import tempfile
from pathlib import Path

try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from utils.LISA_4C.distributed import DistributedEvalSampler
    from utils.LISA_4C.checkpointing import (
        latest_model_state_path,
        resolve_model_state_path,
    )
else:
    DistributedEvalSampler = None
    latest_model_state_path = None
    resolve_model_state_path = None


@unittest.skipIf(torch is None, "PyTorch is not installed in the lightweight test environment")
class DistributedEvalSamplerTest(unittest.TestCase):
    def test_shards_cover_dataset_once_without_padding(self):
        dataset = list(range(10))
        shards = [
            list(DistributedEvalSampler(dataset, num_replicas=3, rank=rank))
            for rank in range(3)
        ]

        flattened = [index for shard in shards for index in shard]
        self.assertEqual(sorted(flattened), list(range(10)))
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual([len(shard) for shard in shards], [4, 3, 3])

    def test_rank_larger_than_dataset_has_empty_shard(self):
        sampler = DistributedEvalSampler([0, 1], num_replicas=4, rank=3)
        self.assertEqual(list(sampler), [])
        self.assertEqual(len(sampler), 0)

    def test_invalid_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            DistributedEvalSampler([0], num_replicas=2, rank=2)

    def test_checkpoint_tags_are_sorted_numerically(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in (2, 10, 9):
                tag = root / f"global_step{step}"
                tag.mkdir()
                (tag / "mp_rank_00_model_states.pt").touch()
            self.assertEqual(
                Path(latest_model_state_path(str(root))).parent.name,
                "global_step10",
            )
            (root / "latest").write_text("global_step9\n", encoding="utf-8")
            self.assertEqual(
                Path(resolve_model_state_path(str(root))).parent.name,
                "global_step9",
            )


if __name__ == "__main__":
    unittest.main()
