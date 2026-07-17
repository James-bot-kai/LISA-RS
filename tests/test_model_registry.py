import unittest

from scripts.train import TRAIN_VARIANTS
from utils.LISA_4C.model_registry import (
    MODEL_VARIANTS,
    get_model_variant,
    model_variant_choices,
)


class ModelRegistryTest(unittest.TestCase):
    def test_public_training_variants_have_evaluation_architectures(self):
        self.assertEqual(set(MODEL_VARIANTS), set(TRAIN_VARIANTS))

    def test_historical_aliases_resolve(self):
        self.assertEqual(get_model_variant("lisa_4c"), get_model_variant("full"))
        self.assertIn("baseline_4ch", model_variant_choices())


if __name__ == "__main__":
    unittest.main()
