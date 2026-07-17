import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SourceIntegrityTest(unittest.TestCase):
    def test_core_model_definitions_are_not_duplicated(self):
        tree = ast.parse((ROOT / "model" / "LISA_4C.py").read_text(encoding="utf-8"))
        names = [node.name for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        self.assertEqual(duplicates, [])

    def test_no_mssb_compatibility_ablation_disables_real_module(self):
        source = (ROOT / "model" / "LISA_4C_no_aspp.py").read_text(encoding="utf-8")
        self.assertIn("multi_scale_spectral = nn.Identity()", source)
        self.assertNotIn(".aspp =", source)

    def test_every_public_training_recipe_exposes_main(self):
        for path in sorted((ROOT / "utils" / "LISA_4C").glob("train_*.py")):
            with self.subTest(path=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                functions = {
                    node.name for node in tree.body if isinstance(node, ast.FunctionDef)
                }
                self.assertIn("main", functions)

    def test_core_models_do_not_hardcode_default_cuda_device(self):
        for name in ("LISA.py", "LISAbaseline4ch.py", "LISA_4C.py"):
            with self.subTest(path=name):
                source = (ROOT / "model" / name).read_text(encoding="utf-8")
                self.assertNotIn(".cuda()", source)


if __name__ == "__main__":
    unittest.main()
