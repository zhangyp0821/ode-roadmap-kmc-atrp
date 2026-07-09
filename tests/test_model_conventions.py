import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "exact_ssa": ROOT / "src" / "exact_ssa_atrp.py",
    "standard": ROOT / "src" / "standard_atrp.py",
    "arget": ROOT / "src" / "arget_atrp.py",
    "cldt": ROOT / "src" / "cldt_atrp.py",
}


def assigned_number(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError(f"{name} was not assigned at module level")


class ModelConventionTests(unittest.TestCase):
    def test_rate_coefficient_and_event_factor_match_manuscript(self):
        for model, path in SOURCES.items():
            with self.subTest(model=model):
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source)
                self.assertEqual(assigned_number(tree, "kt"), 2e8)
                self.assertEqual(
                    assigned_number(tree, "TERMINATION_EVENT_FACTOR"), 0.5
                )

    def test_each_model_uses_factor_in_ode_and_hybrid_kernel(self):
        expected_fragments = {
            "exact_ssa": [
                "TERMINATION_EVENT_FACTOR * kt * inv_vol_NA",
                "float(n_radicals) * float(n_radicals - 1)",
            ],
            "standard": [
                "TERMINATION_EVENT_FACTOR * kt * (R ** 2)",
                "TERMINATION_EVENT_FACTOR * kt * inv_vol_NA",
            ],
            "arget": [
                "TERMINATION_EVENT_FACTOR * kt * (R ** 2)",
                "TERMINATION_EVENT_FACTOR * kt * scale_to_molar",
            ],
            "cldt": [
                "TERMINATION_EVENT_FACTOR * kt_eff * (R ** 2)",
                "TERMINATION_EVENT_FACTOR * kt_1_1 * inv_vol_NA",
            ],
        }
        for model, path in SOURCES.items():
            source = path.read_text(encoding="utf-8")
            for fragment in expected_fragments[model]:
                with self.subTest(model=model, fragment=fragment):
                    self.assertIn(fragment, source)

    def test_all_scripts_have_reproducible_default_seed(self):
        for model, path in SOURCES.items():
            with self.subTest(model=model):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                self.assertEqual(assigned_number(tree, "RANDOM_SEED"), 20260709)

    def test_standard_and_exact_benchmarks_use_same_volume(self):
        values = []
        for model in ["exact_ssa", "standard"]:
            tree = ast.parse(SOURCES[model].read_text(encoding="utf-8"))
            values.append(assigned_number(tree, "volume"))
        self.assertEqual(values, [5e-16, 5e-16])


if __name__ == "__main__":
    unittest.main()
