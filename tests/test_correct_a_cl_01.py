import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_a_cl_01 import build_forgetting


class CorrectForgettingTest(unittest.TestCase):
    def rows(self):
        rows = []
        for train_seed in (42, 43):
            for protocol, eval_seed in (("standard", 10000 + train_seed),
                                        ("heldout", 10201), ("heldout", 10202), ("heldout", 10203)):
                for method in ("transfer", "pnn_r4"):
                    for group, task, iteration in (("source", "flat", 80), ("source", "fast", 80),
                                                   ("A_transfer", "flat", 480), ("A_transfer", "fast", 480),
                                                   ("A_retained", "flat", 480)):
                        value = (int(eval_seed) + (1000 if method == "pnn_r4" else 0) +
                                 (100 if group == "A_retained" else 0) + (10 if task == "fast" else 0))
                        rows.append(dict(train_seed=train_seed, method=method, protocol=protocol,
                                         eval_seed=eval_seed, group=group, task=task, iteration=iteration,
                                         success=value, survival=value))
        return rows

    def test_shuffled_methods_are_not_mixed(self):
        rows = self.rows()
        result = build_forgetting(list(reversed(rows)))
        self.assertEqual(len(result), 16)
        pnn = next(r for r in result if r["train_seed"] == 42 and r["method"] == "pnn_r4"
                   and r["protocol"] == "standard")
        self.assertEqual(pnn["L_source_low"], 11042)
        self.assertEqual(pnn["O_old_task"], 11142)
        self.assertEqual(pnn["H_fast"], 11052)
        self.assertEqual(pnn["new_column_low"], 11042)
        transfer = next(r for r in result if r["train_seed"] == 42 and r["method"] == "transfer"
                        and r["protocol"] == "standard")
        self.assertNotEqual(pnn["new_column_low"], transfer["new_column_low"])

    def test_duplicate_rejected(self):
        rows = self.rows()
        with self.assertRaisesRegex(AssertionError, "Duplicate"):
            build_forgetting(rows + [rows[0]])

    def test_missing_rejected(self):
        rows = self.rows()
        with self.assertRaisesRegex(AssertionError, "Missing"):
            build_forgetting(rows[1:])


if __name__ == "__main__":
    unittest.main()
