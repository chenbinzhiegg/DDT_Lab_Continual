import unittest
from unittest.mock import patch
from scripts import b_cl_01 as b
from study import STAGES


class BTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(STAGES[b.GROUP], ("rough", "transfer"))
        self.assertEqual(b.TASKS, ("rough", "flat"))
        self.assertEqual(len(set(b.PAIRS)), 4)
        self.assertEqual(b.HELD, (10201, 10202, 10203))
        with patch.object(b, "calibrated_source", return_value={"sha256": b.EXPECTED, "iteration": 80}):
            for seed, arm in b.PAIRS:
                cfg = b.config(seed, arm)
                self.assertEqual((cfg["steps"],cfg["interval"],cfg["envs"]), (480,60,1024))
                self.assertEqual(cfg["seed"]+10000, 10000+seed)
                self.assertEqual(cfg["ablation"],arm)
                self.assertEqual(b.config(seed,arm,True)["steps"],2)

    def test_rows(self):
        from scripts.b_cl_report import index, STEPS
        rows = [dict(train_seed=s,arm=a,task=t,eval_seed=e,iteration=i,passed=n)
                for n,(s,a) in enumerate(b.PAIRS) for t in b.TASKS
                for e in (10000+s,*b.HELD) for i in (STEPS if e==10000+s else (480,))]
        rows.extend(dict(train_seed=0,arm="source",task=t,eval_seed=e,iteration=80)
                    for t in b.TASKS for e in b.HELD)
        self.assertEqual(len(rows),102)
        self.assertEqual(index(rows),index(reversed(rows)))
        self.assertEqual(index(rows)[42,"bn_lr","flat",10201,480]["passed"],1)
        with self.assertRaises(ValueError):
            index(rows[:-1])
        with self.assertRaises(ValueError):
            index(rows+[rows[0]])
