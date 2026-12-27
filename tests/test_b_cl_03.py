import unittest
import torch
from types import SimpleNamespace
from scripts.b_cl_03_train import assign_band
from scripts.b_cl_03 import PAIRS


class TestCourse(unittest.TestCase):
    def test_reset(self):
        terrain = SimpleNamespace(terrain_levels=torch.tensor([0,3,1]),
            terrain_types=torch.tensor([0,1,2]),terrain_origins=torch.arange(108).reshape(12,3,3),
            env_origins=torch.zeros((3,3),dtype=torch.long))
        env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
        for t,expected in [(2879,3),(2880,7),(5759,7),(5760,11),(11520,11)]:
            env.common_step_counter = t
            assign_band(env,[1],2880)
            self.assertEqual(terrain.terrain_levels.tolist(),[0,expected,1])
            self.assertTrue(torch.equal(terrain.env_origins[1],terrain.terrain_origins[expected,1]))
        self.assertEqual(set(PAIRS),{(s,a) for s in (42,43) for a in ("control","course")})

    def test_feedback_sum(self):
        from scripts.b_cl_03_feedback import components
        from feedback import correct
        g = torch.Generator().manual_seed(23)
        obs = torch.randn(64,32,generator=g)
        raw = torch.randn(64,8,generator=g)
        coeff = torch.rand(11,generator=g)
        expected = correct(obs,raw,coeff)[:,[3,7]].mean(1)
        torch.testing.assert_close(components(raw,obs,coeff).sum(1),expected)
