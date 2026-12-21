import copy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from locomotion import apply_a_ablation, set_filter
from pnn import install_pnn

ROOT = Path(__file__).resolve().parents[1]


class TestPNN(unittest.TestCase):
    def test_clone_lateral_updates_and_frozen_route(self):
        package = types.ModuleType("pnn_test_actor")
        package.__path__ = [str(ROOT / "source/ddt_lab/ddt_lab/algorithms/np3o")]
        with patch.dict(sys.modules, {"pnn_test_actor": package}):
            from pnn_test_actor.actor_critic import MlpBarlowTwinsActor

        for rank in (0, 4):
            with self.subTest(rank=rank):
                model = torch.nn.Module()
                model.actor_teacher_backbone = MlpBarlowTwinsActor(
                    33, 5, 8, [16, 12], [12, 8], [24, 16], [8, 8], torch.nn.ELU())
                weights = [0.25, -0.3] + [0.] * 9
                set_filter(model, weights)
                model.eval()
                current, hist = torch.randn(16, 33), torch.randn(16, 5, 33)
                expected = model.actor_teacher_backbone(current, hist)
                source = {k: v.clone() for k, v in model.actor_teacher_backbone.state_dict().items()}
                alg = types.SimpleNamespace(actor_critic=model)
                apply_a_ablation(alg, "bn_lr")
                actor = install_pnn(model, {"rank": rank, "lateral_rank": 4}, 42).eval()
                torch.testing.assert_close(actor(current, hist), expected)
                actor.select_task("source")
                torch.testing.assert_close(actor(current, hist), expected)
                actor.select_task("target")
                self.assertFalse(any(p.requires_grad for p in actor.parent.parameters()))
                opt = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=1e-3)
                actor.train()
                loss = actor(current, hist).square().mean() + actor.barlow_twins_loss(current, hist, torch.randn(16, 3))
                opt.zero_grad()
                loss.backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for k, p in actor.named_parameters() if ".lateral.b" in k))
                if rank:
                    self.assertTrue(all(not p.requires_grad for k, p in actor.target.named_parameters()
                                        if ".base." in k))
                opt.step()
                self.assertTrue(all(torch.equal(v, actor.parent.state_dict()[k]) for k, v in source.items()))
                actor.select_task("source")
                torch.testing.assert_close(actor(current, hist), expected)
                actor.select_task("target")
                actor.eval()
                initial = actor(current, hist)
                state = copy.deepcopy(actor.state_dict())
                actor.load_state_dict(state, strict=True)
                torch.testing.assert_close(actor(current, hist), initial)
