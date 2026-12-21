import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from study import ROOT, plan, write_json, verify_assets, PROBE
from transfer import snapshot, inherit, restore, freeze_first, read, checkpoints
from report import build

# Load the real EGG algorithm without Omniverse. Non-recurrent batches do not call rsl_rl.
pkg = types.ModuleType("cpu_np3o")
pkg.__path__ = [str(ROOT/"source/ddt_lab/ddt_lab/algorithms/np3o")]
sys.modules[pkg.__name__] = pkg
from cpu_np3o.actor_critic import ActorCriticBarlowTwins
utils = types.ModuleType("rsl_rl.utils")
utils.split_and_pad_trajectories = None
with patch.dict(sys.modules, {"rsl_rl.utils":utils}):
    from cpu_np3o.np3o import NP3O


def make(scan):
    with contextlib.redirect_stdout(io.StringIO()):
        net = ActorCriticBarlowTwins(31, 40+scan, 10, 8, 3, num_scan=scan, num_priv_latent=6)
        alg = NP3O(net, torch.ones(1,3))
    return types.SimpleNamespace(alg=alg,current_learning_iteration=7)


def update(runner):
    a = runner.alg
    dim = a.actor_critic.num_critic_obs
    a.init_storage(8,4,[10,31],[dim],[8],[3],torch.zeros(1,1,3))
    for _ in range(4):
        with torch.no_grad():
            a.act(torch.randn(8,10,31),torch.randn(8,dim),{})
            a.process_env_step(torch.randn(8),torch.zeros(8,3),torch.zeros(8,dtype=torch.bool),{})
    a.compute_returns(torch.randn(8,dim))
    a.compute_cost_returns(torch.randn(8,dim))
    a.update()


class Test(unittest.TestCase):
    def test_transfer_and_resume(self):
        torch.manual_seed(42)
        a, b = make(0),make(187)
        update(a)
        src, dst = a.alg.actor_critic, b.alg.actor_critic
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"model_7.pt"
            torch.save(snapshot(a,3.),f)
            self.assertEqual(checkpoints(f.parent),[f])
            data=read(f)
        critic = next(dst.critic.parameters()).detach().clone()
        inherit(dst,data)
        self.assertEqual(dst.actor_teacher_backbone.obs_normalizer.count,data["count"])
        self.assertTrue(torch.equal(critic,next(dst.critic.parameters())))
        self.assertFalse(b.alg.optimizer.state)
        obs=torch.randn(8,10,31)
        self.assertTrue(torch.equal(src.eval().act_inference(obs),dst.eval().act_inference(obs)))
        dst.train()
        freeze_first(dst)
        before=dst.actor_teacher_backbone.actor[0].weight.clone()
        last=dst.actor_teacher_backbone.actor[-1].weight.detach().clone()
        update(b)
        self.assertTrue(torch.equal(before,dst.actor_teacher_backbone.actor[0].weight))
        self.assertFalse(torch.equal(last,dst.actor_teacher_backbone.actor[-1].weight))
        c=make(0)
        c.current_learning_iteration=0
        self.assertEqual(restore(c,data),3.)
        self.assertEqual(c.current_learning_iteration,7)
        self.assertTrue(c.alg.optimizer.state)
        update(c)

    def test_plan(self):
        self.assertEqual(plan("source",False),["source","eval_source"])
        self.assertEqual(plan("D",False),["source","A_scratch","A_transfer","eval_A","B_scratch","B_transfer","eval_B"])
        self.assertNotIn("A_scratch",plan("B",False))
        self.assertIn("A_freeze",plan("A",True))
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            verify_assets(Path(d))

    def test_report(self):
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            write_json(root/"plan.json",dict(smoke=True,steps=2,probe=PROBE))
            write_json(root/"source.json",dict(seconds=60))
            write_json(root/"test_fast_A_transfer.json",[dict(task="fast",group="A_transfer",iteration=2,seconds=30,mae=None,survival=0,success=0)])
            with contextlib.redirect_stdout(io.StringIO()):
                build(root)
            ET.parse(root/"curves.svg")
            self.assertIn("1.50|",(root/"summary.md").read_text())
