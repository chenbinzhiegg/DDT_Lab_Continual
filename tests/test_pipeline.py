"""Execute the production runner and worker on CPU with synthetic observations.
No claim about simulator compatibility or locomotion can be made from this test.
"""
import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
import torch
from study import ROOT, write_json, SPEED, PROBE
from transfer import read


class Env:
    def __init__(self, cfg):
        n = cfg.scene.num_envs
        scan = 187 if cfg.scene.terrain.terrain_generator else 0
        self.num_envs, self.num_actions, self.num_costs = n, 8, 3
        self.n_scan = scan
        self.cfg = NS(env=NS(n_proprio=31,n_critic=40+scan,n_priv_latent=6,n_scan=scan,history_len=10))
        self.policy_obs_shape, self.critic_obs_shape = (10,31),(40+scan,)
        self.cost_k_values, self.cost_d_values_tensor = torch.ones(1,3),torch.zeros(1,1,3)
        self.max_episode_length = 1000
        self.episode_length_buf = torch.zeros(n,dtype=torch.long)
        self.scene = {"robot": NS(data=NS(root_lin_vel_b=torch.zeros(n,3)))}
        self.unwrapped = self
        self.eval_mode = False

    def reset(self,seed=None):
        self.eval_mode = seed is not None
        return {"policy":self.get_observations()}, {}

    def get_observations(self):
        return torch.randn(self.num_envs,10,31)

    def get_privileged_observations(self):
        return torch.randn(self.num_envs,*self.critic_obs_shape)

    def step(self,actions):
        done=torch.zeros(self.num_envs,dtype=torch.bool)
        if self.eval_mode:
            return {"policy":self.get_observations()},None,done,done,{}
        return self.get_observations(),self.get_privileged_observations(),torch.rand(self.num_envs),torch.zeros(self.num_envs,3),done,{}

    def close(self):
        pass


def config(rough):
    gen=NS(sub_terrains={"test":NS(noise_range=None)}) if rough else None
    return NS(scene=NS(terrain=NS(terrain_generator=gen)),sim=NS(),commands=NS(base_velocity=NS(ranges=NS())),
              observations=NS(policy=NS()),events=NS(),curriculum=NS())


class TestPipeline(unittest.TestCase):
    def test_smoke(self):
        torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])  # load optimizer modules before patch.dict
        pkg=ROOT/"source/ddt_lab/ddt_lab"
        modules={k:MagicMock() for k in ["isaaclab","isaaclab.app","isaaclab.utils","isaaclab.utils.io",
                "rsl_rl","rsl_rl.utils","torch.utils.tensorboard","gymnasium","ddt_lab","ddt_lab.algorithms.np3o","ddt_lab.managers","config"]}
        modules["ddt_lab"].__file__=str(pkg/"__init__.py")
        modules["rsl_rl"].__file__="mock"
        modules["gymnasium"].spec=lambda key:NS(kwargs=dict(env_cfg_entry_point=lambda:config("Rough" in key),np3o_cfg_entry_point="config:get"))
        modules["gymnasium"].make=lambda key,cfg:Env(cfg)
        modules["config"].get=runpy.run_path(str(pkg/"tasks/manager_based/locomotion/agents/np3o_cfg.py"))["base_np3o_runner_cfg"]
        import types
        algo=types.ModuleType("test_runner")
        algo.__path__=[str(pkg/"algorithms/np3o")]
        modules["test_runner"]=algo
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
            from test_runner import runner
            runner._console_write=lambda msg:None
            mock=modules["ddt_lab.algorithms.np3o"]
            mock.OnConstraintPolicyRunner=runner.OnConstraintPolicyRunner
            mock.IsaacLabNP3OWrapper=lambda env,device:env
            out=Path(d)
            write_json(out/"plan.json",dict(smoke=True,steps=2,interval=1,source=2,envs=8,seed=42,speed=SPEED,probe=PROBE))
            code=(ROOT/"worker.py").read_text().replace('device = "cuda:0"','device = "cpu"')
            for args in [["source"],["A_scratch"],["A_transfer"],["A_freeze"],["B_scratch"],["B_transfer"],["rough","source","B_transfer"]]:
                with patch.object(sys,"argv",["worker.py",d,*args]):
                    exec(compile(code,"worker.py","exec"),{})
            self.assertEqual(read(out/"A_transfer/model_2.pt")["iteration"],2)
            self.assertEqual(len(json.loads((out/"test_rough_B_transfer.json").read_text())),3)
