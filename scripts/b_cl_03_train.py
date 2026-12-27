"""Continuous B-CL-03 training. Change terrain bands only on episode reset."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from study import write_json


def band_at(step, period):
    return min(2, step // period)


def assign_band(env, env_ids, period):
    terrain = env.scene.terrain
    band = band_at(env.common_step_counter,period)
    levels = terrain.terrain_levels[env_ids] % 4 + 4*band
    terrain.terrain_levels[env_ids] = levels
    terrain.env_origins[env_ids] = terrain.terrain_origins[levels,terrain.terrain_types[env_ids]]
    return band


def scaled_tile(difficulty, cfg):
    import numpy as np
    band = min(2,int(difficulty*3))
    meshes,origin = original(difficulty,cfg)
    counts[band] += 1
    scale = plan["heights"][band]
    for m in meshes:
        digest.update(m.vertices.tobytes())
        digest.update(m.faces.tobytes())
        m.vertices[:,2] *= scale
    return meshes,origin*np.array([1,1,scale])


def train(out):
    import gymnasium as gym
    import ddt_lab
    import torch
    from isaaclab.managers import CurriculumTermCfg
    from isaaclab.utils.io import dump_yaml
    from ddt_lab.algorithms.np3o import OnConstraintPolicyRunner, IsaacLabNP3OWrapper
    from locomotion import configure_legs, configure_tracking, configure_a_ablation, apply_a_ablation
    from transfer import read, inherit, snapshot
    if Path(ddt_lab.__file__).resolve()!=ROOT/"source/ddt_lab/ddt_lab/__init__.py":
        raise ImportError(ddt_lab.__file__)
    global original
    folder = out/"B_transfer"
    folder.mkdir()
    key = "DDT-Velocity-Rough-D1H-v0"
    entries = gym.spec(key).kwargs
    cfg = entries["env_cfg_entry_point"]()
    configure_legs(cfg,"scaled-pd")
    cfg.scene.num_envs = plan["envs"]
    cfg.sim.device,cfg.seed = "cuda:0",plan["seed"]
    cmd = cfg.commands.base_velocity
    cmd.debug_vis = False
    cmd.rel_heading_envs = cmd.rel_standing_envs = 0.
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.,0.)
    cmd.ranges.lin_vel_x = (0.,.5)
    gen = cfg.scene.terrain.terrain_generator
    noise = next(v for v in gen.sub_terrains.values() if hasattr(v,"noise_range"))
    noise.proportion,noise.noise_range,noise.noise_step = 1.,(-.025,.025),.005
    original = noise.function
    noise.function = scaled_tile
    gen.sub_terrains = {"random_rough":noise}
    gen.num_rows,gen.num_cols,gen.seed = 12,6,cfg.seed
    gen.curriculum,gen.difficulty_range = True,(0.,1.)
    cfg.scene.terrain.max_init_terrain_level = 3
    cfg.curriculum.terrain_levels = CurriculumTermCfg(func=assign_band,
        params={"period":24 if plan["smoke"] else 120*24})
    if plan["smoke"]:
        cfg.episode_length_s = .24
    mod,attr = entries["np3o_cfg_entry_point"].split(":")
    rc = getattr(importlib.import_module(mod),attr)()
    configure_tracking(cfg,rc)
    configure_a_ablation(cfg,rc,"bn_lr")
    rc["runner"].update(save_interval=plan["interval"],max_iterations=plan["steps"])
    assert rc["runner"]["num_steps_per_env"]==24
    cfg.log_dir = str(folder)
    env = gym.make(key,cfg=cfg)
    stages = []

    class Runner(OnConstraintPolicyRunner):
        def log(self,values):
            super().log(values)
            levels = env.unwrapped.scene.terrain.terrain_levels
            stages.append(torch.bincount(levels//4,minlength=3).tolist())

        def save(self,path,infos=None):
            target = Path(path)
            tmp = target.with_suffix(".part")
            torch.save(snapshot(self,time.monotonic()-self.started),tmp)
            tmp.replace(target)
            write_json(out/"bands.json",stages)

    try:
        wrapped = IsaacLabNP3OWrapper(env,device="cuda:0")
        assert wrapped.n_scan>0 and wrapped.num_actions==8 and counts==[24]*3
        runner = Runner(wrapped,rc,log_dir=str(folder),device="cuda:0")
        dump_yaml(str(folder/"env.yaml"),cfg)
        dump_yaml(str(folder/"np3o.yaml"),rc)
        inherit(runner.alg.actor_critic,read(out/"source/model_80.pt"))
        apply_a_ablation(runner.alg,"bn_lr")
        runner.started = time.monotonic()
        runner.save(folder/"model_0.pt")
        runner.learn(plan["steps"],init_at_random_ep_len=True)
        runner.writer.close()
        final = read(folder/f"model_{plan['steps']}.pt")
        if len(stages)!=plan["steps"] or stages[-1][-1]!=plan["envs"]:
            raise ValueError(stages[-3:])
        write_json(out/"bands.json",stages)
        write_json(out/"B_transfer.json",dict(terrain=digest.hexdigest(),tiles=counts,
                   iterations=final["iteration"],seconds=final["seconds"]))
    finally:
        env.close()


if __name__=="__main__":
    out = Path(sys.argv[1])
    plan = json.loads((out/"plan.json").read_text())
    digest,counts = hashlib.sha256(),[0,0,0]
    sys.path.insert(0,str(ROOT/"source/ddt_lab"))
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True,device="cuda:0")
    try:
        train(out)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()
