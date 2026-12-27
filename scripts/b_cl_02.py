"""Replay fixed B policies on matched terrain geometry, without training."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import preflight, write_json
from scripts.a_cl_03 import start_simulation, reset_summary

RUN = ROOT/"runs/b_cl_02/isolated"
PREV = ROOT/"runs/b_cl_01"
REPORT = ROOT/"results/b_cl_02"
SEEDS = (10201,10202,10203)
LEVELS = (100,50,0)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(s):
    name = f"bn_lr_seed{s}"
    file = PREV/name/"B_transfer/model_480.pt"
    audit = json.loads((REPORT.parent/"b_cl_01/audit.json").read_text())
    if sha(file) != audit[name]["hashes"][file.name]:
        raise ValueError(file)
    return file


def terrain_function(original, level, digest):
    def scaled(difficulty, cfg):
        meshes, origin = original(difficulty, cfg)
        for mesh in meshes:
            digest.update(mesh.vertices.tobytes())
            digest.update(mesh.faces.tobytes())
            if level != 100:
                mesh.vertices[:,2] *= level/100
        digest.update(origin.tobytes())
        return meshes, origin * [1,1,level/100]
    return scaled


def build(seed, level, digest):
    import gymnasium as gym
    import ddt_lab
    from locomotion import configure_legs, configure_tracking
    if Path(ddt_lab.__file__).resolve() != ROOT/"source/ddt_lab/ddt_lab/__init__.py":
        raise ImportError(ddt_lab.__file__)
    key = "DDT-Velocity-Rough-D1H-v0"
    entries = gym.spec(key).kwargs
    cfg = entries["env_cfg_entry_point"]()
    configure_legs(cfg, "scaled-pd")
    cfg.scene.num_envs = 64
    cfg.sim.device, cfg.seed = "cuda:0", seed
    cmd = cfg.commands.base_velocity
    cmd.debug_vis = False
    cmd.rel_heading_envs = cmd.rel_standing_envs = 0.
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.,0.)
    cmd.ranges.lin_vel_x = (.4,.4)
    gen = cfg.scene.terrain.terrain_generator
    noise = next(v for v in gen.sub_terrains.values() if hasattr(v,"noise_range"))
    noise.proportion, noise.noise_range, noise.noise_step = 1.,(-.025,.025),.005
    noise.function = terrain_function(noise.function, level, digest)
    gen.sub_terrains = {"random_rough":noise}
    gen.num_rows, gen.num_cols, gen.seed = 4,6,seed
    gen.curriculum = False
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum.terrain_levels = None
    cfg.observations.policy.enable_corruption = False
    cfg.events.push_robot = cfg.events.base_external_force_torque = None
    mod, attr = entries["np3o_cfg_entry_point"].split(":")
    rc = getattr(importlib.import_module(mod), attr)()
    configure_tracking(cfg,rc)
    rc["runner"].update(save_interval=60,max_iterations=480)
    return gym.make(key,cfg=cfg),rc


def record(env, model, seed, steps, dest):
    import numpy as np
    import torch
    base = env.unwrapped
    robot = base.scene["robot"]
    data = robot.data
    forces = base.scene["contact_forces"]
    feet = forces.find_bodies(".*_foot")[0]
    joints = robot.find_joints(".*_foot_joint")[0]
    assert len(feet) == len(joints) == 2
    obs = env.reset(seed=seed)[0]["policy"]
    reset_summary(base,obs,.4,seed,64)
    origin = base.scene.env_origins
    state = data.root_state_w.clone()
    state[:,:3] -= origin
    arrays = dict(origin=origin.cpu().numpy().copy(),state=state.cpu().numpy(),
                  joint=data.joint_pos.cpu().numpy().copy(),
                  mass=robot.root_physx_view.get_masses().cpu().numpy().copy(),
                  material=robot.root_physx_view.get_material_properties().cpu().numpy().copy())
    manager = base.termination_manager
    names = list(manager.active_terms)
    original = manager.compute
    history = []
    def capture():
        result = original()
        history.append(torch.stack([manager.get_term(n) for n in names],dim=1))
        return result
    manager.compute = capture
    traces = []
    try:
        for i in range(steps):
            command = base.command_manager.get_command("base_velocity")
            if not torch.allclose(command,command.new_tensor([.4,0,0]).expand_as(command),rtol=0,atol=1e-6):
                raise ValueError("command")
            action = model.act_inference(obs)
            batch,_,term,timeout,_ = env.step(action)
            obs = batch["policy"]
            traces.append(torch.cat([data.root_lin_vel_b[:,0:1],data.root_ang_vel_b[:,1:2],
                data.root_pos_w[:,:2],data.joint_vel[:,joints],forces.data.net_forces_w[:,feet].norm(dim=-1),
                action, (term|timeout)[:,None]],dim=1))
    finally:
        manager.compute = original
    trace = torch.stack(traces).cpu().numpy()
    causes = torch.stack(history).cpu().numpy()
    if not np.isfinite(trace).all() or not np.array_equal(causes.any(2),trace[:,:,-1].astype(bool)):
        raise ValueError("nonfinite or termination mismatch")
    np.savez_compressed(dest,**arrays,trace=trace,causes=causes,names=names)
    return trace


def simulate(seed, level, smoke, train):
    app = start_simulation()
    try:
        import torch
        from scripts.a_cl_03 import ReplayEngine
        from transfer import inherit, read
        digest = hashlib.sha256()
        env,rc = build(seed,level,digest)
        try:
            engine = ReplayEngine(env,rc,seed)
            model = engine.runner().alg.actor_critic.eval()
            folder = RUN/("smoke" if smoke else f"h{level}_{seed}")/str(train)
            folder.mkdir(parents=True,exist_ok=False)
            meta = dict(seed=seed,level=level,code=sha(Path(__file__)),terrain=digest.hexdigest())
            if meta["terrain"] == hashlib.sha256().hexdigest():
                raise ValueError("no terrain")
            with torch.inference_mode():
                for s in (train,):
                    ck = read(weights(s))
                    inherit(model,ck)
                    actor = model.actor_teacher_backbone
                    if len(actor._forward_hooks) != 1 or len(ck["action_filter"]) != 11:
                        raise ValueError("feedback")
                    dest = folder/f"{s}.npz"
                    trace = record(env,model,seed,12 if smoke else 250,dest)
                    meta[str(s)] = dict(model=sha(weights(s)),trajectory=sha(dest))
                    if level == 100 and not smoke:
                        meta[str(s)]["parity"] = parity(trace,s,seed)
            write_json(folder/"done.json",meta)
        finally:
            env.close()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


def parity(trace,s,seed):
    import numpy as np
    file = PREV/f"validation/bn_lr_seed{s}_{seed}_i480/test_rough_B_transfer.json"
    old, = json.loads(file.read_text())
    alive = ~trace[:,:,-1].astype(bool).any(0)
    v = trace[50:,alive,0].astype(float)
    mae = np.abs(v-.4).mean(0)
    now = dict(success=float((mae<=.08).sum()/64),survival=float(alive.mean()),
               mean_speed=float(v.mean()),mae=float(mae.mean()),speed_std=float(v.std(0).mean()))
    diff = {k:x-old[k] for k,x in now.items()}
    if any(abs(d) > (1/64 if k in ("success","survival") else .005) for k,d in diff.items()):
        raise ValueError((file,diff))
    return diff


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["all","smoke","cell"])
    p.add_argument("--seed",type=int,choices=SEEDS,default=10201)
    p.add_argument("--level",type=int,choices=LEVELS,default=100)
    p.add_argument("--train",type=int,choices=(42,43),default=42)
    args = p.parse_args()
    if args.mode != "all":
        simulate(args.seed,args.level,args.mode=="smoke",args.train)
        return
    preflight()
    for s in (42,43):
        weights(s)
    for label,cmd in [("smoke",["smoke"])]+[(f"h{h}_{e}",["cell","--level",str(h),"--seed",str(e)])
                                              for h in LEVELS for e in SEEDS]:
        for s in (42,43):
            done = RUN/label/str(s)/"done.json"
            if not done.exists():
                print(label,s,flush=True)
                subprocess.run([sys.executable,"-u",__file__,*cmd,"--train",str(s)],check=True,cwd=ROOT)
            # Isaac Sim shutdown can hide a worker exception even on exit status 0.
            if json.loads(done.read_text())["code"] != sha(Path(__file__)):
                raise ValueError(label)


if __name__ == "__main__":
    main()
