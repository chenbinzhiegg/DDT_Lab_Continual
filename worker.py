"""One Isaac Sim process per training group or fixed test condition."""
import importlib
import json
import sys
import time
from pathlib import Path
from study import ROOT, STAGES, SPEED, PROBE, write_json

out, name, *groups = sys.argv[1:]
out = Path(out)
plan = json.loads((out/"plan.json").read_text())
task, mode = (name, "eval") if groups else STAGES[name]
seed = plan["seed"] + (10000 if groups else 0)
device = "cuda:0"
sys.path.insert(0, str(ROOT/"source/ddt_lab"))
from isaaclab.app import AppLauncher
launcher = AppLauncher(headless=True, device=device)

import ddt_lab
import gymnasium as gym
import torch
from isaaclab.utils.io import dump_yaml
from ddt_lab.algorithms.np3o import OnConstraintPolicyRunner, IsaacLabNP3OWrapper
from transfer import checkpoints, freeze_first, inherit, read, restore, snapshot

if Path(ddt_lab.__file__).resolve() != ROOT/"source/ddt_lab/ddt_lab/__init__.py":
    raise ImportError(ddt_lab.__file__)


def config():
    terrain = "Rough" if task == "rough" else "Flat"
    key = f"DDT-Velocity-{terrain}-D1H-v0"
    entries = gym.spec(key).kwargs
    cfg = entries["env_cfg_entry_point"]()
    from locomotion import configure_legs, configure_tracking
    configure_legs(cfg, plan.get("legs", "implicit"))
    cfg.scene.num_envs = min(64, plan["envs"]) if groups else plan["envs"]
    cfg.sim.device, cfg.seed = device, seed
    cmd = cfg.commands.base_velocity
    cmd.debug_vis = False
    cmd.rel_heading_envs = cmd.rel_standing_envs = 0.0
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
    cmd.ranges.lin_vel_x = ((PROBE[task],)*2 if groups else
                            (plan.get("command_min", 0.), SPEED[task]))
    if task == "rough":
        gen = cfg.scene.terrain.terrain_generator
        noise = next(v for v in gen.sub_terrains.values() if hasattr(v, "noise_range"))
        noise.proportion, noise.noise_range, noise.noise_step = 1., (-.025, .025), .005
        gen.sub_terrains = {"random_rough": noise}
        gen.num_rows, gen.num_cols, gen.seed = 4, 6, seed
        gen.curriculum = False
        cfg.scene.terrain.max_init_terrain_level = None
        cfg.curriculum.terrain_levels = None
    if groups:
        cfg.observations.policy.enable_corruption = False
        cfg.events.push_robot = None
        cfg.events.base_external_force_torque = None
    mod, attr = entries["np3o_cfg_entry_point"].split(":")
    rc = getattr(importlib.import_module(mod), attr)()
    if plan.get("precision"):
        configure_tracking(cfg, rc)
    if not groups and plan.get("ablation"):
        from locomotion import configure_a_ablation
        configure_a_ablation(cfg, rc, plan["ablation"])
    if name == "source" and plan.get("refine"):
        from locomotion import configure_refinement
        configure_refinement(cfg, rc)
        if plan.get("action_filter"):
            from locomotion import configure_damping
            configure_damping(cfg, rc)
    rc["runner"]["save_interval"] = plan["interval"]
    return key, cfg, rc


class Runner(OnConstraintPolicyRunner):
    def log(self, values):
        super().log(values)
        if hasattr(self, "ablation_kl") and self.ablation_kl:
            samples = self.ablation_kl
            iteration = values["it"]
            for key, value in (("first", samples[0]), ("mean", sum(samples) / len(samples)),
                               ("max", max(samples)), ("over_2_target", sum(x > 2 * self.alg.desired_kl for x in samples)/len(samples))):
                self.writer.add_scalar("Diagnostic/KL_" + key, value, iteration)
            samples.clear()

    def save(self, path, infos=None):
        target = Path(path)
        tmp = target.with_suffix(".part")
        torch.save(snapshot(self, self.elapsed + time.monotonic() - self.start_time), tmp)
        tmp.replace(target)


def train(runner, folder):
    model = runner.alg.actor_critic
    total = plan["source" if name == "source" else "steps"]
    saved = checkpoints(folder)
    runner.elapsed = 0.
    refining = name == "source" and plan.get("refine")
    if refining:
        from locomotion import refine_head
        refine_head(runner.alg)
    if plan.get("pnn"):
        from locomotion import apply_a_ablation
        from pnn import install_pnn
        inherit(model, read(out/"source"/f"model_{plan['source']}.pt"))
        apply_a_ablation(runner.alg, plan["ablation"])
        install_pnn(model, plan["pnn"], seed)
        runner.alg.optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=runner.alg.learning_rate)
    if saved:
        runner.elapsed = restore(runner, read(saved[-1]))
        print("恢复训练", saved[-1])
    elif refining:
        import hashlib
        ck = ROOT / refining["path"]
        if hashlib.sha256(ck.read_bytes()).hexdigest() != refining["sha256"]:
            raise ValueError("源策略文件已更改")
        parent = read(ck)
        inherit(model, parent)
        runner.elapsed = parent["seconds"]
        print("微调源策略", ck, parent["iteration"])
    elif mode != "scratch" and not plan.get("pnn"):
        inherit(model, read(out/"source"/f"model_{plan['source']}.pt"))
    if plan.get("action_filter"):
        from locomotion import set_filter
        set_filter(model, plan["action_filter"])
    if mode == "freeze":
        freeze_first(model)
    if plan.get("ablation"):
        from locomotion import apply_a_ablation
        if not plan.get("pnn"):
            apply_a_ablation(runner.alg, plan["ablation"])
        runner.ablation_kl = []
        adaptive_lr = runner.alg._adaptive_lr

        def record_kl(kl):
            runner.ablation_kl.append(float(kl))
            adaptive_lr(kl)

        runner.alg._adaptive_lr = record_kl
    runner.start_time = time.monotonic()
    if not saved:
        runner.save(folder/"model_0.pt")
    remaining = total - runner.current_learning_iteration
    if remaining > 0:
        runner.learn(remaining, init_at_random_ep_len=True)
        runner.writer.close()
    final = read(folder/f"model_{total}.pt")
    if final["iteration"] != total:
        raise ValueError("checkpoint iteration mismatch")
    write_json(out/(name+".json"), dict(task=task, mode="refine" if refining else mode, seconds=final["seconds"],
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               actor_trainable=sum(p.numel() for p in model.actor_teacher_backbone.parameters() if p.requires_grad),
               actor_total=sum(p.numel() for p in model.actor_teacher_backbone.parameters()),
               pnn=plan.get("pnn"),
               iterations=total, resumed=bool(saved)))


@torch.inference_mode()
def evaluate(runner, env):
    model = runner.alg.actor_critic.eval()
    base = env.unwrapped
    target = PROBE[task]
    for group in groups:
        rows = []
        files = checkpoints(out/("A_transfer" if group == "A_retained" else group))
        if not files or int(files[-1].stem.split("_")[-1]) != plan["source" if group == "source" else "steps"]:
            raise ValueError(f"检查点不完整 {group}")
        if plan.get("pnn") and group != "source":
            from pnn import TwoColumnActor, install_pnn
            if not isinstance(model.actor_teacher_backbone, TwoColumnActor):
                inherit(model, read(out/"source"/f"model_{plan['source']}.pt"))
                install_pnn(model, plan["pnn"], seed)
                model.eval()
            model.actor_teacher_backbone.select_task("source" if group == "A_retained" else "target")
        for file in files:
            ck = read(file)
            inherit(model, ck)
            obs = env.reset(seed=seed)[0]["policy"]
            alive = torch.ones(base.num_envs, dtype=torch.bool, device=device)
            err = torch.zeros(base.num_envs, device=device)
            signed = torch.zeros_like(err)
            squared = torch.zeros_like(err)
            warmup, length = (2, 10) if plan["smoke"] else (50, 250)
            for i in range(length):
                action = model.act_inference(obs)
                batch, _, term, timeout, _ = env.step(action)
                obs = batch["policy"]
                v = base.scene["robot"].data.root_lin_vel_b[:, 0]
                alive &= ~(term | timeout) & torch.isfinite(v)
                if i >= warmup:
                    err += torch.where(alive, (v-target).abs(), 0.)
                    signed += torch.where(alive, v, 0.)
                    squared += torch.where(alive, v.square(), 0.)
            err /= length-warmup
            if not torch.isfinite(action).all():
                raise FloatingPointError(file)
            row = dict(group=group, task=task, iteration=ck["iteration"], seconds=ck["seconds"],
                       speed=target, trials=base.num_envs, survival=alive.float().mean().item(),
                       mae=err[alive].mean().item() if alive.any() else None,
                       success=(alive & (err <= .20*target)).float().mean().item())
            if plan.get("ablation"):
                mean = signed / (length - warmup)
                variance = (squared / (length - warmup) - mean.square()).clamp_min(0)
                row.update(mean_speed=mean[alive].mean().item() if alive.any() else None,
                           speed_std=variance[alive].sqrt().mean().item() if alive.any() else None)
            rows.append(row)
            print(row)
        write_json(out/f"test_{task}_{group}.json", rows)


def main():
    key, cfg, rc = config()
    rc["runner"]["max_iterations"] = plan["source" if name == "source" else "steps"]
    folder = out/("probe_"+task if groups else name)
    folder.mkdir(exist_ok=True)
    cfg.log_dir = str(folder)
    print(key, name, mode, seed, ddt_lab.__file__, flush=True)
    env = gym.make(key, cfg=cfg)
    try:
        wrapped = IsaacLabNP3OWrapper(env, device=device)
        assert wrapped.num_actions == 8 and (wrapped.n_scan > 0) == (task == "rough")
        runner = Runner(wrapped, rc, log_dir=None if groups else str(folder), device=device)
        dump_yaml(str(folder/"env.yaml"), cfg)
        dump_yaml(str(folder/"np3o.yaml"), rc)
        if groups:
            evaluate(runner, env)
        else:
            train(runner, folder)
    finally:
        env.close()


try:
    main()
finally:
    launcher.app.close()
