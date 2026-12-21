"""Calibrate frozen D1H source feedback by cross-entropy search in Isaac Lab."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "source/ddt_lab"), str(root)]
os.environ.setdefault("DDT_MODEL_DIR", str(root.parent / "DDT_Lab_EGG/ddt_ros2_control/urdfs"))
from study import preflight, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--seed", type=int, default=742)
parser.add_argument("--rounds", type=int, default=80)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
ck = args.checkpoint.resolve()
parent = json.loads((ck.parents[1]/"plan.json").read_text())
if ck.parent.name != "source" or parent["legs"] != "scaled-pd" or parent["smoke"]:
    parser.error("Use a full scaled-pd source checkpoint.")
if args.rounds < 1:
    parser.error("--rounds must be positive")
preflight()
from isaaclab.app import AppLauncher
launcher = AppLauncher(headless=True, device="cuda:0")
import torch
from ddt_lab.algorithms.np3o import OnConstraintPolicyRunner, IsaacLabNP3OWrapper
from transfer import inherit, read
from feedback import INITIAL, SCALE, LOW, HIGH, correct
from locomotion import set_filter
from scripts.source_env import make_env


@torch.inference_mode()
def score(env, model, candidates, seed):
    base = env.unwrapped
    obs = env.reset(seed=seed)[0]["policy"]
    ids = torch.randperm(base.num_envs, device=base.device) % len(candidates)
    coeff = candidates[ids]
    alive = torch.ones_like(ids, dtype=torch.bool)
    command = base.command_manager.get_command("base_velocity")[:, 0].clone()
    error = torch.zeros_like(command)
    yaw = torch.zeros_like(command)
    robot = base.scene["robot"].data
    steps, warmup = (10, 2) if args.smoke else (250, 50)
    for i in range(steps):
        mean = model.act_inference(obs)
        batch, _, term, timeout, _ = env.step(correct(obs[:, -1], mean, coeff))
        obs = batch["policy"]
        v = robot.root_lin_vel_b[:, 0]
        alive &= ~(term | timeout) & torch.isfinite(v)
        if i >= warmup:
            error += (v - command).abs()
            yaw += robot.root_ang_vel_b[:, 2].abs()
    error /= steps - warmup
    yaw /= steps - warmup
    # Bounded tracking reward, still useful around zero speed. Penalize turning
    # and failed trials instead of letting a fall truncate the cost.
    reward = torch.exp(-error / (.035 + .12 * command)) - .1 * yaw.clamp(max=1)
    reward = torch.where(alive, reward, -1.)
    return reward[ids.argsort()].view(len(candidates), -1).mean(1)


def main():
    rounds = 2 if args.smoke else args.rounds
    pop, n = (4, 32) if args.smoke else (16, 2048)
    data = read(ck)
    assert data["iteration"] == int(ck.stem.split("_")[1])
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    label = "smoke" if args.smoke else f"r{rounds}"
    out = root/"runs"/f"calibrate_{label}_{digest[:10]}_seed{args.seed}"
    (out/"source").mkdir(parents=True)
    meta = dict(source=rounds, seed=args.seed, legs=parent["legs"], precision=parent["precision"],
                smoke=args.smoke, envs=n, population=pop, parent=str(ck.relative_to(root)),
                sha256=digest, parent_iteration=data["iteration"], parent_seconds=data["seconds"])
    write_json(out/"calibration.json", meta)
    env, rc = make_env(parent, args.seed, (0., .5), n)
    try:
        runner = OnConstraintPolicyRunner(IsaacLabNP3OWrapper(env, device="cuda:0"), rc,
                                          log_dir=None, device="cuda:0")
        model = runner.alg.actor_critic.eval()
        inherit(model, data)
        set_filter(model, None)  # candidates replace, never stack, the parent filter
        gen = torch.Generator(device="cuda:0").manual_seed(args.seed)
        center, scale, low, high = [torch.tensor(x, device="cuda:0") for x in (INITIAL, SCALE, LOW, HIGH)]
        std = scale.clone()
        start = time.monotonic()
        for i in range(rounds+1):
            if i % 10 == 0 or i == rounds:
                path = out/"source"/f"model_{i}.pt"
                # Actor-only export: the optimizer and critic do not belong to this search.
                state = dict(actor=data["actor"], count=data["count"], action_filter=center.tolist(),
                             iteration=i, seconds=data["seconds"]+time.monotonic()-start, calibration=meta)
                torch.save(state, path.with_suffix(".part"))
                path.with_suffix(".part").replace(path)
                print("SAVED", i, center.tolist(), flush=True)
            if i == rounds:
                break
            delta = torch.randn((pop//2, len(center)), generator=gen, device=center.device)*std
            candidates = (center + torch.cat((delta, -delta))).clamp(low, high)
            scores = score(env, model, candidates, args.seed+i+1)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(scores)
            elite = candidates[scores.topk(max(2, pop//4)).indices]
            center = center.lerp(elite.mean(0), .45)
            std = std.lerp(elite.std(0), .2).clamp(min=scale*.18, max=scale)
            print("ROUND", i+1, "mean", scores.mean().item(), "best", scores.max().item(), flush=True)
    finally:
        env.close()


try:
    main()
finally:
    launcher.app.close()
