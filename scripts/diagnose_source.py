"""Read-only D1H source replay. Capture first failures before Isaac auto-reset."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "source/ddt_lab"), str(root)]
os.environ.setdefault("DDT_MODEL_DIR", str(root.parent / "DDT_Lab_EGG/ddt_ros2_control/urdfs"))
from study import preflight

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--iteration", type=int)
selection.add_argument("--iterations", type=int, nargs="+", help="Replay multiple saved actors under the same conditions")
parser.add_argument("--seeds", type=int, nargs="+", default=[10042, 10043, 10044])
parser.add_argument("--speed", type=float, default=0.4)
parser.add_argument("--smoothing", nargs="+", default=["0,0"],
                    help="Previous-action weights leg,wheel (negative means phase lead, diagnostic only)")
args = parser.parse_args()
pairs = [tuple(map(float, pair.split(","))) for pair in args.smoothing]
if any(len(pair) != 2 or not all(-0.5 <= x < 1 for x in pair) for pair in pairs):
    parser.error("请输入 [-0.5,1) 范围内的腿、轮平滑系数")
plan = json.loads((args.run / "plan.json").read_text())
iterations = args.iterations or [plan["source"] if args.iteration is None else args.iteration]
preflight()
from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True, device="cuda:0")
import gymnasium as gym
import torch
from locomotion import configure_legs, configure_tracking
from ddt_lab.algorithms.np3o import OnConstraintPolicyRunner, IsaacLabNP3OWrapper
from transfer import inherit, read


def make_env(seed):
    key = "DDT-Velocity-Flat-D1H-v0"
    entries = gym.spec(key).kwargs
    cfg = entries["env_cfg_entry_point"]()
    cfg.scene.num_envs, cfg.seed, cfg.sim.device = 64, seed, "cuda:0"
    # Mirror worker.config for a flat deterministic probe, including old implicit runs.
    configure_legs(cfg, plan.get("legs", "implicit"))
    cmd = cfg.commands.base_velocity
    cmd.debug_vis = False
    cmd.rel_heading_envs = cmd.rel_standing_envs = 0.
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
    cmd.ranges.lin_vel_x = (args.speed, args.speed)
    cfg.observations.policy.enable_corruption = False
    cfg.events.push_robot = cfg.events.base_external_force_torque = None
    mod, attr = entries["np3o_cfg_entry_point"].split(":")
    rc = getattr(importlib.import_module(mod), attr)()
    if plan.get("precision"):
        configure_tracking(cfg, rc)
    return gym.make(key, cfg=cfg), rc


@torch.inference_mode()
def measure(env, model, seed, iteration, leg, wheel):
    base = env.unwrapped
    data = base.scene["robot"].data
    manager = base.termination_manager
    params = manager.get_term_cfg("base_contact").params
    sensor = base.scene.sensors[params["sensor_cfg"].name]
    obs = env.reset(seed=seed)[0]["policy"]
    alive = torch.ones(base.num_envs, device=base.device, dtype=torch.bool)
    errors = torch.zeros_like(alive, dtype=torch.float)
    beta = obs.new_tensor([leg, leg, leg, wheel] * 2)
    failures = []
    heights = []
    speeds = []
    compute = manager.compute

    def capture():
        done = compute()
        hit = alive & manager.get_term("base_contact")
        forces = sensor.data.net_forces_w_history[:, :, params["sensor_cfg"].body_ids]
        peak = forces.norm(dim=-1).flatten(1).amax(1)
        tilt = torch.rad2deg(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1)))
        failures.append(torch.stack((hit.float(), data.root_pos_w[:, 2], tilt, peak), dim=1))
        return done

    manager.compute = capture
    try:
        for i in range(250):
            action = model.act_inference(obs)
            if leg or wheel:
                action = torch.lerp(action, obs[:, -1, -8:], beta)
            batch, _, term, timeout, _ = env.step(action)
            obs = batch["policy"]
            v = data.root_lin_vel_b[:, 0]
            alive &= ~(term | timeout) & torch.isfinite(v)
            if i >= 50:
                errors += torch.where(alive, (v-args.speed).abs(), 0.)
                speeds.append(v.clone())
                heights.append(data.root_pos_w[:, 2].clone())
    finally:
        manager.compute = compute
    errors /= 200
    records = torch.stack(failures)
    hits = records[records[:, :, 0].bool()][:, 1:]
    result = dict(run=args.run.name, policy_filter=plan.get("action_filter"), smoothing=[leg, wheel], iteration=iteration, seed=seed, speed=args.speed,
                  trials=base.num_envs, survivors=int(alive.sum()), contacts=len(hits),
                  success=int((alive & (errors <= 0.2*args.speed)).sum()),
                  mae=float(errors[alive].mean()) if alive.any() else None,
                  survivor_height_m=float(torch.stack(heights)[:, alive].mean()) if alive.any() else None,
                  threshold_N=params["threshold"])
    if alive.any():
        vx = torch.stack(speeds)[:, alive]
        result.update(mean_speed=vx.mean().item(), within_trial_std=vx.std(dim=0).mean().item(),
                      trial_speed_std=vx.mean(dim=0).std(unbiased=False).item(),
                      median_mae=errors[alive].median().item())
    if len(hits):
        for label, values in zip(("height_m", "tilt_deg", "peak_force_N"), hits.T):
            result[label] = [float(values.min()), float(values.quantile(.5)), float(values.max())]
    print("REPLAY", json.dumps(result, allow_nan=False), flush=True)


try:
    env, rc = make_env(args.seeds[0])
    try:
        runner = OnConstraintPolicyRunner(IsaacLabNP3OWrapper(env, device="cuda:0"), rc,
                                          log_dir=None, device="cuda:0")
        model = runner.alg.actor_critic.eval()
        for iteration in iterations:
            ck = read(args.run / "source" / f"model_{iteration}.pt")
            assert ck["iteration"] == iteration
            inherit(model, ck)
            for seed in args.seeds:
                for pair in pairs:
                    measure(env, model, seed, iteration, *pair)
    finally:
        env.close()
finally:
    launcher.app.close()
