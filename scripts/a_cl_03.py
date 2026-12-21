"""A-CL-03b deterministic trajectory replay and offline analysis."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import write_json

VERSION = "a-cl-03b-v1"
NUM_ENVS = 64
STEPS = 250
WARMUP = 50
EVAL_SEED = 10201
FLAT_SPEED = 0.4
SCAN_SPEEDS = (0.3, 0.5, 0.2, 0.8, 1.5)
CHECKPOINTS = (360, 420, 480)
FIRST_BATCH_SECONDS = 15 * 60
SUMMARY_FILES = ("metrics.csv", "episodes.csv", "parity.csv", "trajectory_index.csv", "manifest.json")
ACTION_FIELDS = [f"action_{i}" for i in range(8)]
TRAJECTORY_FIELDS = [
    "step", "env_id", *ACTION_FIELDS, "forward_speed", "angular_velocity_z",
    "command_x", "command_y", "command_z", "term", "timeout", "first_done",
    "episode_active", "valid", "scored", "post_reset", "reset_after",
    "first_term_reason",
]
EPISODE_FIELDS = [
    "cell_id", "phase", "group", "method", "route", "train_seed", "test_seed",
    "iteration", "speed", "env_id", "alive", "success", "survivor_over_threshold",
    "failure_class", "first_term_step", "first_term_reason", "term", "timeout",
    "warmup_failure", "scored_steps", "b", "mae", "mean_speed", "sigma", "rmse",
    "rmse_squared", "identity_error", "min_speed", "max_speed", "trajectory_file",
    "representative", "anomalous",
]
METRIC_FIELDS = [
    "cell_id", "phase", "group", "method", "route", "train_seed", "test_seed",
    "iteration", "speed", "trials", "survivors", "successes", "survivor_over_threshold",
    "not_alive", "failed", "survival", "success", "mae", "mean_speed", "speed_std",
    "bias", "rmse", "timeouts", "warmup_failures", "reason_counts",
    "survivor_abs_bias_median", "survivor_abs_bias_q1", "survivor_abs_bias_q3",
    "survivor_sigma_median", "survivor_sigma_q1", "survivor_sigma_q3",
    "survivor_sigma2_sum", "survivor_rmse2_sum", "survivor_sigma2_over_rmse2",
    "over_abs_bias_median", "over_abs_bias_q1", "over_abs_bias_q3",
    "over_sigma_median", "over_sigma_q1", "over_sigma_q3",
    "over_sigma2_sum", "over_rmse2_sum", "over_sigma2_over_rmse2",
    "max_identity_error", "wall_seconds",
]
PARITY_FIELDS = [
    "cell_id", "checked", "passed", "history_path", "history_group", "history_iteration",
    "survivors", "history_survivors", "survivor_diff", "successes", "history_successes",
    "success_diff", "mae", "history_mae", "mae_diff", "mean_speed",
    "history_mean_speed", "mean_speed_diff", "speed_std", "history_speed_std",
    "speed_std_diff", "reasons",
]
INDEX_FIELDS = [
    "cell_id", "category", "env_id", "failure_class", "first_term_step",
    "first_term_reason", "mae", "b", "sigma", "rmse", "trajectory_file",
]


@dataclass(frozen=True)
class Cell:
    cell_id: str
    phase: str
    group: str
    method: str
    route: str
    train_seed: int
    speed: float
    iteration: int | None
    model: Path
    plan: Path
    history: Path | None = None
    history_group: str | None = None
    test_seed: int = EVAL_SEED

    def as_dict(self):
        return {
            "cell_id": self.cell_id,
            "phase": self.phase,
            "group": self.group,
            "method": self.method,
            "route": self.route,
            "train_seed": self.train_seed,
            "speed": self.speed,
            "iteration": self.iteration,
            "model": display_path(self.model),
            "plan": display_path(self.plan),
            "history": display_path(self.history) if self.history else None,
            "history_group": self.history_group,
            "test_seed": self.test_seed,
        }


def display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_dir(train_seed, method):
    suffix = "_pnn_r4_l4" if method == "pnn" else ""
    return ROOT / "runs" / f"a_bn_lr_480_60_seed{train_seed}{suffix}_min0.5"


def validation_dir(train_seed, method):
    return run_dir(train_seed, method).with_name(
        run_dir(train_seed, method).name + "_validation10201_360-420-480"
    )


def transfer_cell(train_seed, method, iteration, speed=FLAT_SPEED, phase="flat",
                  retained=False, parity=False):
    folder = run_dir(train_seed, method)
    group = "A_retained" if retained else "A_transfer"
    route = "source" if retained else "target"
    label = "retained" if retained else method
    history = None
    history_group = None
    if parity:
        history = validation_dir(train_seed, method) / f"test_flat_{group}.json"
        history_group = group
    speed_label = f"{speed:g}"
    return Cell(
        cell_id=f"{phase}_seed{train_seed}_{label}_i{iteration}" + (f"_v{speed_label}" if phase == "scan" else ""),
        phase=phase,
        group=group,
        method=method,
        route=route,
        train_seed=train_seed,
        speed=speed,
        iteration=iteration,
        model=folder / "A_transfer" / f"model_{iteration}.pt",
        plan=folder / "plan.json",
        history=history,
        history_group=history_group,
    )


def source_cell(speed=FLAT_SPEED, phase="flat", parity=False):
    folder = run_dir(43, "plain")
    history = validation_dir(43, "plain") / "test_flat_source.json" if parity else None
    speed_label = f"{speed:g}"
    return Cell(
        cell_id=f"{phase}_source_s80" + (f"_v{speed_label}" if phase == "scan" else ""),
        phase=phase,
        group="source",
        method="plain",
        route="source",
        train_seed=43,
        speed=speed,
        iteration=80,
        model=folder / "source" / "model_80.pt",
        plan=folder / "plan.json",
        history=history,
        history_group="source" if parity else None,
    )


def flat_cells():
    parity = [
        source_cell(parity=True),
        transfer_cell(43, "plain", 480, parity=True),
        transfer_cell(43, "pnn", 480, parity=True),
    ]
    cells = list(parity)
    seen = {cell.cell_id for cell in cells}
    for train_seed in (42, 43):
        for method in ("plain", "pnn"):
            for iteration in CHECKPOINTS:
                cell = transfer_cell(train_seed, method, iteration)
                if cell.cell_id not in seen:
                    cells.append(cell)
                    seen.add(cell.cell_id)
    for train_seed in (42, 43):
        cell = transfer_cell(train_seed, "pnn", 480, retained=True)
        cells.append(cell)
        seen.add(cell.cell_id)
    if len(cells) != 15 or len(seen) != 15:
        raise AssertionError("flat matrix must contain 15 unique cells")
    return cells


def scan_cells():
    cells = []
    for speed in SCAN_SPEEDS:
        cells.append(source_cell(speed, phase="scan"))
        for train_seed in (42, 43):
            for method in ("plain", "pnn"):
                cells.append(transfer_cell(train_seed, method, 480, speed=speed, phase="scan"))
    if len(cells) != 25 or len({cell.cell_id for cell in cells}) != 25:
        raise AssertionError("speed scan must contain 25 unique cells")
    return cells


def matrix_order():
    return {cell.cell_id: index for index, cell in enumerate(flat_cells() + scan_cells())}


def ensure_new_output(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"拒绝覆盖既有输出: {path}")
    return path


def ensure_summary_output(path):
    path = Path(path).resolve()
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(path)
    collisions = [path / name for name in SUMMARY_FILES if (path / name).exists()]
    if collisions:
        raise FileExistsError(f"拒绝覆盖既有汇总文件: {collisions}")
    return path


def validate_replay_args(args):
    if not math.isfinite(args.speed) or args.speed <= 0:
        raise ValueError("speed must be finite and positive")
    if args.seed < 10000:
        raise ValueError("seed must be an evaluation seed >= 10000")
    if args.route not in ("source", "target"):
        raise ValueError("route must be source or target")
    model = Path(args.model)
    model = model if model.is_absolute() else ROOT / model
    if not model.is_file():
        raise FileNotFoundError(model)
    plan = Path(args.plan) if args.plan else model.resolve().parent.parent / "plan.json"
    plan = plan if plan.is_absolute() else ROOT / plan
    if not plan.is_file():
        raise FileNotFoundError(plan)
    history = Path(args.history) if args.history else None
    if history is not None:
        history = history if history.is_absolute() else ROOT / history
        if not history.is_file():
            raise FileNotFoundError(history)
    return model.resolve(), plan.resolve(), history.resolve() if history else None


def cell_from_args(args, model, plan_path, history):
    plan = json.loads(plan_path.read_text())
    method = "pnn" if plan.get("pnn") and model.parent.name == "A_transfer" else "plain"
    group = args.group or model.parent.name
    match = re.search(r"_seed(\d+)", str(model))
    train_seed = args.train_seed if args.train_seed is not None else (
        int(match.group(1)) if match else int(plan.get("seed", 0))
    )
    return Cell(
        cell_id=args.cell_id or f"replay_{group}_{args.route}_v{args.speed:g}_seed{args.seed}",
        phase=args.phase,
        group=group,
        method=method,
        route=args.route,
        train_seed=train_seed,
        speed=args.speed,
        iteration=args.iteration,
        model=model,
        plan=plan_path,
        history=history,
        history_group=(args.history_group or group) if history else None,
        test_seed=args.seed,
    )


def load_model(runner, model_path, route, plan, eval_seed):
    import torch
    from transfer import inherit, read

    ck = read(model_path)
    model = runner.alg.actor_critic.eval()
    use_pnn = bool(plan.get("pnn")) and model_path.parent.name == "A_transfer"
    if use_pnn:
        from pnn import TwoColumnActor, install_pnn
        if not isinstance(model.actor_teacher_backbone, TwoColumnActor):
            source = model_path.parent.parent / "source" / f"model_{plan['source']}.pt"
            if not source.is_file():
                raise FileNotFoundError(source)
            inherit(model, read(source))
            install_pnn(model, plan["pnn"], eval_seed)
            model.eval()
        inherit(model, ck)
        model.actor_teacher_backbone.select_task(route)
    else:
        inherit(model, ck)
    model.eval()
    if not all(torch.isfinite(value).all() for value in ck["actor"].values()):
        raise FloatingPointError(f"non-finite actor weights: {model_path}")
    expected = ck.get("action_filter")
    actual = getattr(model.actor_teacher_backbone, "filter_weights", None)
    if expected is None or actual is None:
        if expected is not None or actual is not None:
            raise ValueError("checkpoint action filter was not applied exactly once")
    elif len(expected) != len(actual) or any(
            not math.isclose(float(a), float(b), rel_tol=0., abs_tol=1e-12)
            for a, b in zip(expected, actual)):
        raise ValueError("checkpoint action filter mismatch")
    return model, ck, use_pnn


def _cpu_tensor(value):
    return value.detach().to("cpu").contiguous()


def tensor_summary(value):
    tensor = _cpu_tensor(value).float()
    return {
        "shape": list(tensor.shape),
        "mean": float(tensor.mean()) if tensor.numel() else None,
        "std": float(tensor.std(unbiased=False)) if tensor.numel() else None,
        "min": float(tensor.min()) if tensor.numel() else None,
        "max": float(tensor.max()) if tensor.numel() else None,
    }


def tensor_hash(value):
    tensor = _cpu_tensor(value)
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def reset_summary(base, obs, speed, seed, expected_num_envs):
    import torch

    if base.num_envs != expected_num_envs:
        raise ValueError(f"expected {expected_num_envs} environments, got {base.num_envs}")
    if obs.ndim != 3 or obs.shape[-1] < 9:
        raise ValueError(f"unexpected policy observation shape: {tuple(obs.shape)}")
    command = base.command_manager.get_command("base_velocity")
    command_ok = (
        torch.allclose(command[:, 0], torch.full_like(command[:, 0], speed), atol=1e-6, rtol=0.)
        and torch.allclose(command[:, 1:3], torch.zeros_like(command[:, 1:3]), atol=1e-6, rtol=0.)
    )
    # Policy observations store scaled velocity commands; history must match the same command.
    scale = base.cfg.observations.policy.velocity_commands.scale
    expected = torch.tensor([speed * float(scale[0]), 0., 0.], device=obs.device, dtype=obs.dtype)
    history = obs[:, :, 6:9]
    history_ok = bool(torch.allclose(history, expected.expand_as(history), atol=1e-6, rtol=0.))
    if not command_ok or not history_ok:
        raise ValueError("reset command or first-frame history does not match the requested speed")
    data = base.scene["robot"].data
    tensors = {}
    for name in ("root_pos_w", "root_quat_w", "root_lin_vel_b", "root_ang_vel_b", "joint_pos", "joint_vel"):
        if hasattr(data, name):
            tensors[name] = getattr(data, name)
    if not tensors:
        raise ValueError("robot state tensors are unavailable")
    flattened = [torch.cat([_cpu_tensor(value).reshape(base.num_envs, -1).float() for value in tensors.values()], dim=1)]
    flattened.append(_cpu_tensor(obs).reshape(base.num_envs, -1).float())
    combined = torch.cat(flattened, dim=1)
    per_env = [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in combined]
    return {
        "seed": seed,
        "num_envs": base.num_envs,
        "speed": speed,
        "command": {name: tensor_summary(command[:, index]) for index, name in enumerate(("x", "y", "z"))},
        "command_ok": bool(command_ok),
        "history_command_ok": bool(history_ok),
        "policy_obs": {"shape": list(obs.shape), "sha256": tensor_hash(obs), "per_env_sha256": [
            hashlib.sha256(_cpu_tensor(row).numpy().tobytes()).hexdigest() for row in obs
        ]},
        "episode_length": tensor_summary(base.episode_length_buf),
        "robot_state": {
            "sha256": tensor_hash(combined),
            "per_env_sha256": per_env,
            "tensors": {name: tensor_summary(value) for name, value in tensors.items()},
        },
    }


def episode_from_speeds(env_id, alive, speeds, commands, first_done_step=None,
                        first_reason="", term=0, timeout=0, scored_steps=None):
    if alive:
        if len(speeds) != STEPS - WARMUP or len(commands) != STEPS - WARMUP:
            raise ValueError("a surviving episode must have exactly 200 scored steps")
        errors = [v - command for v, command in zip(speeds, commands)]
        mean_speed = statistics.fmean(speeds)
        b = statistics.fmean(errors)
        mae = statistics.fmean(abs(error) for error in errors)
        sigma = math.sqrt(statistics.fmean((v - mean_speed) ** 2 for v in speeds))
        rmse = math.sqrt(statistics.fmean(error ** 2 for error in errors))
        rmse_squared = rmse ** 2
        identity_error = abs(rmse_squared - b ** 2 - sigma ** 2)
        result = {
            "b": b, "mae": mae, "mean_speed": mean_speed, "sigma": sigma,
            "rmse": rmse, "rmse_squared": rmse_squared, "identity_error": identity_error,
            "min_speed": min(speeds), "max_speed": max(speeds),
        }
    else:
        result = {key: None for key in ("b", "mae", "mean_speed", "sigma", "rmse", "rmse_squared",
                                        "identity_error", "min_speed", "max_speed")}
    result.update({
        "env_id": env_id,
        "alive": int(alive),
        "first_term_step": first_done_step,
        "first_term_reason": first_reason,
        "term": int(term),
        "timeout": int(timeout),
        "warmup_failure": int(first_done_step is not None and first_done_step < WARMUP),
        "scored_steps": len(speeds) if scored_steps is None else scored_steps,
    })
    return result


def record_trajectory(env, model, speed, seed, trajectory_path, reset_path,
                      expected_num_envs=NUM_ENVS):
    import torch

    trajectory_path = Path(trajectory_path)
    temporary = trajectory_path.with_suffix(".csv.part")
    base = env.unwrapped
    data = base.scene["robot"].data
    obs = env.reset(seed=seed)[0]["policy"]
    summary = reset_summary(base, obs, speed, seed, expected_num_envs)
    num_envs = base.num_envs
    active = torch.ones(num_envs, dtype=torch.bool, device=base.device)
    scored_speeds = [[] for _ in range(num_envs)]
    scored_commands = [[] for _ in range(num_envs)]
    first_steps = [None] * num_envs
    first_reasons = [""] * num_envs
    first_terms = [0] * num_envs
    first_timeouts = [0] * num_envs
    manager = base.termination_manager
    active_terms = list(manager.active_terms)
    original_compute = manager.compute
    capture = {}

    def compute_and_capture():
        done = original_compute()
        capture["called"] = True
        capture["speed"] = data.root_lin_vel_b[:, 0].clone()
        capture["angular_z"] = data.root_ang_vel_b[:, 2].clone()
        capture["terms"] = {name: manager.get_term(name).clone() for name in active_terms}
        return done

    manager.compute = compute_and_capture
    try:
        with temporary.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=TRAJECTORY_FIELDS)
            writer.writeheader()
            for step in range(STEPS):
                command = base.command_manager.get_command("base_velocity")
                if not (
                    torch.allclose(command[:, 0], torch.full_like(command[:, 0], speed), atol=1e-6, rtol=0.)
                    and torch.allclose(command[:, 1:3], torch.zeros_like(command[:, 1:3]), atol=1e-6, rtol=0.)
                ):
                    raise ValueError(f"command mismatch at step {step}")
                action = model.act_inference(obs)
                if not torch.isfinite(action).all():
                    raise FloatingPointError(f"non-finite action at step {step}")
                capture.clear()
                batch, _, term, timeout, _ = env.step(action)
                if not capture.get("called"):
                    raise RuntimeError("termination manager was not queried before reset")
                obs = batch["policy"]
                term = term.to(device=base.device, dtype=torch.bool)
                timeout = timeout.to(device=base.device, dtype=torch.bool)
                done = term | timeout
                first_done = active & done
                forward = capture["speed"]
                angular_z = capture["angular_z"]
                if not torch.isfinite(forward).all() or not torch.isfinite(angular_z).all():
                    raise FloatingPointError(f"non-finite robot velocity at step {step}")
                valid = active & ~first_done
                scored = valid & (step >= WARMUP)
                actions = action.detach().cpu().tolist()
                forwards = forward.detach().cpu().tolist()
                angulars = angular_z.detach().cpu().tolist()
                commands = command.detach().cpu().tolist()
                terms = term.detach().cpu().tolist()
                timeouts = timeout.detach().cpu().tolist()
                first_done_ids = first_done.nonzero(as_tuple=False).flatten().tolist()
                for env_id in first_done_ids:
                    reasons = [name for name in active_terms if bool(capture["terms"][name][env_id])]
                    first_reasons[env_id] = reasons[0] if reasons else (
                        "timeout" if timeouts[env_id] else "terminated"
                    )
                    first_steps[env_id] = step
                    first_terms[env_id] = int(terms[env_id])
                    first_timeouts[env_id] = int(timeouts[env_id])
                valid_ids = valid.nonzero(as_tuple=False).flatten().tolist()
                scored_ids = scored.nonzero(as_tuple=False).flatten().tolist()
                for env_id in scored_ids:
                    scored_speeds[env_id].append(forwards[env_id])
                    scored_commands[env_id].append(commands[env_id][0])
                active_ids = set(active.nonzero(as_tuple=False).flatten().tolist())
                valid_ids = set(valid_ids)
                scored_ids = set(scored_ids)
                for env_id in range(num_envs):
                    row = {
                        "step": step,
                        "env_id": env_id,
                        **{field: actions[env_id][index] for index, field in enumerate(ACTION_FIELDS)},
                        "forward_speed": forwards[env_id],
                        "angular_velocity_z": angulars[env_id],
                        "command_x": commands[env_id][0],
                        "command_y": commands[env_id][1],
                        "command_z": commands[env_id][2],
                        "term": int(terms[env_id]),
                        "timeout": int(timeouts[env_id]),
                        "first_done": int(bool(first_done[env_id])),
                        "episode_active": int(env_id in active_ids),
                        "valid": int(env_id in valid_ids),
                        "scored": int(env_id in scored_ids),
                        "post_reset": int(env_id not in active_ids),
                        "reset_after": int(bool(first_done[env_id])),
                        "first_term_reason": first_reasons[env_id] if bool(first_done[env_id]) else "",
                    }
                    writer.writerow(row)
                active &= ~first_done
    finally:
        manager.compute = original_compute
    temporary.replace(trajectory_path)
    write_json(reset_path, summary)
    episodes = []
    for env_id in range(num_envs):
        alive = bool(active[env_id])
        episodes.append(episode_from_speeds(
            env_id, alive, scored_speeds[env_id], scored_commands[env_id],
            first_steps[env_id], first_reasons[env_id], first_terms[env_id], first_timeouts[env_id],
        ))
    return episodes, summary


def quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def subgroup_stats(episodes):
    if not episodes:
        return {key: None for key in (
            "abs_bias_median", "abs_bias_q1", "abs_bias_q3", "sigma_median", "sigma_q1",
            "sigma_q3", "sigma2_sum", "rmse2_sum", "sigma2_over_rmse2",
        )}
    abs_bias = [abs(episode["b"]) for episode in episodes]
    sigma = [episode["sigma"] for episode in episodes]
    sigma2_sum = math.fsum(value ** 2 for value in sigma)
    rmse2_sum = math.fsum(episode["rmse"] ** 2 for episode in episodes)
    return {
        "abs_bias_median": quantile(abs_bias, .5),
        "abs_bias_q1": quantile(abs_bias, .25),
        "abs_bias_q3": quantile(abs_bias, .75),
        "sigma_median": quantile(sigma, .5),
        "sigma_q1": quantile(sigma, .25),
        "sigma_q3": quantile(sigma, .75),
        "sigma2_sum": sigma2_sum,
        "rmse2_sum": rmse2_sum,
        "sigma2_over_rmse2": sigma2_sum / rmse2_sum if rmse2_sum else None,
    }


def metrics_from_episodes(cell, episodes, wall_seconds=0.):
    survivors = [episode for episode in episodes if episode["alive"]]
    successes = [episode for episode in survivors if episode["mae"] <= .2 * cell.speed + 1e-12]
    over = [episode for episode in survivors if episode["mae"] > .2 * cell.speed + 1e-12]
    not_alive = [episode for episode in episodes if not episode["alive"]]
    if len(successes) + len(over) + len(not_alive) != len(episodes):
        raise AssertionError("episode failure partition is inconsistent")
    reasons = {}
    for episode in not_alive:
        reason = episode["first_term_reason"] or "unspecified"
        reasons[reason] = reasons.get(reason, 0) + 1
    survivor_stats = subgroup_stats(survivors)
    over_stats = subgroup_stats(over)
    metrics = {
        "cell_id": cell.cell_id,
        "phase": cell.phase,
        "group": cell.group,
        "method": cell.method,
        "route": cell.route,
        "train_seed": cell.train_seed,
        "test_seed": cell.test_seed,
        "iteration": cell.iteration,
        "speed": cell.speed,
        "trials": len(episodes),
        "survivors": len(survivors),
        "successes": len(successes),
        "survivor_over_threshold": len(over),
        "not_alive": len(not_alive),
        "failed": len(over) + len(not_alive),
        "survival": len(survivors) / len(episodes) if episodes else None,
        "success": len(successes) / len(episodes) if episodes else None,
        "mae": statistics.fmean(episode["mae"] for episode in survivors) if survivors else None,
        "mean_speed": statistics.fmean(episode["mean_speed"] for episode in survivors) if survivors else None,
        "speed_std": statistics.fmean(episode["sigma"] for episode in survivors) if survivors else None,
        "bias": statistics.fmean(episode["b"] for episode in survivors) if survivors else None,
        "rmse": statistics.fmean(episode["rmse"] for episode in survivors) if survivors else None,
        "timeouts": sum(episode["timeout"] for episode in not_alive),
        "warmup_failures": sum(episode["warmup_failure"] for episode in not_alive),
        "reason_counts": json.dumps(reasons, sort_keys=True),
        "max_identity_error": max((episode["identity_error"] for episode in survivors), default=None),
        "wall_seconds": wall_seconds,
    }
    for prefix, stats in (("survivor", survivor_stats), ("over", over_stats)):
        for key, value in stats.items():
            metrics[f"{prefix}_{key}"] = value
    return metrics


def select_history_row(path, group, iteration):
    rows = json.loads(Path(path).read_text())
    if isinstance(rows, dict):
        rows = [rows]
    matches = [row for row in rows if row.get("group") == group and int(row.get("iteration", -1)) == int(iteration)]
    if len(matches) != 1:
        raise ValueError(f"expected one historical row for {group} iteration {iteration}: {path}")
    return matches[0]


def compare_parity(cell, metrics):
    empty = {field: None for field in PARITY_FIELDS}
    empty.update({"cell_id": cell.cell_id, "checked": 0, "passed": None, "reasons": ""})
    if cell.history is None:
        return empty
    row = select_history_row(cell.history, cell.history_group or cell.group, cell.iteration)
    trials = int(row["trials"])
    history_survivors = round(float(row["survival"]) * trials)
    history_successes = round(float(row["success"]) * trials)
    survivor_diff = metrics["survivors"] - history_survivors
    success_diff = metrics["successes"] - history_successes
    reasons = []
    if abs(survivor_diff) > 1:
        reasons.append(f"survivor_diff={survivor_diff}")
    if abs(success_diff) > 1:
        reasons.append(f"success_diff={success_diff}")
    result = dict(empty)
    result.update({
        "checked": 1,
        "history_path": display_path(cell.history),
        "history_group": cell.history_group or cell.group,
        "history_iteration": int(row["iteration"]),
        "survivors": metrics["survivors"],
        "history_survivors": history_survivors,
        "survivor_diff": survivor_diff,
        "successes": metrics["successes"],
        "history_successes": history_successes,
        "success_diff": success_diff,
    })
    for field in ("mae", "mean_speed", "speed_std"):
        current = metrics.get(field)
        historical = row.get(field)
        result[field] = current
        result[f"history_{field}"] = historical
        difference = None
        if current is not None and historical is not None:
            difference = current - float(historical)
            if abs(difference) > .005 + 1e-12:
                reasons.append(f"{field}_diff={difference:.9g}")
        elif (current is None) != (historical is None):
            reasons.append(f"{field}_missing_mismatch")
        result[f"{field}_diff"] = difference
    result["passed"] = int(not reasons)
    result["reasons"] = ";".join(reasons)
    return result


def config_summary(base, plan):
    cfg = base.cfg
    cmd = cfg.commands.base_velocity
    return {
        "num_envs": int(cfg.scene.num_envs),
        "seed": int(cfg.seed),
        "device": str(cfg.sim.device),
        "legs": plan.get("legs", "implicit"),
        "precision": bool(plan.get("precision")),
        "command_ranges": {
            "lin_vel_x": list(cmd.ranges.lin_vel_x),
            "lin_vel_y": list(cmd.ranges.lin_vel_y),
            "ang_vel_z": list(cmd.ranges.ang_vel_z),
            "heading": list(cmd.ranges.heading),
        },
        "rel_heading_envs": float(cmd.rel_heading_envs),
        "rel_standing_envs": float(cmd.rel_standing_envs),
        "debug_vis": bool(cmd.debug_vis),
        "observation_corruption": bool(cfg.observations.policy.enable_corruption),
        "push_robot_disabled": cfg.events.push_robot is None,
        "external_force_disabled": cfg.events.base_external_force_torque is None,
    }


def run_cell(engine, cell, plan, output, command_string):
    import torch

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    runner = engine.runner("pnn" if cell.method == "pnn" else "plain")
    model, ck, used_pnn = load_model(runner, cell.model, cell.route, plan, cell.test_seed)
    if cell.iteration is not None and int(ck["iteration"]) != int(cell.iteration):
        raise ValueError(f"checkpoint iteration mismatch: {cell.model}")
    if cell.iteration is None:
        cell = replace(cell, iteration=int(ck["iteration"]))
    trajectory_path = output / "trajectory.csv"
    reset_path = output / "reset.json"
    episodes, _ = record_trajectory(
        engine.env, model, cell.speed, cell.test_seed, trajectory_path, reset_path,
        expected_num_envs=NUM_ENVS,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_seconds = time.monotonic() - started
    metrics = metrics_from_episodes(cell, episodes, wall_seconds)
    parity = compare_parity(cell, metrics)
    actor = model.actor_teacher_backbone
    metadata = {
        "version": VERSION,
        "cell": cell.as_dict(),
        "test_seed": cell.test_seed,
        "iteration": int(ck["iteration"]),
        "model_sha256": sha256_file(cell.model),
        "plan_sha256": sha256_file(cell.plan),
        "used_pnn": used_pnn,
        "active_task": getattr(actor, "active_task", cell.route),
        "num_envs": NUM_ENVS,
        "steps": STEPS,
        "warmup": WARMUP,
        "scored_steps": STEPS - WARMUP,
        "exploration": False,
        "optimizer_updates": 0,
        "feedback": {
            "source": "checkpoint action_filter through transfer.inherit",
            "applications": 1 if ck.get("action_filter") is not None else 0,
            "forward_hooks": len(actor._forward_hooks),
            "weights": ck.get("action_filter"),
        },
        "config": config_summary(engine.env.unwrapped, plan),
        "cuda": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "wall_seconds": wall_seconds,
        "command": command_string,
        "metrics": metrics,
        "parity": parity,
        "files": {
            "trajectory.csv": sha256_file(trajectory_path),
            "reset.json": sha256_file(reset_path),
        },
    }
    write_json(output / "cell.json", metadata)
    return metadata


class ReplayEngine:
    def __init__(self, env, rc, seed):
        self.env = env
        self.rc = rc
        self.seed = seed
        self.device = "cuda:0"
        self.runners = {}

    def runner(self, kind=None):
        # One wrapper/runner per process, matching worker.py. Creating a second
        # wrapper on the same env re-resolves CostManager asset configs and fails.
        if "main" not in self.runners:
            from ddt_lab.algorithms.np3o import IsaacLabNP3OWrapper, OnConstraintPolicyRunner
            wrapped = IsaacLabNP3OWrapper(self.env, device=self.device)
            self.runners["main"] = OnConstraintPolicyRunner(
                wrapped, self.rc, log_dir=None, device=self.device
            )
        return self.runners["main"]


def start_simulation():
    os.environ.setdefault("DDT_MODEL_DIR", str(ROOT.parent / "DDT_Lab_EGG/ddt_ros2_control/urdfs"))
    local_source = ROOT / "source/ddt_lab"
    sys.path.insert(0, str(local_source))
    python_path = [str(local_source), str(ROOT)]
    if os.environ.get("PYTHONPATH"):
        python_path.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(python_path)
    # Run Torch/CUDA preflight in a child, before this process initializes Isaac Sim.
    subprocess.run([sys.executable, "-c", "from study import preflight; preflight()"],
                   cwd=ROOT, check=True)
    from isaaclab.app import AppLauncher
    return AppLauncher(headless=True, device="cuda:0")


def make_environment(plan, speed, seed=EVAL_SEED):
    import ddt_lab
    from scripts.source_env import make_env
    return make_env(plan, seed, speed, num_envs=NUM_ENVS)


def terminate(launcher, code):
    """Flush outputs, then let Isaac exit with the requested status.

    SimulationApp.close() terminates the process immediately with status 0, so
    nonzero statuses must bypass it after all outputs have been written.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if code == 0:
        launcher.app.close()
    os._exit(code)


def replay_command(args):
    output = ensure_new_output(args.output)
    model_path, plan_path, history = validate_replay_args(args)
    cell = cell_from_args(args, model_path, plan_path, history)
    plan = json.loads(plan_path.read_text())
    command = shlex.join(sys.argv)
    started = time.monotonic()
    launcher = start_simulation()
    failure = None
    metadata = None
    try:
        env, rc = make_environment(plan, cell.speed, cell.test_seed)
        try:
            engine = ReplayEngine(env, rc, cell.test_seed)
            metadata = run_cell(engine, cell, plan, output, command)
        finally:
            try:
                env.close()
            except BaseException as error:
                if failure is None:
                    failure = error
    except BaseException as error:
        if failure is None:
            failure = error
    if failure is not None:
        print(f"A-CL-03 replay failure: {type(failure).__name__}: {failure}",
              file=sys.stderr, flush=True)
        terminate(launcher, 1)
    print(json.dumps({"cell": cell.cell_id, "seconds": time.monotonic() - started,
                      "parity_passed": metadata["parity"]["passed"]}, allow_nan=False), flush=True)
    code = 2 if metadata["parity"]["checked"] and not metadata["parity"]["passed"] else 0
    terminate(launcher, code)


def matrix_batches(phase):
    """One Isaac process per batch; each batch has one env and one runner.

    Cells within a batch are ordered plain before PNN because the single runner
    installs PNN in place on the first PNN cell and cannot revert to plain.
    """
    if phase == "flat":
        cells = flat_cells()
        source = next(cell for cell in cells if cell.group == "source")
        parity_plain = next(cell for cell in cells if cell.train_seed == 43 and cell.method == "plain"
                            and cell.group == "A_transfer" and cell.iteration == 480)
        parity_pnn = next(cell for cell in cells if cell.train_seed == 43 and cell.method == "pnn"
                          and cell.group == "A_transfer" and cell.iteration == 480)
        used = {source.cell_id, parity_plain.cell_id, parity_pnn.cell_id}
        rest = [cell for cell in cells if cell.cell_id not in used]
        plain = [cell for cell in rest if cell.method == "plain"]
        pnn = [cell for cell in rest if cell.method == "pnn"]
        return [("parity", [source, parity_plain, parity_pnn]), ("rest", plain + pnn)]
    batches = []
    for speed in SCAN_SPEEDS:
        cells = [cell for cell in scan_cells() if cell.speed == speed]
        plain = [cell for cell in cells if cell.method == "plain"]
        pnn = [cell for cell in cells if cell.method == "pnn"]
        batches.append((f"speed_{speed:g}", plain + pnn))
    return batches


def validate_matrix(phase):
    for cell in flat_cells() + scan_cells():
        for path in (cell.model, cell.plan):
            if not path.is_file():
                raise FileNotFoundError(path)
        if cell.history is not None and not cell.history.is_file():
            raise FileNotFoundError(cell.history)


def run_batch(args):
    batches = dict(matrix_batches(args.phase))
    if args.name not in batches:
        raise ValueError(f"unknown batch {args.name!r} for phase {args.phase}")
    cells = batches[args.name]
    speeds = {cell.speed for cell in cells}
    if len(speeds) != 1:
        raise ValueError("batch cells must share one speed")
    seen_pnn = False
    for cell in cells:
        if cell.method == "pnn":
            seen_pnn = True
        elif seen_pnn:
            raise ValueError("plain cell follows a PNN cell in the same runner")
        if not cell.model.is_file():
            raise FileNotFoundError(cell.model)
        if not cell.plan.is_file():
            raise FileNotFoundError(cell.plan)
        if cell.history is not None and not cell.history.is_file():
            raise FileNotFoundError(cell.history)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for cell in cells:
        target = output / cell.cell_id
        if target.exists():
            raise FileExistsError(target)
    started = time.monotonic()
    launcher = start_simulation()
    completed = []
    stopped = None
    failure = None
    env = None
    try:
        plan = json.loads(cells[0].plan.read_text())
        env, rc = make_environment(plan, cells[0].speed, EVAL_SEED)
        engine = ReplayEngine(env, rc, EVAL_SEED)
        for cell in cells:
            if args.max_seconds is not None and time.monotonic() - started >= args.max_seconds:
                stopped = "budget"
                break
            cell_plan = json.loads(cell.plan.read_text())
            metadata = run_cell(engine, cell, cell_plan, output / cell.cell_id, shlex.join(sys.argv))
            completed.append(metadata)
            if metadata["parity"]["checked"] and not metadata["parity"]["passed"]:
                stopped = "parity"
                break
    except BaseException as error:
        if failure is None:
            failure = error
    finally:
        if env is not None:
            try:
                env.close()
            except BaseException as error:
                if failure is None:
                    failure = error
    completed_ids = {item["cell"]["cell_id"] for item in completed}
    missing = [cell.cell_id for cell in cells if cell.cell_id not in completed_ids]
    parity = [item["parity"] for item in completed if item["parity"]["checked"]]
    manifest = {
        "version": VERSION,
        "batch": args.name,
        "phase": args.phase,
        "command": shlex.join(sys.argv),
        "started_monotonic": started,
        "elapsed_seconds": time.monotonic() - started,
        "expected": [cell.cell_id for cell in cells],
        "completed": [cell.cell_id for cell in cells if cell.cell_id in completed_ids],
        "missing": missing,
        "stopped_reason": stopped if stopped else ("error" if failure is not None else None),
        "error": None if failure is None else f"{type(failure).__name__}: {failure}",
        "parity_checked": len(parity),
        "parity_failed": sum(not row["passed"] for row in parity),
        "complete": not missing,
    }
    write_json(output / f"batch_{args.name}.json", manifest)
    print(json.dumps(manifest, allow_nan=False), flush=True)
    if failure is not None:
        print(f"A-CL-03 batch failure: {type(failure).__name__}: {failure}",
              file=sys.stderr, flush=True)
        terminate(launcher, 1)
    if stopped == "parity":
        terminate(launcher, 2)
    terminate(launcher, 0 if not missing else 3)


def run_matrix(args):
    output = ensure_new_output(args.output)
    validate_matrix(args.phase)
    cells = flat_cells() if args.phase == "flat" else scan_cells()
    budget = args.max_gpu_minutes * 60 if args.max_gpu_minutes is not None else (
        FIRST_BATCH_SECONDS if args.phase == "flat" else None
    )
    if budget is not None and budget <= 0:
        raise ValueError("max-gpu-minutes must be positive")
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    completed = []
    completed_batches = []
    batch_records = []
    stopped = None
    failure = None
    for name, batch_cells in matrix_batches(args.phase):
        if budget is not None and completed:
            elapsed = time.monotonic() - started
            avg = max(item["wall_seconds"] for item in completed)
            estimate = avg * len(batch_cells) * 1.15 + 20
            if elapsed + estimate > budget:
                stopped = "budget"
                break
        remaining = None
        if budget is not None:
            remaining = max(1.0, budget - (time.monotonic() - started))
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "batch",
                   "--phase", args.phase, "--name", name, "--output", str(output)]
        if remaining is not None:
            command.extend(["--max-seconds", str(remaining)])
        log_path = output / f"batch_{name}.log"
        batch_started = time.monotonic()
        with log_path.open("w") as log:
            returncode = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        batch_elapsed = time.monotonic() - batch_started
        manifest_path = output / f"batch_{name}.json"
        batch_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        record = {
            "name": name,
            "command": command,
            "returncode": returncode,
            "started_monotonic": batch_started,
            "elapsed_seconds": batch_elapsed,
            "log": display_path(log_path),
            "batch_manifest": batch_manifest,
        }
        batch_records.append(record)
        write_json(output / f"batch_{name}_run.json", record)
        for cell in batch_cells:
            cell_path = output / cell.cell_id / "cell.json"
            if cell_path.exists():
                completed.append(json.loads(cell_path.read_text()))
        if returncode != 0:
            if batch_manifest and batch_manifest.get("parity_failed"):
                stopped = "parity"
            elif batch_manifest and batch_manifest.get("stopped_reason") == "budget":
                stopped = "budget"
            else:
                stopped = "error"
                failure = RuntimeError(
                    f"batch {name} exited {returncode}; see {log_path.relative_to(ROOT)}"
                )
            break
        completed_batches.append(name)
    by_id = {item["cell"]["cell_id"]: item for item in completed}
    ordered = [by_id[cell.cell_id] for cell in cells if cell.cell_id in by_id]
    missing = [cell.cell_id for cell in cells if cell.cell_id not in by_id]
    parity = [item["parity"] for item in ordered if item["parity"]["checked"]]
    manifest = {
        "version": VERSION,
        "phase": args.phase,
        "command": shlex.join(sys.argv),
        "started_monotonic": started,
        "elapsed_seconds": time.monotonic() - started,
        "budget_seconds": budget,
        "expected_cells": len(cells),
        "completed_cells": len(ordered),
        "completed": [cell.cell_id for cell in cells if cell.cell_id in by_id],
        "missing": missing,
        "completed_batches": completed_batches,
        "batches": batch_records,
        "stopped_reason": stopped,
        "error": None if failure is None else f"{type(failure).__name__}: {failure}",
        "parity_checked": len(parity),
        "parity_failed": sum(not row["passed"] for row in parity),
        "complete": not missing,
        "cell_wall_seconds": {item["cell"]["cell_id"]: item["wall_seconds"] for item in ordered},
    }
    write_json(output / "matrix.json", manifest)
    print(json.dumps(manifest, allow_nan=False), flush=True)
    if failure is not None:
        print(f"A-CL-03 matrix failure: {failure}", file=sys.stderr, flush=True)
        return 1
    if stopped == "parity":
        return 2
    return 0 if not missing else 3


def discover_trajectories(inputs):
    paths = []
    for item in inputs:
        path = Path(item)
        path = path if path.is_absolute() else ROOT / path
        if path.is_file() and path.name == "trajectory.csv":
            paths.append(path.resolve())
        elif path.is_dir():
            paths.extend(candidate.resolve() for candidate in path.rglob("trajectory.csv"))
        else:
            raise FileNotFoundError(path)
    paths = sorted(set(paths))
    if not paths:
        raise ValueError("no trajectory.csv files found")
    return paths


def episodes_from_trajectory(path, metadata):
    rows_by_env = {}
    with Path(path).open(newline="") as file:
        for row in csv.DictReader(file):
            env_id = int(row["env_id"])
            rows_by_env.setdefault(env_id, []).append(row)
    expected_steps = int(metadata.get("steps", STEPS))
    expected_envs = int(metadata.get("num_envs", NUM_ENVS))
    if set(rows_by_env) != set(range(expected_envs)):
        raise ValueError(f"env_id set mismatch: {path}")
    episodes = []
    cell = metadata["cell"]
    speed = float(cell["speed"])
    for env_id in range(expected_envs):
        rows = sorted(rows_by_env[env_id], key=lambda row: int(row["step"]))
        if [int(row["step"]) for row in rows] != list(range(expected_steps)):
            raise ValueError(f"step sequence mismatch for env {env_id}: {path}")
        if any(not math.isclose(float(row["command_x"]), speed, abs_tol=1e-6, rel_tol=0.)
               or abs(float(row["command_y"])) > 1e-6 or abs(float(row["command_z"])) > 1e-6
               for row in rows):
            raise ValueError(f"trajectory command mismatch for env {env_id}: {path}")
        done_rows = [row for row in rows if int(row["first_done"])]
        if len(done_rows) > 1:
            raise ValueError(f"multiple first terminations for env {env_id}: {path}")
        done = done_rows[0] if done_rows else None
        alive = done is None and all(int(row["valid"]) for row in rows)
        scored_rows = [row for row in rows if int(row["scored"])]
        speeds = [float(row["forward_speed"]) for row in scored_rows]
        commands = [float(row["command_x"]) for row in scored_rows]
        if alive and len(scored_rows) != STEPS - WARMUP:
            raise ValueError(f"surviving env {env_id} does not have 200 scored steps: {path}")
        episode = episode_from_speeds(
            env_id, alive, speeds, commands,
            int(done["step"]) if done else None,
            done["first_term_reason"] if done else "",
            int(done["term"]) if done else 0,
            int(done["timeout"]) if done else 0,
            scored_steps=len(scored_rows),
        )
        episode.update({
            "cell_id": cell["cell_id"],
            "phase": cell["phase"],
            "group": cell["group"],
            "method": cell["method"],
            "route": cell["route"],
            "train_seed": int(cell["train_seed"]),
            "test_seed": int(metadata.get("test_seed", cell.get("test_seed", EVAL_SEED))),
            "iteration": cell.get("iteration"),
            "speed": speed,
            "trajectory_file": display_path(path),
            "representative": 0,
            "anomalous": 0,
        })
        episodes.append(episode)
    return episodes


def cell_from_metadata(metadata):
    data = metadata["cell"]
    return Cell(
        cell_id=data["cell_id"], phase=data["phase"], group=data["group"], method=data["method"],
        route=data["route"], train_seed=int(data["train_seed"]), speed=float(data["speed"]),
        iteration=data.get("iteration"), model=ROOT / data["model"], plan=ROOT / data["plan"],
        history=ROOT / data["history"] if data.get("history") else None,
        history_group=data.get("history_group"),
        test_seed=int(data.get("test_seed", EVAL_SEED)),
    )


def cross_check_metrics(metrics, stored):
    if not stored:
        return
    for key in ("trials", "survivors", "successes", "survivor_over_threshold", "not_alive", "failed"):
        if int(stored[key]) != int(metrics[key]):
            raise ValueError(f"stored metric mismatch for {metrics['cell_id']}: {key}")
    for key in ("mae", "mean_speed", "speed_std", "bias", "rmse"):
        current, previous = metrics[key], stored.get(key)
        if current is None or previous is None:
            if current is not previous:
                raise ValueError(f"stored metric mismatch for {metrics['cell_id']}: {key}")
        elif not math.isclose(current, float(previous), rel_tol=0., abs_tol=1e-10):
            raise ValueError(f"stored metric mismatch for {metrics['cell_id']}: {key}")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})


def summarize_inputs(inputs):
    order = matrix_order()
    records = []
    for trajectory in discover_trajectories(inputs):
        metadata_path = trajectory.parent / "cell.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        metadata = json.loads(metadata_path.read_text())
        cell = cell_from_metadata(metadata)
        episodes = episodes_from_trajectory(trajectory, metadata)
        metrics = metrics_from_episodes(cell, episodes, float(metadata.get("wall_seconds", 0.)))
        cross_check_metrics(metrics, metadata.get("metrics"))
        survivors = sorted((episode for episode in episodes if episode["alive"]),
                           key=lambda episode: (episode["mae"], episode["env_id"]))
        if survivors:
            survivors[(len(survivors) - 1) // 2]["representative"] = 1
        for episode in episodes:
            episode["success"] = int(episode["alive"] and episode["mae"] <= .2 * cell.speed + 1e-12)
            episode["survivor_over_threshold"] = int(episode["alive"] and not episode["success"])
            episode["anomalous"] = int(not episode["success"])
            episode["failure_class"] = (
                "success" if episode["success"] else
                "survivor_over_threshold" if episode["alive"] else "not_alive"
            )
        parity = compare_parity(cell, metrics)
        records.append({
            "cell": cell,
            "metadata": metadata,
            "trajectory": trajectory,
            "episodes": episodes,
            "metrics": metrics,
            "parity": parity,
        })
    records.sort(key=lambda record: (order.get(record["cell"].cell_id, 10 ** 9), record["cell"].cell_id))
    if len({record["cell"].cell_id for record in records}) != len(records):
        raise ValueError("duplicate cell_id in summary inputs")
    return records


def build_summary(records, output, command):
    metrics_rows = [record["metrics"] for record in records]
    episode_rows = [episode for record in records for episode in record["episodes"]]
    parity_rows = [record["parity"] for record in records]
    index_rows = []
    for record in records:
        for episode in record["episodes"]:
            categories = []
            if episode["representative"]:
                categories.append("representative")
            if episode["anomalous"]:
                categories.append("anomalous")
            for category in categories:
                index_rows.append({"category": category, **episode})
    write_csv(output / "metrics.csv", metrics_rows, METRIC_FIELDS)
    write_csv(output / "episodes.csv", episode_rows, EPISODE_FIELDS)
    write_csv(output / "parity.csv", parity_rows, PARITY_FIELDS)
    write_csv(output / "trajectory_index.csv", index_rows, INDEX_FIELDS)
    expected = flat_cells() + scan_cells()
    found = {record["cell"].cell_id for record in records}
    missing = [cell.cell_id for cell in expected if cell.cell_id not in found]
    inputs = []
    for record in records:
        base = record["trajectory"].parent
        inputs.append({
            "cell_id": record["cell"].cell_id,
            "trajectory": display_path(record["trajectory"]),
            "trajectory_sha256": sha256_file(record["trajectory"]),
            "reset": display_path(base / "reset.json"),
            "reset_sha256": sha256_file(base / "reset.json"),
            "cell_manifest": display_path(base / "cell.json"),
            "cell_manifest_sha256": sha256_file(base / "cell.json"),
            "model_sha256": record["metadata"].get("model_sha256"),
            "wall_seconds": record["metadata"].get("wall_seconds"),
        })
    parity_checked = [row for row in parity_rows if row["checked"]]
    run_roots = sorted({record["trajectory"].parent.parent for record in records})
    batch_commands = []
    matrices = {}
    for root in run_roots:
        for path in sorted(root.glob("batch_*_run.json")):
            record = json.loads(path.read_text())
            batch_commands.append({key: record.get(key) for key in
                                   ("name", "command", "returncode", "elapsed_seconds", "log")})
        matrix_path = root / "matrix.json"
        if matrix_path.is_file():
            data = json.loads(matrix_path.read_text())
            matrices[display_path(root)] = {key: data.get(key) for key in
                ("phase", "command", "elapsed_seconds", "budget_seconds", "complete",
                 "stopped_reason", "parity_checked", "parity_failed")}
    manifest = {
        "version": VERSION,
        "command": command,
        "script": "scripts/a_cl_03.py",
        "script_sha256": sha256_file(Path(__file__)),
        "commands": {"summarize": command, "batches": batch_commands, "matrices": matrices},
        "budget": {
            "flat_limit_seconds": FIRST_BATCH_SECONDS,
            "matrix_elapsed_seconds_sum": sum(data.get("elapsed_seconds", 0.) for data in matrices.values()),
        },
        "inputs": inputs,
        "outputs": {name: sha256_file(output / name) for name in SUMMARY_FILES if name != "manifest.json"},
        "matrix": {
            "expected_flat": len(flat_cells()),
            "expected_scan": len(scan_cells()),
            "found_flat": sum(record["cell"].phase == "flat" for record in records),
            "found_scan": sum(record["cell"].phase == "scan" for record in records),
            "missing": missing,
            "complete": not missing,
            "note": "1.2 m/s reuses historical JSON and is not a new replay cell.",
        },
        "parity": {
            "checked": len(parity_checked),
            "failed": sum(not row["passed"] for row in parity_checked),
            "thresholds": {"count_difference": 1, "speed_difference_mps": .005},
        },
        "resources": {
            "cell_wall_seconds_sum": sum(float(record["metadata"].get("wall_seconds", 0.)) for record in records),
            "cell_wall_seconds_max": max((float(record["metadata"].get("wall_seconds", 0.)) for record in records), default=0.),
            "cuda_devices": sorted({record["metadata"].get("cuda") for record in records
                                    if record["metadata"].get("cuda")}),
        },
        "analysis": {
            "scored_steps": "50..249 inclusive; termination and post-reset rows are masked",
            "bias": "mean(v - command)",
            "sigma": "population standard deviation of forward speed over 200 steps",
            "rmse_identity": "RMSE^2 = b^2 + sigma^2",
            "quantiles": "linear interpolation at (n-1)*q",
            "representative": "lower-median MAE survivor, tie-break by env_id",
            "anomalous": "every non-success episode, sorted by cell order then env_id",
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def summarize_command(args):
    output = ensure_summary_output(args.output)
    records = summarize_inputs(args.input)
    output.mkdir(parents=True, exist_ok=True)
    manifest = build_summary(records, output, shlex.join(sys.argv))
    print(json.dumps({"output": str(output), "cells": len(records),
                      "matrix_complete": manifest["matrix"]["complete"],
                      "parity_failed": manifest["parity"]["failed"]}, allow_nan=False))
    return 2 if manifest["parity"]["failed"] else 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    replay = subparsers.add_parser("replay", help="Replay one explicit model/route/speed/seed cell")
    replay.add_argument("--model", required=True, type=Path)
    replay.add_argument("--route", required=True, choices=("source", "target"))
    replay.add_argument("--speed", required=True, type=float)
    replay.add_argument("--seed", required=True, type=int)
    replay.add_argument("--output", required=True, type=Path)
    replay.add_argument("--plan", type=Path)
    replay.add_argument("--history", type=Path)
    replay.add_argument("--history-group")
    replay.add_argument("--cell-id")
    replay.add_argument("--train-seed", type=int)
    replay.add_argument("--iteration", type=int)
    replay.add_argument("--group")
    replay.add_argument("--phase", choices=("flat", "scan"), default="flat")
    summarize = subparsers.add_parser("summarize", help="Recompute metrics from saved trajectories")
    summarize.add_argument("--input", required=True, nargs="+", type=Path)
    summarize.add_argument("--output", required=True, type=Path)
    matrix = subparsers.add_parser("matrix", help="Run the fixed 15-cell or 25-cell matrix")
    matrix.add_argument("--phase", required=True, choices=("flat", "scan"))
    matrix.add_argument("--output", required=True, type=Path)
    matrix.add_argument("--max-gpu-minutes", type=float)
    matrix.add_argument("--dry-run", action="store_true")
    batch = subparsers.add_parser("batch", help="Run one Isaac process batch for a matrix phase")
    batch.add_argument("--phase", required=True, choices=("flat", "scan"))
    batch.add_argument("--name", required=True)
    batch.add_argument("--output", required=True, type=Path)
    batch.add_argument("--max-seconds", type=float)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "replay":
            return replay_command(args)
        if args.command == "summarize":
            return summarize_command(args)
        if args.command == "matrix":
            if args.dry_run:
                print(json.dumps([cell.as_dict() for cell in (
                    flat_cells() if args.phase == "flat" else scan_cells()
                )], indent=2, allow_nan=False))
                return 0
            return run_matrix(args)
        if args.command == "batch":
            return run_batch(args)
    except (FileExistsError, FileNotFoundError, NotADirectoryError, ValueError, FloatingPointError) as error:
        parser.exit(2, f"error: {error}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
