"""A-only checkpoint interventions and controlled training runs."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import import_source, preflight, write_json
from transfer import read

BASE = ROOT / "runs/e1024_s80_t480_i120_scaled-pd_precision_shared_4bee4bd155_seed42"
VARIANTS = ("baseline", "bn", "norm", "noise", "reward", "features", "bn_norm", "protected", "bn_lr")


def digest():
    files = [*ROOT.glob("*.py"), *(ROOT / "source").rglob("*.py"),
             ROOT / "configs/egg-assets.json", Path(__file__)]
    return hashlib.sha256(b"".join(f.read_bytes() for f in sorted(files))).hexdigest()


def run_worker(out, *args):
    subprocess.run([sys.executable, "-u", str(ROOT / "worker.py"), str(out), *args],
                   cwd=ROOT, check=True)


def intervention(initial, trained, name):
    result = dict(trained)
    actor = dict(trained["actor"])
    result["actor"] = actor
    for key, value in initial["actor"].items():
        normalizer = key.startswith("obs_normalizer.")
        encoder = key.startswith(("mlp_encoder.", "latent_layer."))
        bn = encoder and key.endswith(("running_mean", "running_var", "num_batches_tracked"))
        if ((name == "norm" and normalizer) or (name == "bn" and bn)
                or (name == "velocity" and key.startswith("vel_layer."))
                or (name == "head" and key.startswith("actor."))
                or (name == "features" and (encoder or key.startswith("vel_layer.")))
                or (name == "representation" and (normalizer or encoder or key.startswith("vel_layer.")))):
            actor[key] = value
    if name in ("norm", "representation"):
        result["count"] = initial["count"]
    # These are inference-only artifacts. Keep the duplicated actor state consistent.
    result["model"] = dict(trained["model"])
    for key, value in actor.items():
        result["model"]["actor_teacher_backbone." + key] = value
    result.pop("optimizer", None)
    return result


def replay(out, plan, groups):
    task_groups = {}
    for task in ("fast", "flat"):
        selected = groups + (["A_retained"] if plan.get("pnn") and task == "flat" else [])
        task_groups[task] = selected
        if not all((out / f"test_{task}_{g}.json").is_file() for g in selected):
            run_worker(out, task, *selected)
    rows = [r for task in ("fast", "flat") for group in task_groups[task]
            for r in json.loads((out / f"test_{task}_{group}.json").read_text())]
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnose", "train", "validate"))
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run", type=Path, help="Completed A run for held-out evaluation")
    parser.add_argument("--eval-seed", type=int, default=10201)
    parser.add_argument("--checkpoints", type=int, nargs="+")
    parser.add_argument("--pnn-rank", type=int, help="Two columns, 0 for full fine-tuning, positive for LoRA")
    parser.add_argument("--lateral-rank", type=int, default=4)
    parser.add_argument("--command-min", type=float, default=0.0,
                        help="Lower training command bound, e.g. 0.5 for new-speed-only training")
    args = parser.parse_args()
    if args.steps <= 0 or args.interval <= 0:
        parser.error("steps and interval must be positive")
    if args.mode == "diagnose" and args.smoke:
        parser.error("diagnosis uses the original formal evaluation")
    if args.pnn_rank is not None and (args.mode != "train" or args.variant != "bn_lr"
                                     or args.pnn_rank < 0 or args.lateral_rank < 1):
        parser.error("PNN requires train --variant bn_lr, nonnegative rank and positive lateral rank")
    if args.command_min != 0.0 and (args.mode != "train" or not 0.0 < args.command_min < 1.5):
        parser.error("command-min must be in [0,1.5) and only applies to training")
    plan = json.loads((BASE / "plan.json").read_text())
    plan.update(code=digest(), seed=args.seed)
    if args.mode == "validate":
        if args.run is None or args.eval_seed < 10000:
            parser.error("validation requires --run and an evaluation seed >= 10000")
        parent = args.run.resolve()
        if parent.parent != ROOT / "runs" or not (parent / "A_transfer.json").is_file():
            parser.error("validation needs a completed local A run")
        plan = json.loads((parent / "plan.json").read_text())
        if plan["smoke"]:
            parser.error("cannot validate a smoke run")
        selected = sorted(set(args.checkpoints or [plan["steps"]]))
        files = [parent / "A_transfer" / f"model_{i}.pt" for i in selected]
        if not all(f.is_file() for f in files):
            parser.error("selected checkpoints do not exist")
        plan.update(code=digest(), seed=args.eval_seed - 10000, steps=selected[-1],
                    validation={"run": parent.name, "checkpoints": {
                        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}})
        label = f"{parent.name}_validation{args.eval_seed}_" + "-".join(map(str, selected))
    elif args.mode == "diagnose":
        plan.update(steps=120, interval=120, diagnosis="checkpoint interventions")
        label = f"a_diagnose_{args.seed}"
    else:
        plan.update(steps=2 if args.smoke else args.steps,
                    interval=1 if args.smoke else args.interval,
                    envs=32 if args.smoke else 1024, smoke=args.smoke,
                    ablation=args.variant)
        label = f"a_{args.variant}_{plan['steps']}_{plan['interval']}_seed{args.seed}" + ("_smoke" if args.smoke else "")
        if args.pnn_rank is not None:
            plan["pnn"] = dict(rank=args.pnn_rank, lateral_rank=args.lateral_rank,
                               alpha=1.0, routing="task_identifier")
            label += f"_pnn_r{args.pnn_rank}_l{args.lateral_rank}"
        if args.command_min:
            plan["command_min"] = args.command_min
            label += f"_min{args.command_min:g}"
    out = ROOT / "runs" / label
    preflight()
    out.mkdir(exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = out / "plan.json"
        if file.exists() and json.loads(file.read_text()) != plan:
            raise ValueError(f"Existing plan differs: {out}")
        write_json(file, plan)
        import_source(out, plan["calibrated"])
        if args.mode == "diagnose":
            first, trained = (read(BASE / "A_transfer" / f"model_{i}.pt") for i in (0, 120))
            groups = ["source", "original", "norm", "bn", "velocity", "head", "features", "representation"]
            for name in groups[1:]:
                path = out / name / "model_120.pt"
                path.parent.mkdir(exist_ok=True)
                if not path.exists():
                    torch.save(intervention(first, trained, name), path)
        elif args.mode == "validate":
            groups = ["source", "A_transfer"]
            folder = out / "A_transfer"
            folder.mkdir(exist_ok=True)
            for file in files:
                target = folder / file.name
                if target.exists() and target.read_bytes() != file.read_bytes():
                    raise ValueError(f"validation checkpoint mismatch: {target}")
                if not target.exists():
                    shutil.copy2(file, target)
        else:
            groups = ["source", "A_transfer"]
            if not (out / "A_transfer.json").exists():
                run_worker(out, "A_transfer")
        replay(out, plan, groups)
        write_json(out / "eval_A.json", {"groups": groups})
        print("Finished", out, flush=True)


if __name__ == "__main__":
    main()
