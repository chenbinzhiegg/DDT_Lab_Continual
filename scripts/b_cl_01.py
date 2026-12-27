"""B-CL-01 paired rough-terrain transfer runs and held-out evaluation."""
import argparse
import fcntl
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.a_ablation import run_worker
from study import SPEED, PROBE, calibrated_source, import_source, preflight, write_json
from transfer import read

BASE = ROOT / "runs/b_cl_01"
SOURCE = ROOT / "runs/calibrate_r80_25c91dd793_seed742/source/model_80.pt"
EXPECTED = "4bee4bd1556d0529f133f774f6bac889a2c51efb6b3e2120de92c326840f1c42"
GROUP = "B_transfer"
ARMS = ("baseline", "bn_lr")
PAIRS = [(42, v) for v in ARMS] + [(43, v) for v in reversed(ARMS)]
TASKS = ("rough", "flat")
HELD = (10201, 10202, 10203)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest():
    files = [*ROOT.glob("*.py"), *(ROOT/"source").rglob("*.py"),
             ROOT/"configs/egg-assets.json", ROOT/"scripts/a_ablation.py", Path(__file__)]
    return hashlib.sha256(b"".join(f.read_bytes() for f in sorted(files))).hexdigest()


def config(seed, arm, smoke=False):
    info = calibrated_source(SOURCE)
    if info["sha256"] != EXPECTED or info["iteration"] != 80:
        raise ValueError("source mismatch")
    return dict(seed=seed, ablation=arm, calibrated=info, code=digest(),
                source=80, steps=2 if smoke else 480, interval=1 if smoke else 60,
                speed=SPEED, probe=PROBE, envs=32 if smoke else 1024, smoke=smoke,
                legs="scaled-pd", precision=True)


def prepare(out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"plan.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError(f"plan mismatch {out}")
    write_json(path, cfg)
    import_source(out, cfg["calibrated"])


def audit(out, cfg):
    src = read(SOURCE)
    arm = cfg["ablation"]
    hashes = {}
    for i in range(0, cfg["steps"]+1, cfg["interval"]):
        file = out/GROUP/f"model_{i}.pt"
        data = read(file)
        if (data["iteration"] != i or data["action_filter"] != src["action_filter"]
                or not all(torch.isfinite(t).all() for t in data["model"].values())):
            raise ValueError(file)
        if i == 0:
            lr = 1e-5 if arm == "bn_lr" else .001
            if data["optimizer"]["state"] or data["lr"] != lr or data["count"] != src["count"]:
                raise ValueError(file)
            other = out.parent/f"{ARMS[1-ARMS.index(arm)]}_seed{cfg['seed']}"/GROUP/file.name
            if other.exists():
                model = read(other)["model"]
                if any(not torch.equal(v, model[k]) for k,v in data["model"].items()):
                    raise ValueError("unpaired initial models")
        for key, val in src["actor"].items():
            bn = key.startswith(("mlp_encoder.", "latent_layer.")) and key.endswith(
                ("running_mean", "running_var", "num_batches_tracked"))
            if (not i or (arm == "bn_lr" and bn)) and not torch.equal(val, data["actor"][key]):
                raise ValueError((file, key))
        hashes[file.name] = sha(file)
    return hashes


def evaluate(out, groups):
    for task in TASKS:
        if not all((out/f"test_{task}_{g}.json").exists() for g in groups):
            run_worker(out, task, *groups)


def run(seed, arm, smoke=False, validate=False, step=480):
    parent = BASE/"smoke" if smoke else BASE
    out = parent/f"{arm}_seed{seed}"
    cfg = config(seed, arm, smoke)
    print(out, cfg, flush=True)
    prepare(out, cfg)
    if not validate and not (out/f"{GROUP}.json").exists():
        run_worker(out, GROUP)
    hashes = audit(out, cfg)
    write_json(out/"audit.json", hashes)
    if not validate:
        evaluate(out, [GROUP])
        return
    for test in HELD:
        target = BASE/"validation"/f"{out.name}_{test}_i{step}"
        name = f"model_{step}.pt"
        prepare(target, dict(cfg, seed=test-10000, steps=step,
                             validation=dict(parent=out.name, sha256=hashes[name])))
        dest = target/GROUP/name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            shutil.copy2(out/GROUP/name, dest)
        if sha(dest) != hashes[name]:
            raise ValueError(dest)
        groups = ["source", GROUP] if (seed, arm) == PAIRS[0] and step == 480 else [GROUP]
        evaluate(target, groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dry-run", "smoke", "train", "validate", "all"])
    parser.add_argument("--step", type=int, choices=range(0,481,60), default=480)
    args = parser.parse_args()
    if args.mode == "dry-run":
        print(config(42, ARMS[0]), PAIRS, HELD)
        return
    if args.mode != "validate" and args.step != 480:
        parser.error("--step applies to validation only")
    preflight()
    BASE.mkdir(exist_ok=True)
    with (BASE/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode in ("smoke", "all"):
            for arm in ARMS:
                run(42, arm, smoke=True)
        if args.mode in ("train", "all"):
            for seed, arm in PAIRS:
                run(seed, arm)
        if args.mode in ("validate", "all"):
            for seed, arm in PAIRS:
                run(seed, arm, validate=True, step=args.step)


if __name__ == "__main__":
    main()
