"""Offline audit and aggregation for the strict seed43 A-CL-01 comparison."""
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "source/ddt_lab"))
from a_ablation import digest
from transfer import read

OUT = ROOT / "results/a_cl_01"
SOURCE = ROOT / "runs/calibrate_r80_25c91dd793_seed742/source/model_80.pt"
RUNS = {
    "transfer": ROOT / "runs/a_bn_lr_480_60_seed43_min0.5",
    "pnn_r4": ROOT / "runs/a_bn_lr_480_60_seed43_pnn_r4_l4_min0.5",
}
SEED42 = ROOT / "runs/a_bn_lr_480_60_seed42_min0.5"
PNN42 = ROOT / "runs/a_bn_lr_480_60_seed42_pnn_r4_l4_min0.5"
EXPECTED_CODE = "32c113c322e098377c82ca63e614af7f0ab7fd484478d09c48b9e9310f5c3f09"
EXPECTED_SOURCE = "4bee4bd1556d0529f133f774f6bac889a2c51efb6b3e2120de92c326840f1c42"
ITERATIONS = list(range(0, 481, 60))
HELD_OUT = (10201, 10202, 10203)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def equal(a, b):
    return torch.equal(a, b)


def frozen_bn(key):
    return key.startswith(("mlp_encoder.", "latent_layer.")) and key.endswith(
        ("running_mean", "running_var", "num_batches_tracked"))


def source_target_key(key):
    direct = "target." + key
    prefix, _, parameter = key.rpartition(".")
    wrapped = f"target.{prefix}.base.{parameter}"
    return direct, wrapped


def load_rows(run):
    rows = []
    for path in sorted(run.glob("test_*.json")):
        task, _, group = path.stem.removeprefix("test_").partition("_")
        for row in json.loads(path.read_text()):
            assert row["group"] == group and row["task"] == task
            rows.append(row)
    return rows


def validate_csv(run):
    rows = load_rows(run)
    with (run / "metrics.csv").open(newline="") as file:
        written = list(csv.DictReader(file))
    assert len(rows) == len(written)
    numeric = {"iteration", "seconds", "speed", "trials", "survival", "success", "mae", "mean_speed", "speed_std"}
    identity = lambda r: (r["group"], r["task"], int(r["iteration"]))
    saved_by_key = {identity(row): row for row in written}
    assert len(saved_by_key) == len(written)
    for raw in rows:
        saved = saved_by_key[identity(raw)]
        assert raw.keys() == saved.keys()
        for key, value in raw.items():
            if key in numeric and value is not None:
                assert float(saved[key]) == float(value), (run, key, value, saved[key])
            elif key in numeric:
                assert saved[key] == ""
            else:
                assert saved[key] == value
    return len(rows)


def normalized_plan(run):
    plan = json.loads((run / "plan.json").read_text())
    plan.pop("seed")
    return plan


def audit_run(method, run, source):
    plan = json.loads((run / "plan.json").read_text())
    assert normalized_plan(run) == normalized_plan(SEED42 if method == "transfer" else PNN42)
    assert plan["code"] == EXPECTED_CODE and plan["seed"] == 43
    assert plan["command_min"] == 0.5 and plan["steps"] == 480 and plan["interval"] == 60
    assert plan["envs"] == 1024 and not plan["smoke"]
    assert sha(run / "source/model_80.pt") == EXPECTED_SOURCE
    files = [run / "A_transfer" / f"model_{i}.pt" for i in ITERATIONS]
    assert all(path.is_file() for path in files)
    checkpoints = [read(path) for path in files]
    first, final = checkpoints[0], checkpoints[-1]
    result = json.loads((run / "A_transfer.json").read_text())
    assert result["iterations"] == 480 and not result["resumed"]
    assert all(ck["iteration"] == i for ck, i in zip(checkpoints, ITERATIONS))
    assert all(ck["action_filter"] == plan["action_filter"] == source["action_filter"] for ck in checkpoints)
    assert first["lr"] == 1e-5 and all(ck["lr"] > 0 and math.isfinite(ck["lr"]) for ck in checkpoints)
    assert all(ck["optimizer"]["param_groups"][0]["lr"] == ck["lr"] for ck in checkpoints)
    assert first["critic_count"] == 0 and not first["optimizer"]["state"]
    assert all(ck["optimizer"]["state"] for ck in checkpoints[1:])
    assert all(torch.isfinite(value).all() for ck in checkpoints for value in ck["model"].values())
    assert first["count"] == source["count"] and final["count"] > first["count"]
    assert final["critic_count"] > 0
    for ck in checkpoints:
        for key, value in ck["actor"].items():
            assert equal(value, ck["model"]["actor_teacher_backbone." + key])
        for key, value in source["actor"].items():
            if frozen_bn(key):
                target = ("target." if method == "pnn_r4" else "") + key
                assert equal(value, ck["actor"][target]), (method, ck["iteration"], key)
    details = []
    for path, ck in zip(files, checkpoints):
        item = dict(iteration=ck["iteration"], path=str(path.relative_to(ROOT)), sha256=sha(path),
                    seconds=ck["seconds"], count=ck["count"], critic_count=ck["critic_count"],
                    optimizer_states=len(ck["optimizer"]["state"]), parameters_finite=True,
                    feedback_matches_source=True, encoder_latent_bn_fixed=True,
                    actor_model_duplicate_consistent=True)
        if method == "transfer":
            if ck["iteration"] == 0:
                assert all(equal(value, ck["actor"][key]) for key, value in source["actor"].items())
            item["actor_initial_equals_source"] = ck["iteration"] == 0
        else:
            assert all(equal(value, ck["actor"]["parent." + key]) for key, value in source["actor"].items())
            for key, value in source["actor"].items():
                if ck["iteration"] > 0 and (key.startswith("obs_normalizer.") or
                        (key.startswith("projector.") and key.endswith(("running_mean", "running_var", "num_batches_tracked")))):
                    continue
                direct, wrapped = source_target_key(key)
                actual = direct if direct in ck["actor"] else wrapped
                assert equal(value, ck["actor"][actual]), (ck["iteration"], key)
            adapter_b = [key for key in first["actor"] if key.endswith((".update.b", ".lateral.b"))]
            assert adapter_b and all(torch.count_nonzero(first["actor"][key]) == 0 for key in adapter_b)
            assert all(any(torch.count_nonzero(ck["actor"][key]) for key in adapter_b if ".lateral." in key)
                       for ck in checkpoints[1:])
            assert all(any(torch.count_nonzero(ck["actor"][key]) for key in adapter_b if ".update." in key)
                       for ck in checkpoints[1:])
            item.update(parent_equals_source=True, target_initial_function_equals_source=True,
                        base_weights_frozen=True, old_column_unchanged=True,
                        lateral_increment_nonzero=ck["iteration"] > 0,
                        lora_increment_nonzero=ck["iteration"] > 0,
                        zero_initialized_adapter_outputs=ck["iteration"] == 0,
                        projector_bn_not_frozen=True)
        details.append(item)
    return dict(method=method, run=str(run.relative_to(ROOT)), result=result,
                model_480_sha256=sha(files[-1]), checkpoints=details,
                standard_json_csv_rows=validate_csv(run))


FORGETTING_KEY = ("train_seed", "method", "protocol", "eval_seed", "group", "task", "iteration")


def build_forgetting(rows):
    """Derive the table from a fully qualified, duplicate-checked row index."""
    index = {}
    for row in rows:
        key = tuple(row[field] for field in FORGETTING_KEY)
        assert key not in index, f"Duplicate forgetting-metric input: {key}"
        index[key] = row

    def get(train_seed, method, protocol, eval_seed, group, task, iteration):
        key = (train_seed, method, protocol, eval_seed, group, task, iteration)
        assert key in index, f"Missing forgetting-metric input: {key}"
        return index[key]

    forgetting = []
    for train_seed in (42, 43):
        for protocol, eval_seed in (("standard", 10000 + train_seed), *(("heldout", s) for s in HELD_OUT)):
            for method in ("transfer", "pnn_r4"):
                def target(group, task):
                    return get(train_seed, method, protocol, eval_seed, group, task, 480)
                def source(task):
                    return get(train_seed, method, protocol, eval_seed, "source", task, 80)
                low, old = source("flat"), target("A_retained" if method == "pnn_r4" else "A_transfer", "flat")
                high, source_high = target("A_transfer", "fast"), source("fast")
                aa2 = (old["success"] + high["success"]) / 2
                aia2 = (low["success"] + aa2) / 2
                forgetting.append(dict(train_seed=train_seed, method=method, protocol=protocol, eval_seed=eval_seed,
                    iteration=480, L_source_low=low["success"], O_old_task=old["success"], H_fast=high["success"],
                    AA2=aa2, AIA2=aia2, FM2=low["success"] - old["success"], BWT2=old["success"] - low["success"],
                    new_column_low=target("A_transfer", "flat")["success"], source_fast_zero_shot=source_high["success"],
                    source_low_survival=low["survival"], old_task_survival=old["survival"], fast_survival=high["survival"]))
    return forgetting


def main():
    assert digest() == EXPECTED_CODE
    assert sha(SOURCE) == EXPECTED_SOURCE
    source = read(SOURCE)
    runs = {method: audit_run(method, run, source) for method, run in RUNS.items()}
    ft0, pn0 = (read(run / "A_transfer/model_0.pt") for run in RUNS.values())
    for key, value in ft0["model"].items():
        if not key.startswith("actor_teacher_backbone."):
            assert equal(value, pn0["model"][key]), key
    assert equal(ft0["model"]["std"], pn0["model"]["std"]) and equal(ft0["k"], pn0["k"])
    assert ft0["critic_count"] == pn0["critic_count"] == 0
    assert ft0["count"] == pn0["count"] == source["count"]
    audit = dict(status="passed", code_digest=digest(), source_sha256=sha(SOURCE),
                 iterations=ITERATIONS, checkpoint_count=18, runs=runs,
                 initial_non_actor_models_match=True, initial_policy_function_equals_source=True,
                 pnn_initial_equality="structural: parent and all target base/source tensors equal; all update/lateral output factors zero",
                 feedback_application="single shared 11-parameter filter; all checkpoints equal source/plan",
                 notes="projector BN is intentionally outside the frozen encoder/latent BN set")
    dump(OUT / "checkpoint_audit.json", audit)

    all43 = []
    for method, run in RUNS.items():
        for row in load_rows(run):
            all43.append(dict(train_seed=43, method=method, eval_seed=10043, protocol="standard", **row))
        for seed in HELD_OUT:
            validation = ROOT / "runs" / f"{run.name}_validation{seed}_360-420-480"
            vplan = json.loads((validation / "plan.json").read_text())
            assert vplan["validation"]["run"] == run.name
            for name, expected in vplan["validation"]["checkpoints"].items():
                assert sha(validation / "A_transfer" / name) == expected
                assert (validation / "A_transfer" / name).read_bytes() == (run / "A_transfer" / name).read_bytes()
            count = validate_csv(validation)
            for row in load_rows(validation):
                assert row["group"] == "source" or row["iteration"] in (360, 420, 480)
                all43.append(dict(train_seed=43, method=method, eval_seed=seed, protocol="heldout", **row))
            audit["runs"][method].setdefault("validations", []).append(dict(
                eval_seed=seed, run=str(validation.relative_to(ROOT)), json_csv_rows=count,
                checkpoint_hashes_match=True))
    fields = ["train_seed", "method", "eval_seed", "protocol", "group", "task", "iteration", "seconds",
              "speed", "trials", "survival", "success", "mae", "mean_speed", "speed_std"]
    with (OUT / "metrics_seed43.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all43)
    dump(OUT / "checkpoint_audit.json", audit)

    with (ROOT / "results/a_pnn/strict_metrics.csv").open(newline="") as file:
        old = list(csv.DictReader(file))
    for row in old:
        row["train_seed"] = 42
        row["eval_seed"] = int(row["eval_seed"])
        row["method"] = "pnn_r4" if row["method"] == "lora_pnn" else "transfer"
        row["protocol"] = "standard" if row["eval_seed"] in (10042, 10043) else "heldout"
        for key in ("iteration", "trials"):
            row[key] = int(row[key])
        for key in ("seconds", "speed", "survival", "success", "mae", "mean_speed", "speed_std"):
            row[key] = float(row[key]) if row[key] else None
    combined = old + all43
    key = lambda r: (r["protocol"], r["method"], r["group"], r["task"], r["iteration"],
                     None if r["protocol"] == "standard" else r["eval_seed"])
    index = {}
    for row in combined:
        index.setdefault(key(row), {})[row["train_seed"]] = row
    comparisons = []
    pairs = [item for item in index.values() if set(item) == {42, 43}]
    for item in sorted(pairs, key=lambda r: (r[42]["protocol"], r[42]["method"], r[42]["group"],
                                            r[42]["task"], r[42]["iteration"], r[42]["eval_seed"])):
        a, b = item[42], item[43]
        row = dict(protocol=a["protocol"], method=a["method"], group=a["group"], task=a["task"],
                   iteration=a["iteration"], eval_seed_42=a["eval_seed"], eval_seed_43=b["eval_seed"])
        for metric in ("survival", "success", "mae", "mean_speed", "speed_std"):
            row[f"{metric}_seed42"] = a[metric]
            row[f"{metric}_seed43"] = b[metric]
            row[f"delta_{metric}_43_minus_42"] = (b[metric] - a[metric]) if a[metric] is not None and b[metric] is not None else None
        comparisons.append(row)
    with (OUT / "comparison_seed42_seed43.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    forgetting = build_forgetting(combined)
    with (OUT / "forgetting_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(forgetting[0]))
        writer.writeheader()
        writer.writerows(forgetting)

    def log_time(path, prefix):
        text = path.read_text()
        pattern = rf"^{prefix}[^=\n]*=(.+)$" if prefix in ("start", "end") else rf"^{prefix}=(.+)$"
        match = re.search(pattern, text, re.MULTILINE)
        assert match, (path, prefix)
        return match.group(1)
    train_times = {}
    for method, stem in (("transfer", "ft"), ("pnn_r4", "pnn")):
        path = ROOT / f"runs/a_cl_01_logs/{stem}.log"
        train_times[method] = dict(start=log_time(path, f"start_{stem}"), end=log_time(path, f"end_{stem}"),
                                   wall_seconds=(datetime.fromisoformat(log_time(path, f"end_{stem}")) -
                                                 datetime.fromisoformat(log_time(path, f"start_{stem}"))).total_seconds(),
                                   target_net_seconds=runs[method]["result"]["seconds"],
                                   source_plus_target_seconds=source["seconds"] + runs[method]["result"]["seconds"])
    eval_times = []
    for method, run in RUNS.items():
        for seed in HELD_OUT:
            path = ROOT / f"runs/a_cl_01_logs/{run.name}_{seed}.log"
            start, end = log_time(path, "start"), log_time(path, "end")
            eval_times.append(dict(method=method, eval_seed=seed, log=str(path.relative_to(ROOT)), start=start, end=end,
                                   wall_seconds=(datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()))
    asset_root = Path(os.environ["DDT_MODEL_DIR"])
    assets = json.loads((ROOT / "configs/egg-assets.json").read_text())
    assert all(sha(asset_root / name) == expected for name, expected in assets.items())
    manifest = dict(
        experiment="A-CL-01", status="completed", created_at=datetime.now().astimezone().isoformat(),
        machine=dict(platform=platform.platform(), gpu=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()),
        environment=dict(python=sys.executable, python_version=platform.python_version(), torch=torch.__version__,
                         cuda=torch.version.cuda, ddt_lab=str(ROOT / "source/ddt_lab"), model_dir=str(asset_root)),
        git=dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 pre_run_status=[" M AI_TODO.md", " M HANDOFF.md"],
                 final_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
                 committed=False),
        code_digest=digest(), source=dict(path=str(SOURCE.relative_to(ROOT)), sha256=sha(SOURCE), seconds=source["seconds"]),
        assets={name: dict(sha256=expected, verified=True) for name, expected in assets.items()},
        cpu_tests="13/13 passed", isaac_smoke="existing strict protocol smoke reused; not rerun",
        commands=dict(
            transfer="python -u scripts/a_ablation.py train --variant bn_lr --command-min 0.5 --steps 480 --interval 60 --seed 43",
            pnn="python -u scripts/a_ablation.py train --variant bn_lr --command-min 0.5 --pnn-rank 4 --lateral-rank 4 --steps 480 --interval 60 --seed 43",
            validate="python -u scripts/a_ablation.py validate --run <run> --eval-seed <10201|10202|10203> --checkpoints 360 420 480"),
        training=train_times, evaluations=eval_times,
        runs={method: dict(path=str(run.relative_to(ROOT)), plan_sha256=sha(run / "plan.json"),
                           model_480_sha256=sha(run / "A_transfer/model_480.pt"),
                           trainable=result["trainable"], actor_trainable=result["actor_trainable"],
                           actor_total=result["actor_total"], interactions=1024 * 24 * 480)
              for method, run in RUNS.items() for result in [json.loads((run / "A_transfer.json").read_text())]},
        interruptions=[], deviations=["None; both groups trained continuously from iteration 0 to 480."],
        audit=dict(checkpoint_audit=str((OUT / "checkpoint_audit.json").relative_to(ROOT)), status="passed",
                   validations=6, json_csv_consistency=True, validation_weight_hashes=True),
        limitations=["Single additional training seed; cannot isolate restart effects or LoRA causality.",
                     "Simulation only; no real-robot validation."])
    dump(OUT / "manifest.json", manifest)
    print("A-CL-01 audit passed; wrote checkpoint_audit.json, metrics_seed43.csv, comparison_seed42_seed43.csv, forgetting_metrics.csv, manifest.json")


if __name__ == "__main__":
    main()
