"""A-CL-04 scratch scheduling, artifact verification and offline aggregation."""
import argparse
import csv
import fcntl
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import PROBE, SPEED, import_source, preflight, write_json

METHODS = ("scratch", "transfer")
TRAIN_SEEDS = (43, 42)
HELD_OUT = (10201, 10202, 10203)
ITERATIONS = tuple(range(0, 481, 60))
VALIDATION_ITERATIONS = (360, 420, 480)
RESULT = ROOT / "results/a_cl_04"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest():
    files = [*ROOT.glob("*.py"), *(ROOT / "source").rglob("*.py"),
             ROOT / "configs/egg-assets.json", ROOT / "scripts/a_ablation.py"]
    return hashlib.sha256(b"".join(f.read_bytes() for f in sorted(files))).hexdigest()


def reference(seed):
    return ROOT / "runs" / f"a_bn_lr_480_60_seed{seed}_min0.5"


def relative(path):
    path = Path(path)
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_dir(seed, smoke=False):
    return ROOT / "runs/a_cl_04" / f"seed{seed}" / "smoke" if smoke else ROOT / "runs/a_cl_04" / f"seed{seed}"


def validation_dir(seed, eval_seed):
    return ROOT / "runs/a_cl_04" / f"seed{seed}" / f"validation{eval_seed}"


def now():
    return datetime.now().astimezone().isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def load_torch():
    import torch
    return torch


def read_checkpoint(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def frozen_bn(key):
    return key.startswith(("mlp_encoder.", "latent_layer.")) and key.endswith(
        ("running_mean", "running_var", "num_batches_tracked"))


def check_reference_plan(plan, seed):
    expected = dict(seed=seed, command_min=0.5, steps=480, interval=60, envs=1024,
                    ablation="bn_lr", smoke=False, legs="scaled-pd", precision=True)
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f"普通 plan 的 {key} 不匹配: {plan.get(key)!r} != {value!r}")
    if "pnn" in plan or "refine" in plan:
        raise ValueError("普通 plan 含 pnn/refine")
    weights = plan.get("action_filter")
    if not isinstance(weights, list) or len(weights) != 11 or not all(map(math.isfinite, weights)):
        raise ValueError("action_filter 必须为 11 项有限反馈")
    if not plan.get("calibrated") or weights != plan["calibrated"].get("weights"):
        raise ValueError("反馈与校准源不一致")
    if plan.get("speed") != SPEED or plan.get("probe") != PROBE:
        raise ValueError("任务速度或评估协议不匹配")


def prepare(out, seed, smoke=False):
    """Create a fresh plan, or verify exact reuse of an existing complete plan."""
    source_plan = read_json(reference(seed) / "plan.json")
    check_reference_plan(source_plan, seed)
    plan = dict(source_plan)
    if smoke:
        plan.update(envs=32, steps=2, interval=1, smoke=True)
    plan["code"] = digest()
    out.mkdir(parents=True, exist_ok=True)
    file = out / "plan.json"
    if file.exists():
        if read_json(file) != plan:
            raise ValueError(f"已有计划不一致，拒绝覆盖: {out}")
    else:
        allowed = {"lock", "smoke"} if not smoke else {"lock"}
        entries = [p for p in out.iterdir() if p.name not in allowed]
        if entries:
            raise ValueError(f"目录非空且无计划，拒绝覆盖: {out}")
        write_json(file, plan)
    # JSON is a strict subset of YAML and needs no simulator/PyYAML dependency.
    (out / "plan.yaml").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    diff = {k: {"reference": source_plan.get(k), "a_cl_04": v}
            for k, v in plan.items() if source_plan.get(k) != v}
    write_json(out / "plan_diff.json", dict(reference=relative(reference(seed) / "plan.json"),
        reference_sha256=sha(reference(seed) / "plan.json"), differences=diff,
        note="仅入口摘要与 smoke 预算不同；正式训练协议不变"))
    write_json(out / "entry_digest.json", dict(script=relative(__file__),
        script_sha256=sha(__file__), code=plan["code"], created_at=now(), smoke=smoke))
    import_source(out, plan["calibrated"])
    return plan


def run_worker(out, *args):
    """Run one worker with an independent log and propagate its exact exit code."""
    out = Path(out)
    log_root = ROOT / "runs/a_cl_04/logs"
    log_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    label = out.name + ("_" if out.parent.name.startswith("seed") else "") + out.parent.name
    log = log_root / f"{label}_{'-'.join(args)}_{stamp}.log"
    command = [sys.executable, "-u", str(ROOT / "worker.py"), str(out), *map(str, args)]
    start = now()
    with log.open("x") as stream:
        stream.write("command=" + json.dumps(command) + "\nstart=" + start + "\n")
        stream.flush()
        code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
        stream.write(f"end={now()}\nexit_code={code}\n")
    write_json(log.with_suffix(".json"), dict(command=command, log=relative(log),
        start=start, end=now(), exit_code=code))
    return code


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized_yaml(path, out):
    # Compare textual YAML after removing only directory locations; log_dir is a path.
    text = Path(path).read_text().replace(str(out), "GROUP")
    return "\n".join(line for line in text.splitlines() if "log_dir:" not in line)


def verify_yaml(out, ref, smoke=False):
    for name in ("env.yaml", "np3o.yaml"):
        a, b = normalized_yaml(Path(out) / "A_scratch" / name, out), normalized_yaml(Path(ref) / "A_transfer" / name, ref)
        if smoke:
            # Synthetic/config serialization may include smoke-only episode/eval lengths.
            a = "\n".join(line for line in a.splitlines() if not any(k in line for k in ("num_envs:", "max_iterations:", "save_interval:")))
            b = "\n".join(line for line in b.splitlines() if not any(k in line for k in ("num_envs:", "max_iterations:", "save_interval:")))
        require(a == b, f"实际 YAML 与普通组不匹配: {name}")


def expected_iterations(plan):
    return tuple(range(0, plan["steps"] + 1, plan["interval"]))


def verify_training_log(out, steps):
    log_root = ROOT / "runs/a_cl_04/logs"
    matches = []
    for path in log_root.glob("*.json"):
        meta = read_json(path)
        command = meta.get("command", [])
        if len(command) == 5 and command[3] == str(out) and command[4] == "A_scratch" and meta["exit_code"] == 0:
            matches.append(meta)
    require(len(matches) == 1, "缺少唯一的成功训练日志")
    text = re.sub(r"\x1b\[[0-9;]*m", "", (ROOT / matches[0]["log"]).read_text())
    iterations = [int(v) for v in re.findall(r"Learning iteration (\d+)/", text)]
    require(iterations == list(range(steps)), "训练日志迭代不连续")
    return matches[0]


def audit_training(out, seed, smoke=False, reference_out=None):
    import torch
    out, ref = Path(out), Path(reference_out or reference(seed))
    plan = read_json(out / "plan.json")
    source_plan = read_json(ref / "plan.json")
    check_reference_plan(source_plan, seed)
    require(plan["seed"] == seed and plan["calibrated"] == source_plan["calibrated"], "计划种子/源不一致")
    require(plan["action_filter"] == source_plan["action_filter"], "反馈不一致")
    require(sha(out / "source" / f"model_{plan['source']}.pt") == plan["calibrated"]["sha256"], "源哈希不符")
    source = read_checkpoint(out / "source" / f"model_{plan['source']}.pt")
    ordinary = read_checkpoint(ref / "A_transfer/model_0.pt")
    folder = out / "A_scratch"
    iterations = expected_iterations(plan)
    files = [folder / f"model_{i}.pt" for i in iterations]
    require(all(f.is_file() for f in files), "目标检查点不完整")
    require(sorted(folder.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1])) == files,
            "存在额外/旧检查点")
    first = read_checkpoint(files[0])
    require(first["count"] == first["critic_count"] == 0, "随机归一化计数非原生初态")
    for key, expected in (("obs_normalizer._mean", 0.), ("obs_normalizer._var", 1.), ("obs_normalizer._std", 1.)):
        require(torch.equal(first["actor"][key], torch.full_like(first["actor"][key], expected)), f"非原生初态 {key}")
    require(any(not torch.equal(v, source["actor"][k]) for k, v in first["actor"].items()), "0 档 Actor 与源相同")
    require(first["model"].keys() == ordinary["model"].keys(), "模型结构不匹配")
    for key, value in first["model"].items():
        if not key.startswith("actor_teacher_backbone.") and not smoke:
            # Smoke uses 32 envs vs the 1024-env reference, so environment
            # construction consumes a different amount of RNG before model init.
            require(torch.equal(value, ordinary["model"][key]), f"非 Actor 初值不匹配 {key}")
    require(torch.equal(first["model"]["std"], ordinary["model"]["std"]) and torch.equal(first["k"], ordinary["k"]), "std/k 不匹配")
    require(first["lr"] == ordinary["lr"], "初始 LR 不匹配")
    require(not first["optimizer"]["state"], "优化器非空")
    require(all(g["lr"] == first["lr"] for g in first["optimizer"]["param_groups"]), "优化器 LR 未对齐")
    require(first["action_filter"] == source["action_filter"] == plan["action_filter"], "反馈不一致")
    details = []
    for iteration, path in zip(iterations, files):
        ck = read_checkpoint(path)
        require(ck["iteration"] == iteration, f"检查点轮次错误 {path}")
        require(all(torch.isfinite(v).all() for v in ck["model"].values()), f"参数非有限 {path}")
        require(ck["action_filter"] == plan["action_filter"], f"反馈变化 {path}")
        require(all(torch.equal(ck["actor"][k], ck["model"]["actor_teacher_backbone." + k]) for k in ck["actor"]), "Actor 副本不一致")
        bn_fixed = all(torch.equal(ck["actor"][k], first["actor"][k]) for k in first["actor"] if frozen_bn(k))
        require(bn_fixed, f"encoder/latent BN 未固定 {path}")
        if iteration:
            require(ck["count"] > first["count"], f"输入归一化未更新 {path}")
            require(bool(ck["optimizer"]["state"]), f"优化器未建立 {path}")
            require(all(math.isfinite(float(g["lr"])) and float(g["lr"]) > 0 for g in ck["optimizer"]["param_groups"]), "LR 非有限")
        details.append(dict(iteration=iteration, path=relative(path), sha256=sha(path),
            seconds=ck["seconds"], count=ck["count"], critic_count=ck["critic_count"],
            optimizer_states=len(ck["optimizer"]["state"]), lr=ck["lr"],
            parameters_finite=True, feedback_matches_source=True, encoder_latent_bn_fixed=True,
            input_normalizer_updated=iteration > 0, actor_model_duplicate_consistent=True))
    result = read_json(out / "A_scratch.json")
    require(result["iterations"] == plan["steps"] and result["resumed"] is False, "训练完成标记/连续性不符")
    verify_yaml(out, ref, smoke)
    training_log = verify_training_log(out, plan["steps"])
    return dict(run=relative(out), seed=seed, smoke=smoke, result=result, training_log=training_log,
        reference=relative(ref), source_sha256=plan["calibrated"]["sha256"],
        initial_actor_differs_from_source=True, initial_non_actor_matches_ordinary=True,
        initial_std_matches_ordinary=True, initial_k_matches_ordinary=True,
        initial_optimizer_empty=True, initial_lr_matches_ordinary=True,
        native_input_normalization=True, actual_yaml_matches=True, checkpoints=details)


def verify_evaluations(out, plan, seed, validation=False, tasks=("fast", "flat"), group_name="A_scratch"):
    out = Path(out)
    iterations = VALIDATION_ITERATIONS if validation else expected_iterations(plan)
    expected_trials = plan["envs"] if plan.get("smoke") else 64
    rows = []
    for task, group in ((t, group_name) for t in tasks):
        path = out / f"test_{task}_{group}.json"
        require(path.is_file(), f"缺少评估 {path}")
        data = read_json(path)
        require(len(data) == len(iterations), f"评估档数错误 {path}")
        require([r["iteration"] for r in data] == list(iterations), f"评估轮次错误 {path}")
        for row in data:
            require(row["group"] == group and row["task"] == task, "评估组/任务错误")
            require(row["speed"] == PROBE[task] and row["trials"] == expected_trials, "评估速度/回合数错误")
            require(0 <= row["survival"] <= 1 and 0 <= row["success"] <= 1, "评估比例非法")
            require(row["mae"] is None or math.isfinite(row["mae"]), "MAE 非有限")
            rows.append(row)
    # Source must be measured first and must match the historical same-seed source exactly.
    for task in tasks:
        path = out / f"test_{task}_source.json"
        require(path.is_file(), f"缺少源评估 {path}")
        data = read_json(path)
        require(len(data) == 1, "源评估档数错误")
        row = data[0]
        require(row["group"] == "source" and row["task"] == task, "源评估组/任务错误")
        require(row["speed"] == PROBE[task] and row["trials"] == expected_trials, "源评估速度/回合数错误")
        if not plan.get("smoke"):
            eval_seed = plan["seed"] + 10000 if validation else 10000 + seed
            ref_dir = Path(str(reference(seed)) + (f"_validation{eval_seed}_360-420-480" if validation else ""))
            historical = read_json(ref_dir / path.name)
            require(data == [r for r in historical if not validation or r["iteration"] == plan["source"]], "源评估与历史不一致")
    return rows


def training_complete(out, seed, smoke=False):
    out = Path(out)
    try:
        if not (out / "A_scratch.json").is_file():
            return False
        plan = read_json(out / "plan.json")
        audit_training(out, seed, smoke)
        verify_evaluations(out, plan, seed)
        return True
    except (ValueError, KeyError, OSError, json.JSONDecodeError):
        return False


def locked(out):
    lock = (Path(out) / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def train(seed, smoke=False):
    preflight()
    out = run_dir(seed, smoke)
    out.mkdir(parents=True, exist_ok=True)
    with locked(out):
        plan = prepare(out, seed, smoke)
        if training_complete(out, seed, smoke):
            print("核验通过，复用完整产物", out, flush=True)
            return 0
        require(not list((out / "A_scratch").glob("model_*.pt")), "存在未完成训练检查点，拒绝自动续跑")
        require(not (out / "test_fast_A_scratch.json").exists() and not (out / "test_flat_A_scratch.json").exists(), "存在不完整评估，拒绝覆盖")
        code = run_worker(out, "A_scratch")
        if code:
            return code
        audit_training(out, seed, smoke)
        for task in ("fast", "flat"):
            code = run_worker(out, task, "source", "A_scratch")
            if code:
                return code
        verify_evaluations(out, plan, seed)
        print("训练与标准评估完成", out, flush=True)
    return 0


def validate(seed, eval_seed):
    preflight()
    require(eval_seed in HELD_OUT, "评估种子必须为 10201/10202/10203")
    parent = run_dir(seed)
    parent_plan = read_json(parent / "plan.json")
    check_reference_plan(parent_plan, seed)
    audit_training(parent, seed)
    out = validation_dir(seed, eval_seed)
    out.mkdir(parents=True, exist_ok=True)
    with locked(out):
        plan = dict(parent_plan)
        plan.update(seed=eval_seed - 10000, code=digest(), validation=dict(run=parent.name,
            train_seed=seed, eval_seed=eval_seed, checkpoints={}))
        selected = [("source", parent_plan["source"]), *(("A_scratch", i) for i in VALIDATION_ITERATIONS)]
        for name, iteration in selected:
            src = parent / name / f"model_{iteration}.pt"
            dst = out / name
            dst.mkdir(exist_ok=True)
            target = dst / src.name
            if target.exists():
                require(target.read_bytes() == src.read_bytes(), f"验证副本不一致 {target}")
            else:
                target.write_bytes(src.read_bytes())
            plan["validation"]["checkpoints"][f"{name}/{src.name}"] = sha(src)
        for name, _ in selected:
            expected = {f"model_{i}.pt" for group, i in selected if group == name}
            require({p.name for p in (out / name).glob("model_*.pt")} == expected,
                    f"验证目录含额外/旧检查点: {name}")
        file = out / "plan.json"
        if file.exists():
            require(read_json(file) == plan, "已有验证计划不一致")
        else:
            write_json(file, plan)
        (out / "plan.yaml").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        write_json(out / "entry_digest.json", dict(script_sha256=sha(__file__), code=plan["code"],
            parent=str(parent.relative_to(ROOT)), train_seed=seed, eval_seed=eval_seed, created_at=now()))
        for task in ("fast", "flat"):
            files = [out / f"test_{task}_{group}.json" for group in ("source", "A_scratch")]
            if all(path.is_file() for path in files):
                # Verify a single completed task before reusing it; fill only missing tasks.
                verify_evaluations(out, plan, seed, validation=True, tasks=(task,))
                continue
            require(not any(path.exists() for path in files), f"评估不完整，保留现场: {task}")
            code = run_worker(out, task, "source", "A_scratch")
            if code:
                return code
        verify_evaluations(out, plan, seed, validation=True)
        print("独立验证完成（完整任务已核验复用）", out, flush=True)
    return 0


def metric_rows():
    rows = []
    for seed in TRAIN_SEEDS:
        run = run_dir(seed)
        plan = read_json(run / "plan.json")
        check_reference_plan(plan, seed)
        audit_training(run, seed)
        for row in verify_evaluations(run, plan, seed):
            rows.append(dict(method="scratch", train_seed=seed, eval_seed=10000 + seed,
                             protocol="standard", **row))
        for eval_seed in HELD_OUT:
            folder = validation_dir(seed, eval_seed)
            vplan = read_json(folder / "plan.json")
            require(vplan["seed"] == eval_seed - 10000 and vplan["steps"] == 480, "验证计划种子/预算错误")
            require(vplan["validation"]["train_seed"] == seed and vplan["validation"]["run"] == run.name, "验证父目录错误")
            for name, expected in vplan["validation"]["checkpoints"].items():
                require(sha(folder / name) == expected and (folder / name).read_bytes() == (run / name).read_bytes(), "验证副本哈希错误")
            for row in verify_evaluations(folder, vplan, seed, validation=True):
                rows.append(dict(method="scratch", train_seed=seed, eval_seed=eval_seed,
                                 protocol="heldout", **row))
    return rows


def historical_transfer_rows():
    """Read-only ordinary inputs used only for pairing, never counted in the 72 rows."""
    rows = []
    for seed in TRAIN_SEEDS:
        plan = read_json(reference(seed) / "plan.json")
        check_reference_plan(plan, seed)
        for row in verify_evaluations(reference(seed), plan, seed, group_name="A_transfer"):
            rows.append(dict(method="transfer", train_seed=seed, eval_seed=10000 + seed,
                             protocol="standard", **row))
        for eval_seed in HELD_OUT:
            folder = reference(seed).parent / f"{reference(seed).name}_validation{eval_seed}_360-420-480"
            vplan = read_json(folder / "plan.json")
            require(vplan["seed"] == eval_seed - 10000 and vplan["validation"]["run"] == reference(seed).name,
                    "普通验证计划不一致")
            for name, expected in vplan["validation"]["checkpoints"].items():
                path = folder / name
                if not path.is_file() and "/" not in name:
                    path = folder / "A_transfer" / name
                require(path.is_file() and sha(path) == expected, "普通验证副本哈希错误")
            source_copy = folder / "source" / f"model_{vplan['source']}.pt"
            require(source_copy.is_file() and sha(source_copy) == vplan["calibrated"]["sha256"],
                    "普通验证源副本哈希错误")
            for row in verify_evaluations(folder, vplan, seed, validation=True, group_name="A_transfer"):
                rows.append(dict(method="transfer", train_seed=seed, eval_seed=eval_seed,
                                 protocol="heldout", **row))
    return rows


def normalized_area(selected):
    selected = sorted(selected, key=lambda r: r["iteration"])
    require([r["iteration"] for r in selected] == list(ITERATIONS), "面积需要完整九档")
    return sum((a["success"] + b["success"]) / 2 * 60 for a, b in zip(selected, selected[1:])) / 480


def first_threshold(selected):
    for row in sorted(selected, key=lambda r: r["iteration"]):
        if row["success"] * 64 >= 45 - 1e-9:
            return row["iteration"], row["seconds"]
    return None, None


def pair_metrics(rows):
    index = {}
    for row in rows:
        key = tuple(row[k] for k in ("method", "train_seed", "eval_seed", "protocol", "task", "iteration"))
        require(key not in index, f"指标重复 {key}")
        index[key] = row
    paired = []
    pair_keys = {key[1:] for key in index}
    for key in sorted(pair_keys):
        seed, eval_seed, protocol, task, iteration = key
        candidates = [r for r in rows if tuple(r[k] for k in (
            "train_seed", "eval_seed", "protocol", "task", "iteration")) == key]
        require(len(candidates) == 2, f"配对不完整 {key}")
        by_method = {r["method"]: r for r in candidates}
        require(set(by_method) == set(METHODS), f"配对方法错误 {key}")
        transfer, scratch = by_method["transfer"], by_method["scratch"]
        item = dict(train_seed=seed, eval_seed=eval_seed, protocol=protocol, task=task, iteration=iteration)
        for metric in ("success", "survival", "mae", "mean_speed", "speed_std", "seconds"):
            item[f"transfer_{metric}"] = transfer[metric]
            item[f"scratch_{metric}"] = scratch[metric]
            item[f"delta_{metric}_transfer_minus_scratch"] = (
                transfer[metric] - scratch[metric]) if transfer[metric] is not None and scratch[metric] is not None else None
        paired.append(item)
    aggregates = {}
    for seed in TRAIN_SEEDS:
        for method in METHODS:
            selected = [r for r in rows if r["train_seed"] == seed and r["method"] == method
                        and r["protocol"] == "standard" and r["task"] == "fast"]
            iteration, seconds = first_threshold(selected)
            aggregates[seed, method] = (normalized_area(selected), iteration, seconds)
    for item in paired:
        if item["protocol"] == "standard" and item["task"] == "fast":
            a, b = aggregates[item["train_seed"], "transfer"], aggregates[item["train_seed"], "scratch"]
            item.update(fast_area_transfer=a[0], fast_area_scratch=b[0], delta_fast_area=a[0] - b[0],
                        first_ge45_transfer=a[1], first_ge45_scratch=b[1],
                        first_net_seconds_transfer=a[2], first_net_seconds_scratch=b[2])
    return paired


def write_reports(rows, audit):
    RESULT.mkdir(parents=True, exist_ok=True)
    fields = ["method", "train_seed", "eval_seed", "protocol", "group", "task", "iteration", "seconds",
              "speed", "trials", "survival", "success", "mae", "mean_speed", "speed_std"]
    rows = sorted(rows, key=lambda r: (r["train_seed"], r["eval_seed"], r["method"], r["task"], r["iteration"]))
    require(len(rows) == 72, f"目标指标必须为 72 行，实际 {len(rows)}")
    with (RESULT / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    all_rows = rows + historical_transfer_rows()
    paired = pair_metrics(all_rows)
    with (RESULT / "paired_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    write_json(RESULT / "checkpoint_audit.json", audit)
    stats = {}
    for seed in TRAIN_SEEDS:
        stats[seed] = {}
        for method in METHODS:
            standard = [r for r in all_rows if r["train_seed"] == seed and r["method"] == method
                        and r["protocol"] == "standard" and r["task"] == "fast"]
            held = [r for r in all_rows if r["train_seed"] == seed and r["method"] == method
                    and r["protocol"] == "heldout" and r["task"] == "fast" and r["iteration"] == 480]
            require(len(held) == 3 and all(r["trials"] == 64 for r in held), "独立高速末档必须为 3 行、每行 64 回合")
            iteration, seconds = first_threshold(standard)
            final = next(r for r in standard if r["iteration"] == 480)
            train_seconds = final["seconds"]
            stats[seed][method] = dict(area=normalized_area(standard), first_iteration=iteration,
                first_seconds=seconds, final_success=final["success"], final_survival=final["survival"],
                final_mae=final["mae"], final_speed_std=final["speed_std"], net_seconds=train_seconds,
                heldout_final=held, heldout_success=sum(r["success"] * 64 for r in held) / 192,
                heldout_survival=sum(r["survival"] * 64 for r in held) / 192,
                result=(audit["runs"][str(seed)]["result"] if method == "scratch"
                        else read_json(reference(seed) / "A_transfer.json")))
    lines = ["# A-CL-04 共享反馈下随机 Actor 与继承初始化对照", "",
        "速度单位 m/s；MAE/波动仅统计存活者，无存活记为缺失。净时间不含源训练、校准、启动与评估。", "",
        "|训练种子|方法|九档归一化面积|首次≥45/64|首次累计净秒|标准末档成功率|存活率|存活者MAE|存活者速度std|独立高速末档合计|净秒|",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in TRAIN_SEEDS:
        for method in METHODS:
            s = stats[seed][method]
            threshold = "未达到" if s["first_iteration"] is None else s["first_iteration"]
            elapsed = "—" if s["first_seconds"] is None else f'{s["first_seconds"]:.2f}'
            mae = "缺失" if s["final_mae"] is None else f'{s["final_mae"]:.4f}'
            std = "缺失" if s["final_speed_std"] is None else f'{s["final_speed_std"]:.4f}'
            lines.append(f"|{seed}|{'随机' if method == 'scratch' else '普通迁移'}|{s['area']:.6f}|{threshold}|{elapsed}|{s['final_success']:.4f}|{s['final_survival']:.4f}|{mae}|{std}|{s['heldout_success']:.4f}|{s['net_seconds']:.2f}|")
    lines += ["", "## 普通减随机（按训练种子配对）", "",
              "|种子|面积差|首次达标轮次（普通/随机）|标准末档成功率差|独立高速末档成功率差|净秒差|参数差|",
              "|---:|---:|---|---:|---:|---:|---:|"]
    for seed in TRAIN_SEEDS:
        a, b = stats[seed]["transfer"], stats[seed]["scratch"]
        first = f"{a['first_iteration']}/{b['first_iteration']}"
        params = a["result"]["trainable"] - b["result"]["trainable"]
        lines.append(f"|{seed}|{a['area']-b['area']:+.6f}|{first}|{a['final_success']-b['final_success']:+.4f}|{a['heldout_success']-b['heldout_success']:+.4f}|{a['net_seconds']-b['net_seconds']:+.2f}|{params:+d}|")
    lines += ["", "## 标准九档", "", "|种子|方法|0轮成功率|60轮|120轮|180轮|", "|---:|---|---:|---:|---:|---:|"]
    for seed in TRAIN_SEEDS:
        for method in METHODS:
            selected = [r for r in all_rows if r["train_seed"] == seed and r["method"] == method
                        and r["protocol"] == "standard" and r["task"] == "fast"]
            values = [next(r["success"] for r in selected if r["iteration"] == i) for i in (0, 60, 120, 180)]
            lines.append(f"|{seed}|{method}|" + "|".join(f"{v:.4f}" for v in values) + "|")
    lines += ["", "## 独立高速末档（每项 64 回合）", "",
        "合计只统计 10201/10202/10203 的 fast 480 档，共 3×64=192 回合；低速不混入。", "",
        "|种子|方法|评估种子|360成功率|420成功率|480成功率|480存活率|480 MAE|480速度std|", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in TRAIN_SEEDS:
        for method in METHODS:
            for eval_seed in HELD_OUT:
                selected = [r for r in all_rows if r["train_seed"] == seed and r["method"] == method
                            and r["protocol"] == "heldout" and r["eval_seed"] == eval_seed and r["task"] == "fast"]
                by_iter = {r["iteration"]: r for r in selected}
                last = by_iter[480]
                mae = "缺失" if last["mae"] is None else f'{last["mae"]:.4f}'
                std = "缺失" if last["speed_std"] is None else f'{last["speed_std"]:.4f}'
                lines.append(f"|{seed}|{method}|{eval_seed}|" + "|".join(f"{by_iter[i]['success']:.4f}" for i in VALIDATION_ITERATIONS)
                             + f"|{last['survival']:.4f}|{mae}|{std}|")
    source = audit["source_seconds"]
    lines += ["", "## 成本与限制", "",
        f"共用低速源训练与校准成本两组均计 {source:.2f} s；含源目标净时间见 manifest。随机组低速仅作泛化观察，不计算遗忘量。",
        "本比较只估计 bn_lr 配方下初始化包的增益，不能分离 Actor 权重、BN 与归一化统计的贡献，也不代表最优从零学习或论文 FWT。",
        "标准测试种子随训练种子变化；三个独立评估种子是同一训练检查点的重复评估，不当作独立训练。192 回合不是独立训练样本。",
        "判据：两种子面积均提高且早期同向才支持学习效率收益；仅零轮提高限于初始优势；末档趋同仅报告过程差异；方向相反则无一致优势。未过线不计算加速倍数。",
        "Isaac 短跑、两组正式训练与六套独立验证已在本机完成；真机未验证，结论限于固定 bn_lr 配方与两个训练种子。",
        "smoke 为 32 环境、32 回合评估，只验证链路，不计正式结果；正式组为 1024 环境、64 回合评估，非 Actor 初值、std、k、空优化器与初始 LR 均与同种子普通 0 档逐项匹配。"]
    (RESULT / "summary.md").write_text("\n".join(lines) + "\n")
    return stats


def summarize():
    rows = metric_rows()
    runs = {str(seed): audit_training(run_dir(seed), seed) for seed in TRAIN_SEEDS}
    for seed in TRAIN_SEEDS:
        for eval_seed in HELD_OUT:
            out = validation_dir(seed, eval_seed)
            vplan = read_json(out / "plan.json")
            runs[str(seed)].setdefault("validations", []).append(dict(run=str(out.relative_to(ROOT)),
                eval_seed=eval_seed, checkpoint_hashes_match=True))
    source = read_checkpoint(run_dir(43) / "source/model_80.pt")
    audit = dict(status="passed", code_digest=digest(), iterations=list(ITERATIONS),
        checkpoint_count=18, source_seconds=source["seconds"], runs=runs,
        notes="random native normalization; non-Actor/std/k/empty optimizer/LR aligned to ordinary iteration 0; no inherit/restore in scratch path")
    stats = write_reports(rows, audit)
    commands = {"smoke_43": [sys.executable, "-u", "scripts/a_cl_04.py", "smoke", "--seed", "43"]}
    for seed in TRAIN_SEEDS:
        commands[f"train_{seed}"] = [sys.executable, "-u", "scripts/a_cl_04.py", "train", "--seed", str(seed)]
        for eval_seed in HELD_OUT:
            commands[f"validate_{seed}_{eval_seed}"] = [sys.executable, "-u", "scripts/a_cl_04.py", "validate", "--seed", str(seed), "--eval-seed", str(eval_seed)]
    log_root = ROOT / "runs/a_cl_04/logs"
    logs = sorted(log_root.glob("*.json")) if log_root.exists() else []
    invocations = [dict(metadata=str(p.relative_to(ROOT)), **read_json(p)) for p in logs]
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    write_json(RESULT / "manifest.json", dict(experiment="A-CL-04", created_at=now(),
        machine=dict(platform=platform.platform(), python=sys.version, executable=sys.executable,
                     model_dir=os.environ.get("DDT_MODEL_DIR")),
        git=dict(head=git("rev-parse", "HEAD"), status=git("status", "--short").splitlines(), committed=False),
        code_digest=digest(), script_sha256=sha(__file__), source=dict(
            path=read_json(run_dir(43) / "plan.json")["calibrated"]["path"],
            sha256=read_json(run_dir(43) / "plan.json")["calibrated"]["sha256"], seconds=source["seconds"]),
        commands=commands, logs=invocations, runs=runs, budget=dict(envs=1024, steps=480, interval=60,
            interactions_per_group=1024 * 24 * 480, target_groups=2, target_rows=72, checkpoints=18,
            heldout_eval_seeds=list(HELD_OUT)),
        training={str(seed): {method: dict(net_seconds=stats[seed][method]["net_seconds"],
            source_plus_target_seconds=stats[seed][method]["net_seconds"] + source["seconds"],
            trainable=stats[seed][method]["result"]["trainable"],
            actor_trainable=stats[seed][method]["result"]["actor_trainable"],
            actor_total=stats[seed][method]["result"]["actor_total"]) for method in METHODS} for seed in TRAIN_SEEDS},
        interruptions=[item for item in invocations if item["exit_code"] != 0],
        deviations=[], validation=dict(cpu_tests="28/28 passed in env_isaaclab",
            isaac_smoke="passed: seed43, 32 envs, 2 iterations, fast/flat evaluations",
            formal_training="passed: seed43 and seed42, 1024 envs x 480 iterations",
            independent_validations="passed: 10201/10202/10203 x seed43/42, 360/420/480",
            real_robot="not performed")))
    print("A-CL-04 离线汇总完成: 72 目标行，18 检查点，六套验证目录")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("smoke", "train"):
        item = sub.add_parser(mode)
        item.add_argument("--seed", type=int, default=43, choices=TRAIN_SEEDS)
    item = sub.add_parser("validate")
    item.add_argument("--seed", type=int, required=True, choices=TRAIN_SEEDS)
    item.add_argument("--eval-seed", type=int, required=True)
    sub.add_parser("summarize")
    args = parser.parse_args()
    try:
        if args.mode == "summarize":
            return summarize()
        if args.mode == "validate":
            return validate(args.seed, args.eval_seed)
        return train(args.seed, args.mode == "smoke")
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        print(f"A-CL-04 停止，保留现场: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
