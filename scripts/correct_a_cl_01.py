"""Regenerate only the corrected offline table and errata; never call audit main."""
import csv
import hashlib
import json
from pathlib import Path

from audit_a_cl_01 import ROOT, OUT, RUNS, SEED42, PNN42, HELD_OUT, build_forgetting

FIELDS = ["train_seed", "method", "protocol", "eval_seed", "iteration", "L_source_low",
          "O_old_task", "H_fast", "AA2", "AIA2", "FM2", "BWT2", "new_column_low",
          "source_fast_zero_shot", "source_low_survival", "old_task_survival", "fast_survival"]


def typed_csv(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("train_seed", "eval_seed", "iteration"):
            if key in row:
                row[key] = int(row[key])
        for key in set(row) - {"train_seed", "method", "protocol", "eval_seed", "iteration",
                               "group", "task"}:
            row[key] = float(row[key]) if row[key] else None
    return rows


def load_inputs():
    old = typed_csv(ROOT / "results/a_pnn/strict_metrics.csv")
    rows = []
    for row in old:
        row["train_seed"] = 42
        row["method"] = "pnn_r4" if row["method"] == "lora_pnn" else "transfer"
        row["protocol"] = "standard" if row["eval_seed"] in (10042, 10043) else "heldout"
        rows.append(row)
    rows.extend(typed_csv(OUT / "metrics_seed43.csv"))
    return rows


def verify_json(rows):
    index = {(r["train_seed"], r["method"], r["protocol"], r["eval_seed"], r["group"],
              r["task"], r["iteration"]): r for r in rows}
    assert len(index) == len(rows)
    checked = 0
    for train_seed, runs in ((42, {"transfer": SEED42, "pnn_r4": PNN42}),
                             (43, dict(RUNS))):
        for method, run in runs.items():
            locations = [(run, "standard", 10000 + train_seed)]
            locations += [(ROOT / "runs" / f"{run.name}_validation{seed}_360-420-480", "heldout", seed)
                          for seed in HELD_OUT]
            for directory, protocol, eval_seed in locations:
                for path in directory.glob("test_*.json"):
                    task, _, group = path.stem.removeprefix("test_").partition("_")
                    for raw in json.loads(path.read_text()):
                        key = (train_seed, method, protocol, eval_seed, group, task, raw["iteration"])
                        row = index[key]
                        for field, value in raw.items():
                            if isinstance(value, (int, float)):
                                assert row[field] == value, (key, field, row[field], value)
                            else:
                                assert row[field] == value
                        checked += 1
    assert checked == len(rows)
    return checked


def main():
    rows = load_inputs()
    checked = verify_json(rows)
    corrected = build_forgetting(rows)
    assert len(corrected) == 16
    with (OUT / "forgetting_metrics.csv").open(newline="") as file:
        original = list(csv.DictReader(file))
    key = lambda r: (int(r["train_seed"]), r["method"], r["protocol"], int(r["eval_seed"]))
    before = {key(r): r for r in original}
    after = {key(r): r for r in corrected}
    assert before.keys() == after.keys() and len(original) == 16
    changes = []
    for identity in before:
        for field in FIELDS[4:]:
            a, b = before[identity][field], after[identity][field]
            if float(a) != float(b):
                changes.append(dict(zip(("train_seed", "method", "protocol", "eval_seed"), identity),
                                    field=field, original=a, corrected=b))
    assert sum(c["method"] == "pnn_r4" and c["field"] == "new_column_low" for c in changes) == 8
    assert sum(c["method"] == "pnn_r4" and c["field"] == "H_fast" for c in changes) == 6
    assert sum(c["field"] == "fast_survival" for c in changes) == 5
    assert sum(c["field"] in ("AA2", "AIA2") and c["method"] == "pnn_r4" for c in changes) == 12
    with (OUT / "forgetting_metrics_corrected.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(corrected)
    checks = {(r["train_seed"], r["method"], r["protocol"]): r for r in corrected}
    assert checks[(42, "pnn_r4", "standard")]["H_fast"] == 63 / 64
    assert checks[(43, "pnn_r4", "standard")]["H_fast"] == 63 / 64
    assert checks[(42, "pnn_r4", "standard")]["new_column_low"] == 38 / 64
    assert checks[(43, "pnn_r4", "standard")]["new_column_low"] == 64 / 64
    assert checks[(43, "transfer", "standard")]["new_column_low"] == 47 / 64
    lines = ["# A-CL-01 离线勘误", "",
             "原始报告、原 CSV、原始 JSON 与权重均保留。本文件只更正派生表及报告判读，不改变实验数据。",
             f"已核对 {checked} 条 CSV 记录与原始 JSON 的逐字段一致性；修正表由完整唯一键重新派生，源取第 80 轮、目标取第 480 轮。", "",
             "## 完整更正表", "", "|" + "|".join(FIELDS) + "|", "|" + "|".join(["---"] * len(FIELDS)) + "|"]
    for row in corrected:
        lines.append("|" + "|".join(str(row[f]) for f in FIELDS) + "|")
    lines += ["", "## 逐字段差异（原值 → 修正值）", "",
              "|训练种子|方法|协议|评估种子|字段|原值|修正值|", "|---:|---|---|---:|---|---:|---:|"]
    for row in changes:
        lines.append(f"|{row['train_seed']}|{row['method']}|{row['protocol']}|{row['eval_seed']}|{row['field']}|{row['original']}|{row['corrected']}|")
    lines += ["", f"共 {len(changes)} 个字段变化。L、O、FM₂、BWT₂ 未变化。", "",
              "## 报告判读更正", "",
              "- seed43 普通迁移独立末档低速 **140/192 = 72.92%，合计通过 70%**；标准 47/64 = 73.44% 也通过。分项 44、47、49/64 中仅 10201 未过线，因此不能写成合计未通过或稳定恢复。",
              "- 末档存活者 MAE 0.06919 m/s **小于** 0.08 m/s 门槛。173 次存活中 140 次达标、33 次超差，另有 19 次未存活；存活者平均 MAE 不能判定单回合是否通过。",
              "- 共同源低速按方法去重为 **191/192**；源与冻结旧列保留与新列分列。", "",
              "旧版报告副本：`summary_pre_errata.md`；原表：`forgetting_metrics.csv`；更正表：`forgetting_metrics_corrected.csv`。", ""]
    (OUT / "errata.md").write_text("\n".join(lines))
    summary = OUT / "summary.md"
    backup = OUT / "summary_pre_errata.md"
    if not backup.exists():
        backup.write_bytes(summary.read_bytes())
    assert hashlib.sha256(backup.read_bytes()).hexdigest() == "1dc31b03069633a93ee624c0d51da2d4b76faf525879955f56538bbddbac6bde"
    print(f"verified {checked} JSON rows; wrote 16 corrected rows and {len(changes)} field changes")


if __name__ == "__main__":
    main()
