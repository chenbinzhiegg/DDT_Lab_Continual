"""Verify B-CL-01 raw artifacts before writing tables or curves."""
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import b_cl_01 as b
from study import write_json

OUT = b.ROOT/"results/b_cl_01"
STEPS = range(0,481,60)


def load(path):
    return json.loads(path.read_text())


def index(rows):
    table = {}
    for r in rows:
        key = tuple(r[k] for k in ("train_seed","arm","task","eval_seed","iteration"))
        if key in table:
            raise ValueError(f"duplicate {key}")
        table[key] = r
    expected = {(s,a,t,10000+s,i) for s,a in b.PAIRS for t in b.TASKS for i in STEPS}
    expected.update((s,a,t,e,480) for s,a in b.PAIRS for t in b.TASKS for e in b.HELD)
    expected.update((0,"source",t,e,80) for t in b.TASKS for e in b.HELD)
    if table.keys() != expected:
        raise ValueError(table.keys() ^ expected)
    return table


def collect():
    rows, audit = [], {}
    def add(folder, s, a, t, e, group):
        cfg = load(folder/"plan.json")
        if cfg["seed"]+10000 != e or cfg["smoke"]:
            raise ValueError(folder)
        file = folder/f"test_{t}_{group}.json"
        audit[str(file.relative_to(b.BASE))] = b.sha(file)
        for r in load(file):
            passed, alive = (r[k]*64 for k in ("success","survival"))
            if (r["task"] != t or r["group"] != group or r["trials"] != 64 or
                    r["speed"] != .4 or not (0 <= passed <= alive <= 64) or
                    not passed.is_integer() or not alive.is_integer() or
                    (alive and not math.isfinite(r["mae"]))):
                raise ValueError(file)
            rows.append(dict(train_seed=s, arm=a, eval_seed=e, **r, passed=int(passed),
                             tracking_fail=int(alive-passed), terminated=int(64-alive)))

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    for s,a in b.PAIRS:
        folder = b.BASE/f"{a}_seed{s}"
        cfg = b.config(s,a)
        if load(folder/"plan.json") != cfg:
            raise ValueError(folder)
        hashes = b.audit(folder, cfg)
        if hashes != load(folder/"audit.json"):
            raise ValueError(folder)
        audit[folder.name] = dict(hashes=hashes, training=load(folder/"B_transfer.json"))
        events = EventAccumulator(str(folder/b.GROUP)).Reload()
        for key in ("Loss/learning_rate", "Diagnostic/KL_mean"):
            series = events.Scalars(key)
            if ([v.step for v in series] != list(range(480))
                    or not all(math.isfinite(v.value) for v in series)):
                raise ValueError((folder,key))
            audit[folder.name][key] = dict(first=series[0].value, last=series[-1].value,
                                          steps=len(series))
        for task in b.TASKS:
            add(folder,s,a,task,10000+s,b.GROUP)
        for e in b.HELD:
            val = b.BASE/"validation"/f"{folder.name}_{e}_i480"
            name = "model_480.pt"
            if (b.sha(val/b.GROUP/name) != hashes[name] or
                    b.sha(val/"source/model_80.pt") != b.EXPECTED or
                    load(val/"plan.json") != dict(cfg,seed=e-10000,
                        validation=dict(parent=folder.name,sha256=hashes[name]))):
                raise ValueError(val)
            for task in b.TASKS:
                add(val,s,a,task,e,b.GROUP)
                if (s,a) == b.PAIRS[0]:
                    add(val,0,"source",task,e,"source")
    table = index(rows)
    for s in (42,43):
        for t in b.TASKS:
            x,y = [table[s,a,t,s+10000,0] for a in b.ARMS]
            if any(abs(x[k]-y[k]) > 1 for k in ("passed","terminated")):
                raise ValueError((s,t,"initial mismatch"))
    return table,audit


def export(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    table,audit = collect()
    write_json(OUT/"audit.json",audit)
    export(OUT/"metrics.csv",list(table.values()))
    totals = []
    for s,a in [(0,"source"),*b.PAIRS]:
        for t in b.TASKS:
            cells = [table[s,a,t,e,480 if s else 80] for e in b.HELD]
            passed = sum(r["passed"] for r in cells)
            term = sum(r["terminated"] for r in cells)
            first = next((i for i in STEPS if s and table[s,a,t,s+10000,i]["passed"]>=45),None)
            means = {k: sum((r[k] or 0)*(64-r["terminated"]) for r in cells)/(192-term)
                     if term < 192 else None for k in ("mae","mean_speed","speed_std")}
            totals.append(dict(**means,seed=s,arm=a,task=t,counts="/".join(str(r["passed"]) for r in cells),
                passed=passed,tracking_fail=192-term-passed,terminated=term,
                first=first,minimum=min(table[s,a,t,s+10000,i]["passed"] for i in STEPS) if s else None,
                seconds=round(cells[0]["seconds"],2)))
    export(OUT/"totals.csv",totals)
    for row in totals:
        print(*row.values())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(10,6),sharex=True,sharey=True,layout="constrained")
    for row,s in zip(axes,(42,43)):
        for ax,t in zip(row,b.TASKS):
            ax.set(title=f"{t.capitalize()}   /   seed {s}",xticks=list(STEPS),ylim=(-3,104))
            ax.grid(axis="y",alpha=.2)
            ax.axhline(70,color="#687681",ls=":",label="70%")
            for a,c,m in zip(b.ARMS,("#12649c","#cc5920"),("o","s")):
                values = [100*table[s,a,t,10000+s,i]["success"] for i in STEPS]
                ax.plot(STEPS,values,marker=m,color=c,label=a,ms=4)
    axes[0,0].legend(loc="best",ncol=3,fontsize=8)
    fig.supxlabel("Training iteration")
    fig.supylabel("Success at 0.4 m/s (%)")
    fig.savefig(OUT/"curves.png",dpi=180)


if __name__ == "__main__":
    main()
