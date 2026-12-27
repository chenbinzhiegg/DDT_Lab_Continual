"""Additional test seeds after the primary B-CL-03 comparison."""
import fcntl
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.b_cl_03_report import BASE, REPORT, PAIRS, b, config, export, load

SEEDS = (10301,10302,10303)


def run(simulate):
    audit = load(REPORT/"audit.json")
    rows,totals,files = [],[],{}
    for seed,arm in PAIRS:
        folder = BASE/f"{arm}_seed{seed}"
        file = folder/b.GROUP/"model_480.pt"
        h = audit[folder.name]["models"][file.name]
        cfg = config(seed,arm)
        if b.sha(file)!=h or cfg!=load(folder/"plan.json"):
            raise ValueError(folder)
        for e in SEEDS:
            target = BASE/"extra"/f"{folder.name}_{e}"
            dest = target/b.GROUP/file.name
            plan = dict(cfg,seed=e-10000,validation=h)
            if simulate:
                b.prepare(target,plan)
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    shutil.copy2(file,dest)
            if b.sha(dest)!=h or load(target/"plan.json")!=plan:
                raise ValueError(dest)
            if simulate:
                b.evaluate(target,[b.GROUP])
            for task in b.TASKS:
                raw = target/f"test_{task}_B_transfer.json"
                files[str(raw.relative_to(BASE))] = b.sha(raw)
                r, = load(raw)
                if (r["group"],r["iteration"],r["trials"],r["speed"],r["task"])!=(b.GROUP,480,64,.4,task):
                    raise ValueError(raw)
                rows.append(dict(seed=seed,arm=arm,test=e,passed=round(r["success"]*64),
                                 ended=round((1-r["survival"])*64),**r))
        for task in b.TASKS:
            sub = [r for r in rows if (r["seed"],r["arm"],r["task"])==(seed,arm,task)]
            totals.append(dict(seed=seed,arm=arm,task=task,counts="/".join(str(r["passed"]) for r in sub),
                               passed=sum(r["passed"] for r in sub),ended=sum(r["ended"] for r in sub)))
    export("extra.csv",rows)
    export("extra_totals.csv",totals)
    b.write_json(REPORT/"extra_audit.json",files)


if __name__=="__main__":
    simulate = sys.argv[1:]==["run"]
    if simulate:
        b.preflight()
    with (BASE/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(simulate)
