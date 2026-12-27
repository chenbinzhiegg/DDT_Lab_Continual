"""Offline checks, curves and matched feedback contrasts for B-CL-03."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.b_cl_03 import BASE,REPORT,PAIRS,config,check_pair,b
from scripts import b_cl_03_feedback as f


def load(file):
    return json.loads(file.read_text())


def export(file,rows):
    with (REPORT/file).open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def training():
    rows,totals,audit,bands = [],[],{},[]
    for seed in (42,43):
        check_pair(BASE,seed)
    for seed,arm in PAIRS:
        folder = BASE/f"{arm}_seed{seed}"
        plan = config(seed,arm)
        if load(folder/"plan.json")!=plan:
            raise ValueError(folder)
        hashes = b.audit(folder,plan)
        if hashes!=load(folder/"audit.json"):
            raise ValueError(folder)
        stages = np.array(load(folder/"bands.json"))
        if (stages.shape!=(480,3) or not (stages.sum(1)==1024).all() or
                stages[118,0]!=1024 or stages[238,1]!=1024 or stages[-1,2]!=1024):
            raise ValueError("bands")
        for i,(a,m,c) in enumerate(stages):
            bands.append(dict(seed=seed,arm=arm,iteration=i+1,first=a,middle=m,last=c))
        info = load(folder/"B_transfer.json")
        log = audit[folder.name] = dict(info=info,plan=plan,models=hashes,files={},
            full_middle=int(np.flatnonzero(stages[:,1]==1024)[0]+1),
            full_last=int(np.flatnonzero(stages[:,2]==1024)[0]+1))
        for task in b.TASKS:
            cells = []
            for e in (10000+seed,*b.HELD):
                valid = e in b.HELD
                target = BASE/"validation"/f"{folder.name}_{e}" if valid else folder
                if valid:
                    h = hashes["model_480.pt"]
                    if (load(target/"plan.json")!=dict(plan,seed=e-10000,validation=h)
                        or b.sha(target/b.GROUP/"model_480.pt")!=h):
                        raise ValueError(target)
                file = target/f"test_{task}_B_transfer.json"
                log["files"][str(file.relative_to(BASE))] = b.sha(file)
                records = load(file)
                if [r["iteration"] for r in records]!=([480] if valid else list(range(0,481,60))):
                    raise ValueError(file)
                for r in records:
                    n,alive = r["success"]*64,r["survival"]*64
                    if (r["task"]!=task or r["speed"]!=.4 or r["trials"]!=64 or
                            r["group"]!=b.GROUP or not 0<=n<=alive<=64 or n%1 or alive%1):
                        raise ValueError(file)
                    row = dict(seed=seed,arm=arm,test=e,passed=int(n),miss=int(alive-n),
                               ended=int(64-alive),**r)
                    rows.append(row)
                    if valid:
                        cells.append(row)
            n = 192-sum(r["ended"] for r in cells)
            means = {k:sum((r[k] or 0)*(64-r["ended"]) for r in cells)/n if n else None
                     for k in ("mean_speed","mae","speed_std")}
            totals.append(dict(seed=seed,arm=arm,task=task,counts="/".join(str(r["passed"]) for r in cells),
                passed=sum(r["passed"] for r in cells),miss=sum(r["miss"] for r in cells),
                ended=192-n,seconds=info["seconds"],**means))
    if len(rows)!=96:
        raise ValueError(len(rows))
    export("bands.csv",bands)
    export("metrics.csv",rows)
    export("totals.csv",totals)
    b.write_json(REPORT/"audit.json",audit)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(10,6),layout="constrained",sharex=True,sharey=True)
    for seed,axrow in zip((42,43),axes):
        for task,ax in zip(b.TASKS,axrow):
            ax.set(title=f"{task.title()} / seed {seed}",ylim=(-3,104),xticks=range(0,481,60))
            ax.axvspan(0,120,color="#dceef4",alpha=.65)
            ax.axvspan(120,240,color="#dceef4",alpha=.3)
            ax.axhline(70,color="#777777",ls=":")
            for arm,c in (("control","#146389"),("course","#cb5014")):
                curve = [r for r in rows if r["seed"]==seed and r["arm"]==arm
                         and r["task"]==task and r["test"]==seed+10000]
                ax.plot([r["iteration"] for r in curve],[r["success"]*100 for r in curve],
                        marker="o",ms=4,color=c,label=arm)
    axes[0,0].legend(loc="best",ncol=2)
    fig.supxlabel("Training iteration")
    fig.supylabel("Success at 0.4 m/s (%)")
    fig.savefig(REPORT/"course.png",dpi=150)
    plt.close(fig)


def feedback_plot(windows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(10,6),sharex=True,sharey=True,layout="constrained")
    labels = ["1","2–10","11–25","26–50","51–250"]
    averages = []
    for mode,axrow in zip(f.MODES,axes):
        for sign,ax in zip((1,-1),axrow):
            means = []
            for step in (1,2,11,26,51):
                part = [r for r in windows if r["mode"]==mode and r["first"]==step and r["delta"]==.05*sign]
                n = sum(r["n"] for r in part)
                result = dict(mode=mode,delta=.05*sign,first=step,n=n)
                for key in list(part[0])[6:]:
                    result[key] = sum(r[key]*r["n"] for r in part)/n
                averages.append(result)
                means.append(result)
            ax.axhline(0,color="#888888",lw=.9)
            ax.axhline(.05*sign,ls=":",color="#7a489e",label="Added offset")
            for k,desc,c,m in [("raw","Actor","#086398","o"),("used","Correction","#00865e","s"),
                               ("executed","Executed","#c44714","^")]:
                ax.plot(labels,[r[k] for r in means],color=c,marker=m,label=desc)
            ax.set_title(f"{mode.title()} / offset {sign*.05:+.2f}")
            ax.grid(axis="y",alpha=.18)
    handles,names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc="outside upper center",ncol=4,frameon=False)
    fig.supxlabel("Control steps (window means)")
    fig.supylabel("Common wheel action change vs. zero offset")
    fig.savefig(REPORT/"feedback.png",dpi=155)
    plt.close(fig)
    export("feedback_pooled.csv",averages)


def feedback():
    windows,episodes,stats,audit = [],[],[],{}
    for seed in f.replay.SEEDS:
        traces,signals = {},{}
        for mode in f.MODES:
            for d in f.SIGNS:
                folder = f.OUT/f"{seed}_{mode}_{d}"
                audit[folder.name] = f.verify(folder,seed,mode,d)
                with np.load(folder/"trace.npz") as data:
                    traces[mode,d] = data["trace"].astype(float)
                signals[mode,d] = np.load(folder/"signals.npy").astype(float)
        base = traces["online",0]
        ref_live = ~base[:,:,-1].any(0)
        paired = ~np.stack(list(traces.values()))[:,:,:,-1].any((0,1))
        if not paired.any():
            raise ValueError("no common survivors")
        for key,trace in traces.items():
            mode,d = key
            alive = ~trace[:,:,-1].any(0)
            eligible = alive & ref_live
            errors = trace[50:,:,0]-.4
            mae = np.abs(errors).mean(0)
            for i in range(64):
                episodes.append(dict(test=seed,mode=mode,delta=d*.05,env=i,reference_valid=int(ref_live[i]),
                    all_live=int(paired[i]),ended=int(not alive[i]) if ref_live[i] else None,
                    mae=mae[i] if eligible[i] else None,passed=int(eligible[i] and mae[i]<=.08) if ref_live[i] else None))
            stats.append(dict(test=seed,mode=mode,delta=d*.05,eligible=int(ref_live.sum()),
                        passed=int((eligible & (mae<=.08)).sum()),ended=int((ref_live & ~alive).sum()),
                        common=int(paired.sum()),common_pass=int((paired & (mae<=.08)).sum()),
                        common_mae=mae[paired].mean()))
            for start,end in ((0,1),(1,10),(10,25),(25,50),(50,250)):
                sig = signals[key][start:end,paired]
                delta = sig-signals["online",0][start:end,paired]
                obs = trace[start:end,paired]
                wave = dict(zip(f.COLUMNS,delta.mean(axis=(0,1))))
                if abs(wave["raw"]+wave["used"]+d*.05-wave["executed"])>1e-5:
                    raise ValueError("decomposition")
                windows.append(dict(test=seed,mode=mode,delta=d*.05,first=start+1,last=end,n=int(paired.sum()),
                    velocity=obs[:,:,0].mean(),wheel_rate=obs[:,:,4:6].mean(),
                    pitch_rms=np.sqrt(np.mean(sig[:,:,9]**2)),bottom_abs=sig[:,:,10].mean(),
                    **wave))
    feedback_plot(windows)
    export("feedback_windows.csv",windows)
    export("feedback_episodes.csv",episodes)
    export("feedback_totals.csv",stats)
    b.write_json(REPORT/"feedback_audit.json",audit)


if __name__=="__main__":
    if "feedback" not in sys.argv:
        training()
    if "training" not in sys.argv:
        feedback()
