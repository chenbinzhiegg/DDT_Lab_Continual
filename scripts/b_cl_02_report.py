"""Audit B-CL-02 matched replays and export per-episode diagnostics."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import b_cl_02 as b
from study import write_json


def episode(trace, causes, names):
    # v, pitch rate, x/y, wheel rates, contact norms, 8 actions, done
    idx = np.flatnonzero(trace[:,-1])
    if idx.size:
        i = idx[0]
        return dict(status="ended",step=int(i+1),reason="+".join(names[causes[i]]))
    t = trace[50:].astype(float)
    if t.shape != (200,17) or not np.isfinite(t).all():
        raise ValueError("invalid episode")
    e = t[:,0]-.4
    bias, sd, mae = e.mean(),e.std(),np.abs(e).mean()
    residual = np.abs(e-bias).mean()
    if not np.isclose((e**2).mean(),bias**2+sd**2,atol=1e-12,rtol=0):
        raise ValueError("moment identity")
    windows = e.reshape(4,50).mean(1)
    return dict(status="pass" if mae<=.08 else "miss",bias=bias,sd=sd,mae=mae,
        residual=residual,bias_over=int(abs(bias)>.08),residual_over=int(residual>.08),
        slow_windows=int(sum(windows<0)),**{f"b{i+1}":v for i,v in enumerate(windows)},
        pitch_rms=np.sqrt(np.mean(t[:,1]**2)),wheel_rate=t[:,4:6].mean(),
        low_force=(t[:,6:8]<1).mean(),wheel_action=t[:,[11,15]].mean(),
        action_delta=np.abs(np.diff(t[:,8:16],axis=0)).mean(),
        wheel_delta=np.abs(np.diff(t[:,[11,15]],axis=0)).mean(),
        x_end=t[-1,2],y_end=t[-1,3])


def summary(rows):
    live = [r for r in rows if r["status"]!="ended"]
    miss = [r for r in live if r["status"]=="miss"]
    out = dict(n=len(rows),passed=len(live)-len(miss),miss=len(miss),ended=len(rows)-len(live))
    for x,y in [(1,0),(0,1),(1,1),(0,0)]:
        out[f"bias{x}_residual{y}"] = sum((r["bias_over"],r["residual_over"])==(x,y) for r in miss)
    out["slow4_miss"] = sum(r["slow_windows"]==4 for r in miss)
    for key in ("bias","sd","mae","residual","pitch_rms","low_force","wheel_rate",
                "wheel_action","action_delta","wheel_delta","b1","b2","b3","b4"):
        out[key] = np.mean([r[key] for r in live]) if live else None
    err = sum(r["sd"]**2+r["bias"]**2 for r in miss)
    out["miss_var_share"] = sum(r["sd"]**2 for r in miss)/err if err else None
    return out


def collect():
    rows, audit = [], {}
    for seed in b.SEEDS:
        ref = None
        for h in b.LEVELS:
            for s in (42,43):
                folder = b.RUN/f"h{h}_{seed}"/str(s)
                meta = json.loads((folder/"done.json").read_text())
                if (meta["seed"],meta["level"],meta["code"]) != (seed,h,b.sha(Path(b.__file__))):
                    raise ValueError(folder)
                audit[f"h{h}_{seed}_{s}"] = meta
                file = folder/f"{s}.npz"
                info = meta[str(s)]
                if info["trajectory"] != b.sha(file) or info["model"] != b.sha(b.weights(s)):
                    raise ValueError(file)
                with np.load(file) as f:
                    data = dict(f)
                trace = data["trace"]
                if trace.shape != (250,64,17):
                    raise ValueError(file)
                if h == 100:
                    b.parity(trace,s,seed)
                if ref is None:
                    ref = data
                    terrain = meta["terrain"]
                if terrain != meta["terrain"]:
                    raise ValueError("terrain mismatch")
                errors = {k:float(np.max(abs(data[k]-ref[k]))) for k in ("state","joint","mass","material")}
                errors["origin"] = float(np.max(abs(data["origin"]-ref["origin"]*[1,1,h/100])))
                info["max_diff"] = errors
                for i,(x,y,z) in enumerate(data["origin"]):
                    result = episode(trace[:,i],data["causes"][:,i],data["names"])
                    rows.append(dict(seed=seed,h=h,train=s,env=i,x=x,y=y,z=z,**result))
    return rows,audit


def export(name,rows):
    keys = dict.fromkeys(k for r in rows for k in r)
    with (b.REPORT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v
                             for k,v in r.items()})



def plot(rows, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    ax = axes[0]
    for s,color in [(42,"#006998"),(43,"#bd4a16")]:
        pts = [r for r in stats if r["train"]==s and not r["seed"]]
        ax.plot([r["h"] for r in pts],[r["passed"]/1.92 for r in pts],
                "o-",color=color,label=f"Seed {s}",lw=2)
    ax.axhline(70,color="#757d84",ls=":")
    ax.set(ylim=(0,101),xticks=[0,50,100],title="Success (%)",xlabel="Terrain height scale (%)")
    ax.legend(frameon=False)
    for s,ax in zip((42,43),axes[1:]):
        for status,c in [("pass","#008571"),("miss","#bd4a16")]:
            data = [r for r in rows if r["train"]==s and r["h"]==100 and r["status"]==status]
            ax.scatter([r["bias"] for r in data],[r["residual"] for r in data],
                       label=f"{status} ({len(data)})",s=16,c=c,alpha=.7,edgecolors="none")
        for x in [-.08,.08]:
            ax.axvline(x,color="#757d84",ls=":",zorder=0)
        ax.axhline(.08,color="#757d84",ls=":",zorder=0)
        ax.set(title=f"Full height / seed {s}",xlabel="Signed bias (m/s)")
        ax.legend(frameon=False,fontsize=8)
    axes[1].set_ylabel("Mean absolute deviation from episode mean (m/s)")
    limits = [r for r in rows if r["h"]==100 and r["status"]!="ended"]
    for ax in axes[1:]:
        ax.set_xlim(min(r["bias"] for r in limits)-.01,max(.1,max(r["bias"] for r in limits)+.01))
        ax.set_ylim(0,max(r["residual"] for r in limits)+.01)
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(b.REPORT/"diagnosis.png",dpi=165)
    plt.close(fig)



def paired(rows):
    lookup = {(r["seed"],r["env"],r["train"],r["h"]):r for r in rows}
    if len(lookup)!=len(rows):
        raise ValueError("duplicate episode")
    stats = []
    for s,h,t,k in [(42,100,43,100)]+[(s,100,s,h) for s in (42,43) for h in (50,0)]:
        for e in (*b.SEEDS,0):
            pairs = [(lookup[seed,i,s,h],lookup[seed,i,t,k])
                     for seed in b.SEEDS if seed==e or not e for i in range(64)]
            rec = dict(seed=e,from_train=s,from_h=h,to_train=t,to_h=k)
            for x,y,label in [(True,True,"both"),(True,False,"lost"),(False,True,"gained"),(False,False,"neither")]:
                rec[label] = sum((u["status"]=="pass")==x and (v["status"]=="pass")==y for u,v in pairs)
            live = [(u,v) for u,v in pairs if "ended" not in (u["status"],v["status"])]
            rec["live"] = len(live)
            for key in ("bias","sd","mae","pitch_rms","wheel_rate","wheel_action","low_force","action_delta"):
                rec["delta_"+key] = np.mean([v[key]-u[key] for u,v in live])
            stats.append(rec)
    return stats


def groups(rows):
    for h in b.LEVELS:
        for s in (42,43):
            for status in ("pass","miss"):
                part = [r for r in rows if r["h"]==h and r["train"]==s and r["status"]==status]
                if not part:
                    continue
                record = dict(h=h,train=s,status=status,n=len(part))
                for key in ("bias","sd","mae","residual","pitch_rms","wheel_rate","wheel_action","low_force","action_delta"):
                    record[key] = np.median([r[key] for r in part])
                yield record


def response():
    """Windowed response relative to unperturbed controls on common survivors."""
    from scripts.b_cl_02_probe import OUT
    audit = json.loads((b.REPORT/"probe_audit.json").read_text())
    rows = []
    for seed in b.SEEDS:
        traces = []
        for d in (0,-1,1):
            folder = OUT/f"{seed}_{d}" if d else b.RUN/f"h100_{seed}/43"
            file = folder/"43.npz"
            if d and audit[folder.name]["trajectory"]!=b.sha(file):
                raise ValueError(file)
            traces.append(np.load(file)["trace"].astype(float))
        x = np.stack(traces)
        live = ~x[:,:,:,-1].any(axis=(0,1))
        for i,d in enumerate((-.05,.05),1):
            for start,end in ((0,1),(1,10),(10,25),(25,50),(50,250)):
                diff = x[i,start:end,live,:]-x[0,start:end,live,:]
                rows.append(dict(seed=seed,delta=d,n=int(live.sum()),first=start+1,last=end,
                    action_diff=diff[...,[11,15]].mean(),wheel_rate_diff=diff[...,4:6].mean(),
                    speed_diff=diff[...,0].mean()))
    export("response.csv",rows)


def main():
    rows,audit = collect()
    write_json(b.REPORT/"audit.json",audit)
    export("episodes.csv",rows)
    stats = []
    for h in b.LEVELS:
        for s in (42,43):
            for seed in (*b.SEEDS,0):
                subset = [r for r in rows if r["train"]==s and r["h"]==h and (not seed or r["seed"]==seed)]
                stats.append(dict(h=h,train=s,seed=seed,**summary(subset)))
    export("metrics.csv",stats)
    export("medians.csv",list(groups(rows)))
    if any(max(meta[str(meta_train)]["max_diff"].values())>1e-5
           for meta in audit.values() for meta_train in (42,43) if str(meta_train) in meta):
        raise ValueError("unmatched initial state")
    export("paired.csv",paired(rows))
    plot(rows,stats)
    if (b.REPORT/"probe_audit.json").exists() and (b.RUN.parent/"probe").exists():
        response()
    for r in stats:
        if not r["seed"]:
            print(r["h"],r["train"],r["passed"],r["miss"],r["ended"])


if __name__ == "__main__":
    main()
