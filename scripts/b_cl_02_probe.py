"""Exploratory closed-loop sensitivity to a small common wheel command offset."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import b_cl_02 as b
from study import write_json, preflight

OUT = b.RUN.parent/"probe"


class Offset:
    def __init__(self, model, delta):
        self.model = model
        self.delta = delta

    def act_inference(self, obs):
        action = self.model.act_inference(obs).clone()
        action[:,[3,7]] += self.delta
        return action


def run(seed, sign, folder):
    app = b.start_simulation()
    try:
        import torch
        from scripts.a_cl_03 import ReplayEngine
        from transfer import inherit, read
        digest = b.hashlib.sha256()
        env,rc = b.build(seed,100,digest)
        try:
            model = ReplayEngine(env,rc,seed).runner().alg.actor_critic.eval()
            inherit(model,read(b.weights(43)))
            if len(model.actor_teacher_backbone._forward_hooks)!=1:
                raise ValueError("feedback")
            folder.mkdir(parents=True,exist_ok=False)
            file = folder/"43.npz"
            with torch.inference_mode():
                b.record(env,Offset(model,sign*.05),seed,250,file)
            write_json(folder/"done.json",dict(seed=seed,sign=sign,code=b.sha(Path(__file__)),
                replay=b.sha(Path(b.__file__)),terrain=digest.hexdigest(),trajectory=b.sha(file),
                model=b.sha(b.weights(43))))
        finally:
            env.close()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


def report():
    import numpy as np
    from scripts.b_cl_02_report import episode, summary, export
    rows, audit = [], {}
    for seed in b.SEEDS:
        ref = b.RUN/f"h100_{seed}/43"
        original = json.loads((ref/"done.json").read_text())
        with np.load(ref/"43.npz") as f:
            base = dict(f)
        for sign in (0,1,-1):
            if sign == 0:
                data = base
            else:
                folder = OUT/f"{seed}_{sign}"
                file = folder/"43.npz"
                meta = json.loads((folder/"done.json").read_text())
                if meta != dict(seed=seed,sign=sign,code=b.sha(Path(__file__)),replay=original["code"],
                                terrain=original["terrain"],trajectory=b.sha(file),model=original["43"]["model"]):
                    raise ValueError(file)
                audit[folder.name] = meta
                with np.load(file) as f:
                    data = dict(f)
                for k in ("state","joint","origin","material","mass"):
                    np.testing.assert_array_equal(data[k],base[k])
                a = data["trace"][0,:,8:16]-base["trace"][0,:,8:16]
                np.testing.assert_allclose(a,np.tile([0,0,0,sign*.05]*2,(64,1)),atol=1e-6)
            for i in range(64):
                r = episode(data["trace"][:,i],data["causes"][:,i],data["names"])
                rows.append(dict(seed=seed,delta=sign*.05,env=i,**r))
    write_json(b.REPORT/"probe_audit.json",audit)
    export("probe_episodes.csv",rows)
    totals = []
    for seed in (*b.SEEDS,0):
        for delta in (-.05,0,.05):
            part = [r for r in rows if (not seed or seed==r["seed"]) and r["delta"]==delta]
            totals.append(dict(seed=seed,delta=delta,**summary(part)))
    export("probe.csv",totals)


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    elif len(sys.argv)==1:
        preflight()
        for e in b.SEEDS:
            for d in (1,-1):
                done = OUT/f"{e}_{d}/done.json"
                if not done.exists():
                    subprocess.run([sys.executable,"-u",__file__,str(e),str(d)],check=True)
                if not done.exists():
                    raise ValueError(done)
        report()
    else:
        e,d = map(int,sys.argv[1:])
        if e not in b.SEEDS or d not in (1,-1):
            raise ValueError((e,d))
        run(e,d,OUT/f"{e}_{d}")
