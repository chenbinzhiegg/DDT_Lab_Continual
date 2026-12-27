"""Run paired height-schedule training with unchanged B-CL-01 evaluation."""
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import b_cl_01 as b

BASE = b.ROOT/"runs/b_cl_03"
REPORT = b.ROOT/"results/b_cl_03"
TRAIN = Path(__file__).with_name("b_cl_03_train.py")
PAIRS = [(42,"control"),(42,"course"),(43,"course"),(43,"control")]


def config(seed,arm,smoke=False):
    cfg = b.config(seed,"bn_lr",smoke)
    cfg.update(arm=arm,heights=[.5,.75,1.] if arm=="course" else [1.,1.,1.],
               trainer=b.sha(TRAIN),driver=b.sha(Path(__file__)))
    if smoke:
        cfg.update(steps=3)
    return cfg


def check_pair(root,seed):
    x,y = [root/f"{a}_seed{seed}" for a in ("course","control")]
    if not all((p/"B_transfer.json").exists() for p in (x,y)):
        return
    def model(p):
        return b.read(p/b.GROUP/"model_0.pt")["model"]
    u,v = model(x),model(y)
    if any(not b.torch.equal(u[k],v[k]) for k in u):
        raise ValueError("initialization mismatch")
    if len({json.loads((p/"B_transfer.json").read_text())["terrain"] for p in (x,y)})!=1:
        raise ValueError("unscaled maps differ")


def run(seed,arm,smoke):
    root = BASE/"smoke" if smoke else BASE
    out = root/f"{arm}_seed{seed}"
    cfg = config(seed,arm,smoke)
    b.prepare(out,cfg)
    print("Train",out,flush=True)
    done = out/"B_transfer.json"
    if not done.exists():
        subprocess.run([sys.executable,"-u",str(TRAIN),str(out)],check=True)
    if json.loads(done.read_text())["iterations"]!=cfg["steps"]:
        raise ValueError(out)
    hashes = b.audit(out,cfg)
    b.write_json(out/"audit.json",hashes)
    check_pair(root,seed)
    b.evaluate(out,[b.GROUP])
    for task in b.TASKS:
        rows = json.loads((out/f"test_{task}_B_transfer.json").read_text())
        if len(rows)!=cfg["steps"]//cfg["interval"]+1:
            raise ValueError(out)


def validate(seed,arm):
    out = BASE/f"{arm}_seed{seed}"
    cfg = config(seed,arm)
    if cfg!=json.loads((out/"plan.json").read_text()):
        raise ValueError(out)
    file = out/b.GROUP/"model_480.pt"
    digest = b.sha(file)
    for test in b.HELD:
        target = BASE/"validation"/f"{out.name}_{test}"
        b.prepare(target,dict(cfg,seed=test-10000,validation=digest))
        dest = target/b.GROUP/file.name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            shutil.copy2(file,dest)
        if b.sha(dest)!=digest:
            raise ValueError(dest)
        b.evaluate(target,[b.GROUP])
        for t in b.TASKS:
            if not (target/f"test_{t}_B_transfer.json").exists():
                raise ValueError(target)


if __name__=="__main__":
    b.preflight()
    BASE.mkdir(exist_ok=True)
    with (BASE/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed,arm in PAIRS[:2]:
            run(seed,arm,True)
        for seed,arm in PAIRS:
            run(seed,arm,False)
        for seed,arm in PAIRS:
            validate(seed,arm)
