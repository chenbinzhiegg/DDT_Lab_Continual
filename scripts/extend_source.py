"""Fork a completed source into a longer budget, without editing the old study."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import ROOT, PROBE, SPEED, write_json
from transfer import read


def prepare(folder, total):
    old = json.loads((folder/"plan.json").read_text())
    n = old["source"]
    if old["smoke"] or total <= n or n % old["interval"]:
        raise ValueError("需要已完成、末轮在存档间隔上的正式源策略，且新预算必须更大")
    digest = hashlib.sha256()
    for path in sorted([*ROOT.glob("*.py"), *(ROOT/"source").rglob("*.py"), ROOT/"configs/egg-assets.json"]):
        digest.update(path.read_bytes())
    if old["code"] != digest.hexdigest() or old["speed"] != SPEED or old["probe"] != PROBE:
        raise ValueError("源训练代码或速度已变，不允许接续")
    if json.loads((folder/"source.json").read_text())["iterations"] != n:
        raise ValueError("源策略尚未完成")
    dest = folder.with_name(folder.name.replace(f"_s{n}_", f"_s{total}_", 1))
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".extend-") as tmp:
        staging = Path(tmp)/dest.name
        (staging/"source").mkdir(parents=True)
        for i in range(0, n+1, old["interval"]):
            ck = folder/"source"/f"model_{i}.pt"
            if read(ck)["iteration"] != i:
                raise ValueError(ck)
            shutil.copy2(ck, staging/"source"/ck.name)
        write_json(staging/"extension.json", dict(parent=folder.name, iteration=n, code=old["code"]))
        write_json(staging/"plan.json", dict(old, source=total))
        staging.rename(dest)
    return dest, old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", required=True, type=int)
    args = parser.parse_args()
    folder = args.run.resolve()
    if folder.parent != ROOT/"runs":
        parser.error("请指定本仓库 runs 下的目录")
    with (folder/"lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        dest, old = prepare(folder, args.source)
    command = ["bash", "run.sh", "--suite", "source", "--source", str(args.source)]
    for key in ("envs", "steps", "interval", "seed", "legs"):
        command.extend(["--"+key, str(old[key])])
    if old["precision"]:
        command.append("--precision")
    if old.get("refine"):
        command.extend(["--refine-from", old["refine"]["path"]])
    if old.get("action_filter"):
        command.append("--damped")
    os.chdir(ROOT)
    print(dest, "续跑命令", *command, flush=True)
    os.execvp("bash", command)
