"""D1H sequential experiment driver. Only worker.py starts Isaac Sim."""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "source": ("flat", "scratch"),
    "A_scratch": ("fast", "scratch"),
    "A_transfer": ("fast", "transfer"),
    "A_freeze": ("fast", "freeze"),
    "B_scratch": ("rough", "scratch"),
    "B_transfer": ("rough", "transfer"),
}
SPEED = {"flat": .5, "fast": 1.5, "rough": .5}
PROBE = {"flat": .4, "fast": 1.2, "rough": .4}


def plan(suite, freeze):
    if suite == "source":
        return ["source", "eval_source"]
    stages = ["source"]
    for letter in ("AB" if suite == "D" else suite):
        stages += [letter + "_scratch", letter + "_transfer"]
        if letter == "A" and freeze:
            stages.append("A_freeze")
        stages += ["eval_" + letter]
    return stages


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def verify_assets(folder):
    manifest = json.loads((ROOT / "configs/egg-assets.json").read_text())
    for name, expected in manifest.items():
        f = folder / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"缺失或版本不符 {f}。请核对 Linux EGG 的 DDT_MODEL_DIR，勿修改散列。")


def preflight():
    if platform.system() != "Linux" or sys.version_info[:2] != (3, 11):
        raise SystemExit("需要 Linux env_isaaclab Python 3.11")
    folder = Path(os.environ["DDT_MODEL_DIR"]).resolve()
    verify_assets(folder)
    os.environ["DDT_MODEL_DIR"] = str(folder)
    for name in ("ddt_lab", "isaaclab", "isaacsim", "rsl_rl", "tensorboard"):
        spec = importlib.util.find_spec(name)
        if spec is None:
            raise SystemExit(f"找不到 {name}，检查 env_isaaclab 与 IsaacLab 路径")
        print(name, spec.origin)
        if name == "ddt_lab" and Path(spec.origin).resolve() != ROOT/"source/ddt_lab/ddt_lab/__init__.py":
            raise SystemExit("ddt_lab 导入了旧仓库")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用，请在 Linux GPU 主机检查驱动与运行环境")
    print("CUDA", torch.ones(1, device="cuda").item(), torch.cuda.get_device_name(), torch.__version__, folder)


def calibrated_source(path, inspect=True):
    """Validate a local actor-only calibration before sharing its feedback."""
    import math
    path = path.resolve()
    if path.parents[2] != ROOT/"runs" or path.parent.name != "source":
        raise ValueError("请指定本项目 runs 下的校准权重")
    meta = json.loads((path.parents[1]/"calibration.json").read_text())
    blob = path.read_bytes()
    if not inspect:
        return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(blob).hexdigest(),
                    iteration=meta["source"])
    import torch
    import io
    ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if (meta["smoke"] or meta != ck["calibration"] or meta["source"] != ck["iteration"]
            or meta["legs"] != "scaled-pd" or not meta["precision"]
            or len(ck["action_filter"]) != 11 or not all(map(math.isfinite, ck["action_filter"]))
            or not all(torch.isfinite(v).all() for v in ck["actor"].values())):
        raise ValueError("需要完整的正式校准策略")
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(blob).hexdigest(),
                seconds=ck["seconds"], iteration=ck["iteration"], weights=ck["action_filter"])


def import_source(out, info):
    blob = (ROOT/info["path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != info["sha256"]:
        raise ValueError("校准权重已变化")
    target = out/"source"/f"model_{info['iteration']}.pt"
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        if target.read_bytes() != blob:
            raise ValueError("已导入的校准权重不匹配")
    else:
        tmp = target.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(target)
    write_json(out/"source.json", dict(task="flat", mode="calibrated", iterations=info["iteration"],
                                       seconds=info["seconds"], sha256=info["sha256"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["A","B","D","source"], default="D")
    parser.add_argument("--legs", choices=["implicit", "egg-dc", "scaled-pd"], default="implicit",
                        help="egg-dc 使用 EGG 历史平地训练的腿部直流电机参数，scaled-pd 缩小隐式腿部动作幅度")
    parser.add_argument("--precision", action="store_true", help="加强速度跟踪并降低动作探索噪声")
    parser.add_argument("--refine-from", type=Path, help="使用已训练的 scaled-pd 源策略微调动作头")
    parser.add_argument("--damped", action="store_true", help="微调低速源策略，平滑腿部动作并补偿轮速变化")
    parser.add_argument("--calibrated", type=Path, help="导入校准低速策略，所有组共享相同反馈参数")
    parser.add_argument("--freeze", action="store_true", help="A 追加冻结首层对照")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--source", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=600, help="每个目标组的迭代数")
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.envs, args.source, args.steps, args.interval = 32, 2, 2, 1
    if min(args.source,args.steps,args.interval) < 1 or args.envs < 8 or args.seed < 0:
        parser.error("迭代数应为正，至少 8 个环境，seed 非负")
    stages = plan(args.suite, args.freeze)
    if args.calibrated:
        if args.suite == "source" or args.refine_from or args.damped or args.legs == "egg-dc":
            parser.error("校准模式仅用于目标任务")
        info = calibrated_source(args.calibrated, not (args.dry_run or args.report))
        args.source, args.legs, args.precision = info["iteration"], "scaled-pd", True
        stages[0] = "import_source"
    cfg = {k: vars(args)[k] for k in ("seed","envs","source","steps","interval","smoke")}
    cfg["speed"], cfg["probe"] = SPEED, PROBE
    label = "smoke" if args.smoke else f"e{args.envs}_s{args.source}_t{args.steps}_i{args.interval}"
    cfg["legs"] = args.legs
    cfg["precision"] = args.precision
    label += "_" + args.legs + ("_precision" if args.precision else "")
    if args.refine_from:
        ck = args.refine_from.resolve()
        parent = ck.parent.parent
        base = json.loads((parent/"plan.json").read_text())
        if (ck.parent.name != "source" or parent.parent != ROOT/"runs" or base["smoke"]
                or base.get("legs") != "scaled-pd" or not base.get("precision")
                or args.legs != "scaled-pd" or not args.precision):
            parser.error("微调需要本仓库的正式源策略和 --legs scaled-pd --precision")
        digest = hashlib.sha256(ck.read_bytes()).hexdigest()
        cfg["refine"] = dict(path=str(ck.relative_to(ROOT)), sha256=digest)
        label += "_head_" + digest[:10]
    if args.damped:
        if not args.refine_from:
            parser.error("--damped 需要 --refine-from")
        cfg["action_filter"] = [0.25, -0.30]
        label += "_damped"
    if args.calibrated:
        cfg["calibrated"] = info
        if "weights" in info:
            cfg["action_filter"] = info["weights"]
        label += "_shared_" + info["sha256"][:10]
    out = ROOT/"runs"/f"{label}_seed{args.seed}"
    print(out, " → ".join(stages))
    if args.dry_run:
        print(json.dumps(cfg))
        return
    if args.report:
        from report import build
        return build(out)
    preflight()
    if args.check:
        return
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/"lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    digest = hashlib.sha256()
    for f in sorted([*ROOT.glob("*.py"), *(ROOT/"source").rglob("*.py"), ROOT/"configs/egg-assets.json"]):
        digest.update(f.read_bytes())
    cfg["code"] = digest.hexdigest()
    file = out/"plan.json"
    if file.exists() and json.loads(file.read_text()) != cfg:
        raise SystemExit("源码或配置已变，请先归档旧 runs 子目录")
    write_json(file,cfg)
    for stage in stages:
        if stage == "import_source":
            import_source(out, cfg["calibrated"])
            continue
        done = out/(stage+".json")
        if stage.startswith("eval_"):
            if stage == "eval_source":
                if not done.exists() or not (out/"test_flat_source.json").is_file():
                    subprocess.run([sys.executable,"-u","worker.py",str(out),"flat","source"],check=True)
                    write_json(done,{"groups":["source"]})
                from report import build
                build(out)
                continue
            letter = stage[-1]
            groups = ["source"] + [k for k in STAGES if k.startswith(letter) and (out/(k+".json")).exists()]
            if not done.exists() or json.loads(done.read_text())["groups"] != groups:
                for probe in ("flat", "fast" if letter == "A" else "rough"):
                    subprocess.run([sys.executable,"-u","worker.py",str(out),probe,*groups],check=True)
                write_json(done,{"groups":groups})
            from report import build
            build(out)
        elif not done.exists():
            subprocess.run([sys.executable,"-u","worker.py",str(out),stage], check=True)
            if not done.exists():
                raise SystemExit(f"{stage} 未生成完成标识")
        else:
            print("跳过已完成",stage)


if __name__ == "__main__":
    main()
