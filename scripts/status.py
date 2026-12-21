"""Read-only handoff inspection. Does not load checkpoints or start Isaac."""
import fcntl
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect_run(folder):
    print("\n", folder.relative_to(ROOT))
    lock = folder / "lock"
    if lock.exists():
        with lock.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                print("运行锁占用，勿重复启动")
            else:
                print("运行锁空闲，仍需核对 worker 及 GPU 进程")
    plan = json.loads((folder / "plan.json").read_text())
    flags = ["--smoke"] if plan["smoke"] else [
        f"--{key} {plan[key]}" for key in ("envs", "source", "steps", "interval")]
    if "legs" in plan:
        flags.extend(["--legs", plan["legs"]])
    if plan.get("precision"):
        flags.append("--precision")
    if plan.get("refine"):
        flags.extend(["--refine-from", plan["refine"]["path"]])
    if plan.get("calibrated"):
        flags.extend(["--calibrated", plan["calibrated"]["path"]])
    elif plan.get("action_filter"):
        flags.append("--damped")
    print("预算参数", *flags, "--seed", plan["seed"])
    print("原命令的 --suite / --freeze 请查 AI_TODO.md，plan.json 不保存这两项")
    for group in ("source","A_scratch","A_transfer","A_freeze","B_scratch","B_transfer"):
        files = [int(f.stem[6:]) for f in (folder/group).glob("model_*.pt") if f.stem[6:].isdigit()]
        last = max(files, default=None)
        done = (folder / (group+".json")).is_file()
        if done or (folder/group).exists():
            expected = plan["source" if group == "source" else "steps"]
            print(group, f"最新存档 {last}/{expected}", "有完成标记" if done else "未标记完成")
            if done and expected not in files:
                print("警告：完成标记缺少对应末次权重，检查后再续跑")
    for label, probe in (("source","flat"),("A","fast"),("B","rough")):
        marker = folder / f"eval_{label}.json"
        if marker.is_file():
            groups = json.loads(marker.read_text())["groups"]
            missing = [f"test_{task}_{group}.json" for task in dict.fromkeys(("flat",probe)) for group in groups
                       if not (folder/f"test_{task}_{group}.json").is_file()]
            print(label, "评估缺文件" if missing else "评估文件齐全", *missing)
    print("可读报告", *[name for name in ("summary.md","curves.svg","metrics.csv") if (folder/name).is_file()])


if __name__ == "__main__":
    plans = sorted((ROOT/"runs").glob("*/plan.json"))
    if not plans:
        print("本机没有 runs/*/plan.json。跨机进度见 AI_TODO.md。Linux 首次检查用 bash run.sh --check")
    for plan in plans:
        try:
            inspect_run(plan.parent)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            print("检查失败，请保留原文件并核对", plan, exc)
