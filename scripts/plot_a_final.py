"""Regenerate the A-group figures from versioned experiment summaries."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "a_final"


def read_rows(relative_path):
    with (RESULTS / relative_path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def series(rows, **filters):
    selected = [row for row in rows if all(str(row[key]) == str(value) for key, value in filters.items())]
    selected.sort(key=lambda row: int(row["iteration"]))
    assert [int(row["iteration"]) for row in selected] == list(range(0, 481, 60)), filters
    return [int(row["iteration"]) for row in selected], [100 * float(row["success"]) for row in selected]


COLORS = {"transfer": "#2365A4", "pnn_r4": "#D37523", "retained": "#27846A", "scratch": "#777C86"}
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11, "axes.unicode_minus": False,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def setup_rate_axis(axis):
    axis.set_ylim(-4, 104)
    axis.set_yticks([0, 25, 50, 70, 100])
    axis.grid(axis="y", alpha=0.22)
    axis.axhline(70, color="#999999", linewidth=1, linestyle=":", zorder=0)


def save(figure, name):
    figure.savefig(OUTPUT / name, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def main():
    seed42 = read_rows("a_pnn/strict_metrics.csv")
    for row in seed42:
        row["train_seed"] = "42"
        if row["method"] == "lora_pnn":
            row["method"] = "pnn_r4"
    data = seed42 + read_rows("a_cl_01/metrics_seed43.csv") + read_rows("a_cl_04/metrics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    for index, seed in enumerate((42, 43)):
        for column, task in enumerate(("fast", "flat")):
            ax = axes[index, column]
            setup_rate_axis(ax)
            for method, group, label in [("scratch", "A_scratch", "随机初始化"),
                                         ("transfer", "A_transfer", "普通迁移"),
                                         ("pnn_r4", "A_transfer", "LoRA-PNN 新列")]:
                x, y = series(data, train_seed=seed, method=method, eval_seed=10000 + seed,
                              group=group, task=task)
                ax.plot(x, y, color=COLORS[method], marker="o", markersize=4, linewidth=2, label=label)
            if task == "flat":
                x, y = series(data, train_seed=seed, method="pnn_r4", eval_seed=10000 + seed,
                              group="A_retained", task=task)
                ax.plot(x, y, color=COLORS["retained"], linewidth=2, linestyle="--", label="PNN 冻结旧列")
            if seed == 42:
                ax.axvline(180, color="#2365A4", alpha=0.45, linestyle="--", linewidth=1)
                ax.text(186, 3, "普通迁移恢复点", fontsize=8, color="#2365A4", va="bottom")
            ax.set_title(f"Seed {seed}　{'高速 1.2' if task == 'fast' else '低速 0.4'} m/s", loc="left")
            if column == 0:
                ax.set_ylabel("达标率 (%)")
            if index == 1:
                ax.set_xlabel("目标训练轮次")
            ax.set_xticks(range(0, 481, 60))
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.suptitle("严格新区间下的高速学习与低速保持", fontsize=17, fontweight="bold")
    # The legend in the low-speed panel includes all four methods.
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=10, frameon=False)
    save(fig, "learning_and_retention.png")

    scan = read_rows("a_cl_03/metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True, layout="constrained")
    speeds = [0.2, 0.3, 0.4, 0.5, 0.8, 1.2, 1.5]
    for ax, seed in zip(axes, (42, 43)):
        setup_rate_axis(ax)
        ax.axvspan(0.2, 0.5, color="#E2F0EB", alpha=0.55, zorder=-1)
        for method, label, color in [("source", "共同源策略", COLORS["retained"]),
                                     ("transfer", "普通迁移", COLORS["transfer"]),
                                     ("pnn_r4", "LoRA-PNN 新列", COLORS["pnn_r4"])]:
            values = []
            for speed in speeds:
                if speed == 1.2:
                    matches = [r for r in data if r["train_seed"] == str(seed) and r["eval_seed"] == "10201"
                               and r["task"] == "fast" and r["method"] == ("transfer" if method == "source" else method)
                               and r["group"] == ("source" if method == "source" else "A_transfer")
                               and r["iteration"] == ("80" if method == "source" else "480")]
                else:
                    matches = [r for r in scan if float(r["speed"]) == speed and
                               (r["group"] == "source" if method == "source" else
                                r["train_seed"] == str(seed) and r["iteration"] == "480" and r["route"] == "target"
                                and r["method"] == ("plain" if method == "transfer" else "pnn"))]
                assert len(matches) == 1, (seed, method, speed, len(matches))
                values.append(100 * float(matches[0]["success"]))
            ax.plot(speeds, values, marker="o", markersize=5, linewidth=2, color=color, label=label)
        ax.set_title(f"Seed {seed}", loc="left")
        ax.set_xlabel("固定前向速度指令 (m/s)")
        ax.set_xticks(speeds)
    axes[0].set_ylabel("达标率 (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=10, frameon=False)
    fig.suptitle("末档速度扫描 · 评估种子 10201", fontsize=17, fontweight="bold")
    save(fig, "speed_scan.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    labels = ["Actor 可训练", "全模型可训练", "Actor 总参数"]
    ordinary = [230395, 615687, 230395]
    pnn = [20742, 406034, 481532]
    positions = range(len(labels))
    for offset, values, label, color in [(-0.19, ordinary, "普通迁移", COLORS["transfer"]),
                                         (0.19, pnn, "LoRA-PNN", COLORS["pnn_r4"])]:
        bars = axes[0].bar([p + offset for p in positions], [v / 10000 for v in values],
                           width=0.35, color=color, label=label)
        axes[0].bar_label(bars, fmt="%.1f", fontsize=9, padding=2)
    axes[0].set_xticks(list(positions), labels)
    axes[0].set_ylabel("参数量 (万)")
    axes[0].set_ylim(0, 72)
    axes[0].set_title("参数规模", loc="left")
    for offset, method, label in [(-0.19, "transfer", "普通迁移"), (0.19, "pnn_r4", "LoRA-PNN")]:
        values = []
        for seed in (42, 43):
            match = [r for r in data if r["train_seed"] == str(seed) and r["method"] == method
                     and r["eval_seed"] == str(seed + 10000) and r["group"] == "A_transfer"
                     and r["task"] == "fast" and r["iteration"] == "480"]
            assert len(match) == 1
            values.append(float(match[0]["seconds"]))
        bars = axes[1].bar([p + offset for p in (0, 1)], values, width=0.35, color=COLORS[method], label=label)
        axes[1].bar_label(bars, fmt="%.0f", fontsize=10, padding=3)
    axes[1].set_xticks([0, 1], ["Seed 42", "Seed 43"])
    axes[1].set_ylabel("目标净训练时间 (秒)")
    axes[1].set_ylim(0, 420)
    axes[1].set_title("同预算训练耗时", loc="left")
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("LoRA-PNN 的参数效率与实际成本", fontsize=17, fontweight="bold")
    save(fig, "parameter_and_time.png")


if __name__ == "__main__":
    main()
