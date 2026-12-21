"""Dependency-free table and SVG. The source checkpoint is a separate reference."""
import csv
import json
from pathlib import Path


def build(out):
    out = Path(out)
    cfg = json.loads((out/"plan.json").read_text())
    data = {}
    for path in sorted(out.glob("test_*.json")):
        rows = json.loads(path.read_text())
        data[rows[0]["task"],rows[0]["group"]] = rows
    if not data:
        raise SystemExit("尚无评估结果")
    with (out/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(data.values()))[0]))
        writer.writeheader()
        for rows in data.values():
            writer.writerows(rows)
    title = "SMOKE • 仅链路测试" if cfg["smoke"] else f"D1H · seed {cfg['seed']} · 固定指令评估"
    lines = [f"# {title}", "", "速度单位 m/s。MAE 只统计存活回合，— 表示无存活。时间不含启动与评估。", "",
             "|测试|组别|迭代|存活率|达标率|MAE|训练分钟|含源训练分钟|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    if cfg.get("calibrated"):
        lines.insert(2, "随机组和迁移组共享固定反馈补偿。source 迭代指校准轮数。含源时间对两组均计入一次完整源策略成本。")
    source = json.loads((out/"source.json").read_text())["seconds"]
    labels = {"flat":"平地低速", "fast":"平地高速", "rough":"崎岖低速"}
    colors = {"scratch":"#ae4b24", "transfer":"#007c75", "freeze":"#5246bc"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="480" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="#fafafa"/>',
           f'<text x="48" y="40" font-size="22">{title} · 达标率</text>']
    source_only = set(data) == {("flat","source")}
    x_max = cfg["source"] if source_only else cfg["steps"]
    for i,(task,label) in enumerate(labels.items()):
        x = 54 + i*320
        if not any(k==task for k,g in data):
            continue
        svg.append(f'<text x="{x}" y="92">{label} · {cfg["probe"][task]} m/s</text>')
        for j in range(5):
            y = 340-54*j
            svg.append(f'<path d="M{x} {y}h258" stroke="#d1d6dc"/><text x="{x-40}" y="{y+4}" font-size="12">{j*25}%</text>')
        svg.append(f'<text x="{x}" y="367" font-size="13">0</text><text x="{x+185}" y="367" font-size="13">{x_max} 迭代</text>')
        index = 0
        for (condition,group),rows in data.items():
            if task != condition:
                continue
            r = rows[-1]
            mae = "—" if r["mae"] is None else f'{r["mae"]:.3f}'
            total = r["seconds"] + (source if group.endswith(("transfer","freeze")) or (cfg.get("calibrated") and group!="source") else 0)
            lines.append(f'|{label}|{group}|{r["iteration"]}|{r["survival"]:.1%}|{r["success"]:.1%}|{mae}|{r["seconds"]/60:.2f}|{total/60:.2f}|')
            if group=="source" and not source_only:
                continue
            color = "#164479" if group=="source" else colors[group.split("_")[1]]
            points = " ".join(f'{x+258*t["iteration"]/x_max},{340-216*t["success"]}' for t in rows)
            dash = 'stroke-dasharray="5 4"' if group.startswith("B") else ""
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" {dash}/>')
            svg.append(f'<text x="{x+130*(index%2)}" y="{398+22*(index//2)}" fill="{color}" font-size="14">{group}</text>')
            index += 1
    (out/"curves.svg").write_text("\n".join(svg+["</svg>"]))
    lines += ["","![达标率](curves.svg)", "", "每行代表该组末次检查点。完整曲线数据见 metrics.csv。"]
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
