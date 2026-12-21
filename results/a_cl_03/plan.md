# A-CL-03b 执行计划

## 状态

- 03a 已完成；03b 仅实现回放、parity 与离线汇总。
- 当前只完成 CPU 验证，未运行 GPU/Isaac 仿真，未写旧 `runs`。
- 脚本：`scripts/a_cl_03.py`
  - SHA-256：`0016d440ffc87398d674213638868a1c440751a704de367f7cbc61cc3424d080`
- 离线测试：`tests/test_a_cl_03.py`
  - SHA-256：`94849bdd57e58b53df4168963003d921a649472bf0d8faa14e90ad209020e5f5`

## 固定协议

- 平地、64 env、250 控制步；前 50 步预热，后 200 步计分。
- 主测试种子与每格 reset 种子均为 `10201`；环境配置种子也为 `10201`，与 worker 独立评估一致。
- 无探索，仅 `act_inference`；检查点 `action_filter` 通过 `transfer.inherit` 应用一次。
- PNN 新列用 `target`，末档冻结列用 `source`；普通与源用普通 Actor。
- 每格独立 reset；保存逐步轨迹、终止前速度/角速度、term/timeout、首个终止原因及 reset 初态摘要。终止步和自动重置后的观测均屏蔽，不计入存活回合。
- 不更新优化器，不写历史评估或旧目录。

## 固定矩阵

### 0.4 m/s：15 格

执行顺序：

1. parity 组 3 格：源、seed43 普通 480、seed43 PNN 新列 480。
2. 其余普通/PNN × seed42/43 × 360/420/480，扣除已执行的 seed43 末档，共 10 格。
3. seed42/43 PNN 末档冻结列 2 格。

合计：12 个普通/新列检查点格 + 1 个源 + 2 个冻结列 = 15 格。

### 末档速度扫描：25 格

按 `0.3 → 0.5 → 0.2 → 0.8 → 1.5 m/s` 顺序，每个速度一整组 5 格：

- 源 1 格；
- seed42/43 × 普通/PNN 末档新列 4 格。

每个速度组完整执行后再进入下一组。1.2 m/s 复用历史 JSON，不新增回放。总矩阵 40 格，最多 640,000 个环境控制步。

## Parity 与停止规则

- 先执行源、seed43 普通末档、seed43 PNN 新列末档，并与对应 `test_flat_*.json` 比较。
- 存活人数或达标人数绝对差 `> 1`，或 MAE、均速、总体标准差任一项差 `> 0.005 m/s`，返回码 2 并停止扩展。
- parity 合格的格子直接计入 15 格矩阵。
- 预算不足时尽量在完整组边界停止；未完成格不计入结果。矩阵不完整返回码 3。

## 15 分钟预算

- `matrix --phase flat` 默认 `--max-gpu-minutes 15`，计时从仿真预检/启动前开始，包含 Isaac 启动。
- 先运行 3 格 parity 组；通过后按已完成格耗时估算剩余 12 格，预算不足则不启动下一组。
- 硬上限检查发生在每格开始前；若估计失真导致中途到点，当前格不视为完成，并在 `matrix.json` 记录缺项。
- GPU 短跑使用下方单格 source replay，目录独立，不并入正式矩阵；短跑与矩阵作为同一首批时，外层应使用 `timeout 15m` 控制总时长。

## 命令

### 环境

```bash
cd /home/egg/DDT_ALL/DDT_Lab_Continual
source /home/egg/Tools/IsaacLab/isaaclab.sh
conda activate env_isaaclab
export PYTHONPATH="$PWD/source/ddt_lab:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DDT_MODEL_DIR="$PWD/../DDT_Lab_EGG/ddt_ros2_control/urdfs"
```

历史日志中的 worker 顺序是先 `AppLauncher`，再导入 `ddt_lab`；不要绕过 `isaaclab.sh` 直接导入 `ddt_lab`，否则会因 `pxr` 缺失失败。

### 单格 GPU 短跑 / 显式回放

```bash
python scripts/a_cl_03.py replay \
  --model runs/a_bn_lr_480_60_seed43_min0.5/source/model_80.pt \
  --route source --speed 0.4 --seed 10201 \
  --output runs/a_cl_03/gpu_check_source \
  --history runs/a_bn_lr_480_60_seed43_min0.5_validation10201_360-420-480/test_flat_source.json \
  --history-group source --iteration 80 --train-seed 43 \
  --cell-id flat_source_s80
```

### 0.4 正式矩阵（首批 15 分钟）

```bash
python scripts/a_cl_03.py matrix --phase flat \
  --output runs/a_cl_03/flat --max-gpu-minutes 15
```

### 速度扫描

```bash
python scripts/a_cl_03.py matrix --phase scan \
  --output runs/a_cl_03/scan
```

### 独立离线汇总

```bash
python scripts/a_cl_03.py summarize \
  --input runs/a_cl_03/flat runs/a_cl_03/scan \
  --output results/a_cl_03
```

汇总输出 `metrics.csv`、`episodes.csv`、`parity.csv`、`trajectory_index.csv`、`manifest.json`；拒绝覆盖已有汇总文件。

## CPU 验证

```bash
/home/egg/miniconda3/envs/env_isaaclab/bin/python -m unittest discover -s tests -p 'test_a_cl_03.py' -v
/home/egg/miniconda3/envs/env_isaaclab/bin/python -m unittest discover -s tests -v
```

- 定向测试：6/6 通过。
- 全量 CPU 测试：28/28 通过。
- `import scripts.a_cl_03`、`python3 scripts/a_cl_03.py --help`、15/25 格 dry-run 均通过。
- GPU 行为尚未验证：Isaac 建场、真实 reset 一致性、CUDA 轨迹速度、15 分钟实际耗时及正式 parity 数值。

## 执行记录（2026-12-21 完成）

- 采用批处理子进程实现：每个 Isaac 进程仅一个环境、一个 runner；批内普通在前、PNN 在后，避免重复创建 wrapper 触发 CostManager 配置冲突。最终脚本 SHA-256 `8acaa6a480e47f0648143d1bf390165b758347da7dda97206645c254d5c6a0cc`。
- 源策略单格短跑通过历史 parity 后，执行 `matrix --phase flat --output runs/a_cl_03/flat --max-gpu-minutes 15`（87.03 s，15/15 格，parity 3/3）与 `matrix --phase scan --output runs/a_cl_03/scan`（173.25 s，25/25 格），合计 260.28 s。
- 汇总命令 `summarize --input runs/a_cl_03/flat runs/a_cl_03/scan --output results/a_cl_03` 生成 40 格指标、轨迹索引、parity 与 manifest；全量 CPU 测试 28/28 通过。结果见 [summary.md](summary.md)。
