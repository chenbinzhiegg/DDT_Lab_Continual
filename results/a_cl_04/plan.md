# A-CL-04 执行计划（实现前固定）

依据 HANDOFF.md 58–87 行。本文件先于调度脚本落盘；只新增本文件、`scripts/a_cl_04.py` 及其离线测试。不修改 worker/pnn/a_ablation 或历史目录；本次实现不运行 GPU/Isaac。

## 问题与边界

共享同一低速校准反馈，只改变初始化包（Actor、编码器/隐变量层 BN、输入归一化统计/计数）。主对照为同种子严格普通迁移 `runs/a_bn_lr_480_60_seed{T}_min0.5` 的 A_transfer；不重训普通组。随机组是 `bn_lr` 配方下的从零学习，不代表最优从零方案。r4 仅作既有描述性参照，不纳入新增 72 行。

## 固定接口

```bash
# Linux env_isaaclab；以下均为待 GPU 验证命令
python scripts/a_cl_04.py smoke --seed 43
python scripts/a_cl_04.py train --seed 43
python scripts/a_cl_04.py train --seed 42
python scripts/a_cl_04.py validate --seed 43 --eval-seed 10201
python scripts/a_cl_04.py validate --seed 43 --eval-seed 10202
python scripts/a_cl_04.py validate --seed 43 --eval-seed 10203
python scripts/a_cl_04.py validate --seed 42 --eval-seed 10201
python scripts/a_cl_04.py validate --seed 42 --eval-seed 10202
python scripts/a_cl_04.py validate --seed 42 --eval-seed 10203
python scripts/a_cl_04.py summarize
```

调度脚本只在正式/验证/短跑模式调用 `study.preflight()`。`summarize` 与 `--help` 不调用 GPU 预检。

## 计划与隔离

- 读取同种子严格普通 plan.json，严格核对 seed、command_min=0.5、steps=480、interval=60、envs=1024、ablation=bn_lr、action_filter、无 pnn/refine，并检查 scaled-pd、precision、校准源与反馈一致。
- 新目录 `runs/a_cl_04/seed{T}/` 写 plan.json 与等价的 plan.yaml；`entry_digest.json` 保存脚本/训练源码摘要，`plan_diff.json` 保存入口字段差异和相对原计划路径。新计划仅改变必要入口元数据，不改变训练协议。
- 复用 study.import_source 复制并核验校准源。随机训练不得调用 inherit/restore，也不读取源 Actor/统计；实际调用固定为 `python -u worker.py <dir> A_scratch`。
- smoke 独立放在 `runs/a_cl_04/seed43/smoke/`，32 环境、2 轮、间隔 1；禁止复用或覆盖正式目录。正式每个 seed 1024 环境、480 轮、间隔 60。
- 每个子进程使用独立日志，记录命令、起止时间、退出码；退出码原样向上传递。已有产物先做完整核验，合格才复用；中断、协议不符或参数非有限时保留现场并停止受影响组。

## 短跑审计（seed43）

1. 检查 0/1/2 随机初值：0 档 Actor 与源不同；非 Actor 模型、std、k、空优化器、初始 LR 与同种子普通 0 档逐项相同。
2. 0 档输入归一化为原生初态（count=0、mean=0、var=1），Critic 计数为 0；encoder/latent BN 固定在自己的初值，输入归一化随训练更新，projector BN 不在冻结集合。
3. 11 项 action_filter 与源及普通组一致；训练标记 resumed=false、迭代连续。
4. 实际 env.yaml/np3o.yaml 与普通组一致（忽略目录路径、smoke 预算字段及入口摘要）。
5. 标准评估只调用 `fast source A_scratch` 和 `flat source A_scratch`，速度 1.2/0.4；三档检查点齐全、每档 64 回合。短跑不计正式结果。

## 正式训练与独立评估

- seed43 后再 seed42；每组标准 fast/flat 各评 source + A_scratch 的 9 档。
- 每个 10201/10202/10203 单独建目录，仅复制并核验 source 与 A_scratch 的 360/420/480。验证 plan seed=eval_seed−10000、steps=480，记录真实训练种子与父目录；只运行 fast/flat source A_scratch，不训练。
- 目标指标：每训练种子标准 18 行、独立 18 行；两种子合计 72 行。源行仅作一致性检查，不计入目标行。
- 正式检查点共 18 个（两 seed × 9 档），核验参数有限、反馈、BN/归一化协议、无旧档混入。

## 离线交付与判据

`results/a_cl_04/` 生成：

- `checkpoint_audit.json`：初值、非 Actor/std/k/优化器/LR、归一化、BN、反馈、参数有限、检查点哈希、实际 YAML、验证副本与日志连续性。
- `metrics.csv`：72 个随机组目标行（每训练种子标准 18 行、独立 18 行），保留 method、train_seed、eval_seed、protocol、group、task、iteration、seconds、speed、trials、survival、success、mae、mean_speed、speed_std。
- `paired_comparison.csv`：按 train_seed/eval_seed/protocol/task/iteration 配对，普通减随机；普通组只读历史标准与验证 JSON，不重复计入 72 行。包含九档面积、首次 ≥45/64、独立末档、耗时、参数差。
- `manifest.json`：Git/差异、依赖、脚本及权重哈希、完整命令、目录、起止时间、预算、中断、验证范围。
- `summary.md`：九档高速归一化面积（相邻成功率均值×60/480）、0/60/120/180、首次实测 ≥45/64 及累计净秒、独立 360/420/480 末档分种子与合计成功率、存活率、存活者 MAE/波动、参数与墙钟/净耗时。未过线写“未达到”，不计算加速倍数；共用低速训练与校准成本单列，随机低速仅作泛化观察。

无存活时 MAE 缺失、达标为 0。面积两次提高且早期同向才支持该配方下学习效率收益；只有零轮提高限于初始优势；末档趋同仅报告过程差异；种子方向相反报告无一致优势。以上分支均不追加训练。

## 本次验证边界

CPU 合成输入测试、CLI `--help`、离线汇总样例通过；Isaac smoke、正式训练、六套验证与真机均未验证，须由后续 GPU 步骤执行。

## 执行记录（2026-12-21 完成）

- 修正实现细节后完成：训练源码摘要固定为 `32c113c322e098377c82ca63e614af7f0ab7fd484478d09c48b9e9310f5c3f09`（入口脚本哈希单列于 entry_digest/manifest）；smoke 32 环境与普通 1024 环境初始化随机流不同，非 Actor 初值精确对齐只在正式 1024 环境审计；源评估验证目录按历史验证目录比对；日志迭代按 worker 实际 0..steps−1 检查。最终脚本 SHA-256 `2fa5d578975877e6e36642c99ecc69d2eb8d63f80863f4a5ac0ab0f262a701e8`。
- seed43 smoke（32 环境、2 轮、间隔 1）通过；seed43、42 各 1024 环境×480 轮连续训练与标准 fast/flat 评估通过；10201/10202/10203 六套独立验证通过；离线汇总 72 目标行、18 检查点、六套验证目录。全量 CPU 测试 28/28 通过。结果见 [summary.md](summary.md)、[manifest.json](manifest.json)。
- 真机未验证；模型资产、权重与原始日志仅保留本机。
