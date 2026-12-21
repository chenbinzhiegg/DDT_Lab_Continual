# 实验交接与待办

## 当前交接卡（每轮更新这里）

- **下一步**　已停机就绪，不再自动启动。先 python3 scripts/status.py。0.4 m/s 已稳定达标，0.2 仍不足。若继续 A/B，先设计同等反馈对照，明确迁移的是 Actor 加反馈。校准权重只含策略，需 transfer.inherit 加载，不能直接恢复优化器。
- **目标**　四天内优先拿到一组可解释的 D1H 迁移对照。方案 D 先 A 后 B。A 扩展速度范围，B 保持低速并改为崎岖地形。先保证基本对照，暂不加 LoRA、旋转跳跃、世界模型。
- **进度**　2026-12-21 13:15 Legion，原 3600 轮已完成。推荐 runs/calibrate_r80_25c91dd793_seed742/source/model_80.pt，配套 562abaa，使用 scaled-pd。五个新测试种子下 0.4 m/s 达标 318/320。详见 [验收数据](results/source_diagnosis/validation.csv)。无在跑任务。
- **依赖**　原 Linux 的 env_isaaclab、CUDA、同级 DDT_Lab_EGG/ddt_ros2_control/urdfs。Git 不携带这些资源，也不携带训练检查点。
- **组会主问题**　与随机初始化相比，复用低速 Actor 在相同目标训练预算下能否更早达标？回测低速是否退化？参考 [Continual Humanoid Motion Learning](https://arxiv.org/abs/2610.04231)，本项目仅验证初始化收益。

## Linux 清单

- [x] **L01 环境预检**　核对 Python 3.11、CUDA、12 个资产散列和 ddt_lab 的实际来源。应指向本项目 source。失败时先查 README 跨机排错。若旧环境变量指向 Mac 或其他模型，确认同级资产后用 `unset DDT_MODEL_DIR` 再试。
- [x] **L02 短跑**　`bash run.sh --smoke`。看 `python3 scripts/status.py` 中 runs/smoke_seed42，五个训练组各 2 轮，A/B 评估文件齐全，报告有 SMOKE 标识。首次必须实际执行，不能把已跳过的旧结果算作重新验证。短跑指标不能用于汇报。
- [x] **L03 正式启动**　L02 通过且用户要求继续实验时，在 tmux 中运行下方命令。一次启动即包含 L04、L05，不用每项重新启动。启动后记录日志、会话名和最新迭代。
- [x] **L04 A 验收**　查看正式目录的 source、A_scratch、A_transfer，核对低速源策略是否有效及高速评估。A 完成先读 summary.md，保留阶段性结果。源策略若未学会，不据此下迁移结论。
- [x] **L05 B 验收**　核对 B_scratch、B_transfer 以及 rough 测试，检查两组均回测 flat。A 的权重不能作为 B 的源。只需补 B 时用 `bash run.sh --suite B` 并沿用原预算。
- [x] **L06 指标核对与记录（按用户要求暂缓 PPT 和讲稿）**　核对 metrics.csv、curves.svg、summary.md。记录各组首次达到 70% 达标率的检查点、最终存活率和速度 MAE、低速回测及含源训练的总耗时。没达到就写未达到。单种子只报告初步趋势，优先保留失败案例。将主要数字写进本文件，跨机也能看到。

### L03 默认命令（仓库根目录，Bash）

```bash
mkdir -p runs
set -o pipefail
bash run.sh 2>&1 | tee "runs/D-$(date +%Y%m%d-%H%M%S).log"
```

默认目录为 runs/e1024_s1000_t600_i200_seed42。预算是 1024 环境，源 1000 轮，每个目标 600 轮，每 200 轮保存。若显存不足，记录失败原因，用 --envs 512 统一重跑，目录会改变。中断后确认没有活跃进程，再复用原命令和原预算。状态脚本只读本机文件，不验证权重内容。若标记与文件不符，先查日志和备份，避免盲目重跑。指标和恢复限制详见 README。

## 记录（按时间追加）

- Mac 初始交接 · 71cdf1c · 默认 D 干跑、合成输入的 NP3O 更新、跨地形 Actor 加载、冻结、恢复和报告测试通过。Linux L01 待做。
- Mac 交接维护 · 增加 AGENTS.md、交接清单和只读状态检查，模拟运行锁、未完成检查点与缺失评估文件的测试通过。未启动训练。
- 后续记录格式 · 日期和机器｜实验源码提交｜命令与种子｜结果目录及检查点｜证据或报错｜运行状态｜下一步
- 2026-12-21 Legion（Linux，RTX 5070 Laptop 8 GB）｜实验基线 71cdf1c，接手 9d34fab｜只读检查无旧作业，bash run.sh --check 通过，Python 3.11、Torch 2.7.0+cu128、12 个资产及本仓库 ddt_lab 已核对。ROS Humble 的 scripts 抢先导入，f783a20 增加本地包标记后 env_isaaclab 下 python -m unittest discover -s tests -v 通过 5/5。训练源码摘要不变。
- 2026-12-21 Legion｜9d34fab，bash run.sh --smoke，seed 42｜runs/smoke-20261221-0950.log，runs/smoke_seed42/。首次 Isaac 短跑结束，五组均从零轮开始，存档 0、1、2 齐全，A/B 评估 11 个组合共 33 行，报告 SMOKE 标记和 SVG 已核验。仅验证链路。
- 2026-12-21 09:52:58 CST Legion｜f783a20，tmux continual-D 执行上方 L03 默认命令 bash run.sh，D、seed 42、无 freeze｜runs/D-20261221-095224.log，runs/e1024_s1000_t600_i200_seed42/，源码摘要与短跑一致。source 正在运行，日志迭代 34/1000，已存 model_0.pt。下一步 python3 scripts/status.py，按 L04 验收。
- 2026-12-21 10:18 Legion｜f783a20，默认 D seed 42 继续运行｜source 1000、A 两组 600 轮完成。stage_A/ 中已备份 28 条评估及报告。A 初始 Actor 与 source 末轮逐项一致，其他模型参数与随机组相同。源策略低速最高 7/64（800 轮），末轮 6/64，A 高速均未达到 70%。B_scratch 已启动，下一步 python3 scripts/status.py。
- 2026-12-21 10:40 Legion｜f783a20，tmux continual-D，bash run.sh，seed 42｜runs/e1024_s1000_t600_i200_seed42/。五组均未中断，source/model_1000.pt 和四个目标组 model_600.pt 已保存。22 个权重文件均可读取且模型参数有限。A、B 迁移初始 Actor 与源末轮一致，其余模型参数与对应随机组一致，优化器无历史。两次源策略低速评估文件完全一致。已核对 summary.md、curves.svg 和 metrics.csv，进程退出、锁空闲。下一条命令 python3 scripts/status.py。

### 2026-12-21 正式实验结果

每项 64 个环境，5 秒存活且后 4 秒速度 MAE 不超过指令的 20% 才算达标。下表为末轮，MAE 单位 m/s，仅统计存活者。无存活时记为缺失。所有组在各自测试的全部检查点均未达到 70% 达标率。

|组别及测试|存活数|达标数|MAE|平地 0.4 m/s 回测（存活数、达标数、MAE）|训练分钟（含源）|
|---|---:|---:|---:|---|---:|
|源策略平地 0.4|35|6|0.361|35、6、0.361|10.58|
|A 随机平地 1.2|21|0|0.682|21、2、0.204|6.26|
|A 迁移平地 1.2|9|0|0.589|20、0、0.364|16.87|
|B 随机崎岖 0.4|0|0|缺失|0、0、缺失|10.11|
|B 迁移崎岖 0.4|21|0|0.591|28、2、0.532|20.59|

源策略低速最高 7/64（第 800 轮）。迁移后低速达标从 6/64 降至 A 的 0/64、B 的 2/64。B 迁移在崎岖地形的第 0、200、400、600 轮存活数为 21、0、0、21，首末 MAE 从 0.339 升至 0.591。未观察到更早达标，源策略尚弱，不能推断迁移方法普遍无效。

训练日志中源策略最后 100 轮的平均回合长度均值为 58.7 控制步（约 1.17 秒），term_base_contact 均值为 1.000。建议先排查 base_link 接触终止和短回合原因。该日志含探索噪声，与固定指令评估分开解释。全流程约 48 分钟，五组净训练合计 43.23 分钟，共用源训练只计一次。
- 2026-12-21 Legion｜7741705，seed 42，bash run.sh --suite source --legs egg-dc 和 --legs scaled-pd（各先 --smoke）。EGG 历史 d1h_flat 的 DCMotor 刚度 40、阻尼 1，732281f 将共用腿部改成跳跃用隐式 PD 600/400/400、阻尼 8，原动作幅度未匹配。原模型回放 29 次接触时倾角均超过 108°，最低峰值力约 35 N，是真实翻倒。保留 1 N 终止阈值。第 1000 轮同预算，历史电机存活 62/64、达标 0/64。只缩小隐式腿部动作至 1/60、0.05、0.05，存活 64/64、达标 20/64，末 100 轮平均回合从 58.7 步升至 885.4 步。日志 runs/src-dc.log、runs/src-pd.log。
- 2026-12-21 Legion｜af7a429，bash run.sh --suite source --legs scaled-pd --precision --source 2000（先 --smoke），速度奖励权重 4、核宽 0.2，初始噪声 0.45、熵系数 0.001，评估不变。runs/src-prec.log 和 runs/src-check.log。第 1800 轮在 10042/10043/10044 分别达标 45/47/48 个，第 2000 轮 38/43/39 个（各 64），尚不稳定。[正式数据](results/source_diagnosis/flat.csv)、[接触及复测](results/source_diagnosis/replay.json)。CPU 测试 8/8，三种配置均已实际完成 Isaac 源策略短跑，未上真机。
- 2026-12-21 11:44 Legion｜训练代码 af7a429，延长脚本 c242320，env_isaaclab 下 python scripts/extend_source.py runs/e1024_s2000_t600_i200_scaled-pd_precision_seed42 --source 3600，seed 42，独立目录延长同组预算。按用户要求在 model_3000.pt 写入后暂停，已核验轮数、参数有限、优化器状态存在、GPU 释放。下一步按顶部命令续训剩余 600 轮，不再重复执行 extend_source.py。

- 2026-12-21 Legion｜af7a429 训练逻辑，335dd3c 接手。bash run.sh --suite source --legs scaled-pd --precision --source 3600 从 3000 完成剩余 600 轮，runs/src-resume3000.log，原目录 runs/e1024_s3600_t600_i200_scaled-pd_precision_seed42/。标准种子 10042 最后三个存档达标 21、25、27/64。额外复测见 runs/src-v3600.log。原策略不稳定。
- ca2323a、46c825b｜从原第 2000 轮另开冻结编码器的微调，runs/src-head.log 和 src-damped.log。前者 1200 轮达标 32/64。后者加入腿部平滑与轮速补偿，初始 53/64，800 轮降至 29/64，未采用。短跑和复测分别见 runs/smoke*、runs/src-holdout.log。
- 562abaa｜env_isaaclab 下 python scripts/calibrate_source.py runs/e1024_s3600_t600_i200_scaled-pd_precision_seed42/source/model_2000.pt，先 --smoke 后正式运行。冻结第 2000 轮 Actor，在 2048 环境随机指令 0–0.5 m/s 上用交叉熵法优化 11 个反馈参数，seed 742，80 轮。训练使用无观测噪声、无推搡和外力的平地配置，保留初始状态、质量和摩擦等随机化。日志 runs/src-cal.log、runs/src-validation.log。Actor 权重单独使用会丢失反馈。CPU 11/11，Isaac 验收 48 条，单一训练种子，真机未验证。
- 验收命令 python scripts/diagnose_source.py runs/calibrate_r80_25c91dd793_seed742 --iterations 60 70 80 --seeds 10042。标准 0.4 m/s 三次均为 64/64。独立种子 10201–10205 各自单独启动仿真，原 2000、3600 轮分别 201、129/320，校准 0、60、70、80 轮分别 268、318、317、318/320。末轮 0.2、0.3、0.4、0.5 m/s 均存活 320/320，达标 183、295、318、317/320。13:15 确认进程与 GPU 已释放。
