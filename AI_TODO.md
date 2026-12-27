# 实验交接与待办

## 当前交接卡（每轮更新这里）

- [x] **B-CL-03 完成**　[课程对照与反馈解耦](results/b_cl_03/summary.md)。主复测全高 143、141/192，课程 125、62；追加全高 157、140，课程 119、76。全高两种子双任务合计均过线，43 有分项未过。优先保留全高换图和在线反馈，仿真候选 control_seed42 末档。无在跑作业。
- [ ] **下一轮候选**　固定全高，增加训练种子并单独比较是否换图，核实 43 的弱分项。尚未启动。
- [x] **B-CL-02 完成**　[诊断报告和审计](results/b_cl_02/summary.md)。43 原高 79/192、半高 140、零高 154。持续欠速叠加地形波动。两轮同时加固定偏移出现反向闭环响应，不改正式策略。无活动作业。
- [x] B-CL-02 后续反馈和课程对照已在 03 执行。L01–L06 仅为历史记录。
- [x] **B-CL-01 已完成**　[报告、曲线及审计](results/b_cl_01/summary.md) · [任务书](B_CL_01.md)。42/43 四次连续训练、独立复测 102 格总矩阵已核验。bn_lr 崎岖 145、79/192，平地 190、153/192。两次均优于普通迁移，仅 42 双任务过线。无活动 B 作业，真机未验证。


- **历史 · A 组正式收尾（科研审查通过）**　[阶段总结与三张图](results/a_final/stage_report.md)、[完整结果索引](results/a_final/summary.md)。03a 修正表、03b 40 格/2560 回合与 04 18 档、72 条目标指标经独立复核。原始数据及结果已归档于 `40cf8ac`；03b 实际记录偏航而非计划的俯仰角速度，已勘误，不影响速度跟踪结论。无需追加 A 组实验，B 暂缓，真机未验证。
- **03a 勘误完成**　[勘误与完整更正表](results/a_cl_01/errata.md)、[更正 CSV](results/a_cl_01/forgetting_metrics_corrected.csv)。212 条 JSON 逐字段核对、16 行重算、31 个字段纠正；原报告副本与原表保留。140/192=72.92% 合计过线，但 10201 单项未过；0.06919<0.08 是存活者均值，不能判单回合通过。原 forgetting_metrics.csv 勿直接引用。两种子低速排序反转，旧列保持成立。

### 已完成与历史交接

- **2026-12-21 20:32 A-CL-01 完成**　[完整报告与汇总](results/a_cl_01/summary.md)。seed43 两组均从第 0 轮连续训练至 480 轮，无重启或协议偏差；普通净训练 287.70 s、PNN 359.17 s。标准低速普通 47/64、PNN 新列 64/64、冻结旧列 61/64（等于源）。三个独立测试种子末档合计：普通高速/低速 188/192、140/192；PNN 高速 188/192、新列低速 188/192、冻结旧列 191/192。普通迁移早期跌至 23/64，第 240 轮恢复至 59/64 后末档回落；PNN 新列由 30/64 恢复至 64/64。跨训练种子方向反转，不能单归因于 LoRA。CPU 13/13、18 档参数/BN/反馈/PNN 冻结与增量审计、六个验证目录哈希及 JSON/CSV 一致性均通过。目录 `runs/a_bn_lr_480_60_seed43_min0.5` 与 `runs/a_bn_lr_480_60_seed43_pnn_r4_l4_min0.5`，末档 model_480.pt。无活动作业，真机未验证；下一步等待审查。

- **2026-12-21 17:37 严格新区间 A 对照完成**　[完整报告与曲线](results/a_pnn/summary.md)。普通迁移已从第 180 轮原目录恢复至 480 轮，r4 LoRA-PNN 严格对照完成；训练指令均为 x∈[0.5,1.5]，无低速回放，B 暂缓。标准末档普通迁移高速/低速 62/64、63/64，PNN 高速 63/64、新列低速 38/64、冻结旧列 64/64。三个独立测试种子合计：普通迁移高速 188/192、低速 185/192；PNN 高速 190/192、新列低速 111/192、冻结旧列 191/192。普通迁移会暂时遗忘再恢复，PNN 仅冻结路由完整保旧技能。目录 `runs/a_bn_lr_480_60_seed42_min0.5` 与 `runs/a_bn_lr_480_60_seed42_pnn_r4_l4_min0.5`，末档 model_480.pt。CPU 13/13、严格短跑、18 个检查点核验及六个独立评估均通过；无活动作业，真机未验证。

- **2026-12-21 16:59 LoRA-PNN A 专项暂停**　[最新报告](results/a_pnn/summary.md)。两训练种子 r4 各 480 轮及三独立测试种子、全参数 PNN 480 轮和独立末档评估完成。独立高速 377/384、冻结旧列低速 382/384、新列低速 369/384；Actor 可训练参数减 91%，净训练时间约增加 25%。额度不足，停止严格新区间补充训练，普通迁移最新有效 model_180.pt（480 目标，runs/a_bn_lr_480_60_seed42_min0.5），未正式评估，严格 PNN 尚未启动。B 暂缓。后续按最新报告复现命令恢复，先确认用户授权。

- **2026-12-21 16:04 A 组专项完成**　详见 [最新 A 组诊断与改进](results/a_migration/summary.md)。仅冻结历史编码器及隐变量层 BN 运行统计，初始学习率 0.001→1e-5，其余训练协议保持。两个训练种子 42、43 各训练 480 轮，标准高速均 63/64、低速均 64/64；独立评估种子 10201–10203 合计高速 371/384、低速 384/384。已通过 70% 验收并复现，现无活动训练/评估。最优存档 runs/a_bn_lr_480_60_seed{42,43}/A_transfer/model_480.pt。B 按用户要求暂停。代码与报告未提交，旧实验保留。

- **旧待办（已由 A-CL-01 取代）**　A 组主对照与严格新区间补充均完成，等待用户决定是否继续 B 组、补充第二训练种子或整理组会材料；不要自动启动。先读 [LoRA-PNN 与严格区间报告](results/a_pnn/summary.md)，普通迁移诊断见 [A 专项报告](results/a_migration/summary.md)。
- **初始目标（历史）**　四天内优先拿到一组可解释的 D1H 迁移对照。方案 D 先 A 后 B。A 扩展速度范围，B 保持低速并改为崎岖地形。先保证基本对照，暂不加 LoRA、旋转跳跃、世界模型。
- **进度**　2026-12-21 20:32 CST Legion，A-CL-01 已完成。严格 seed42/43 两组对照及独立评估均已落盘；seed43 显示普通迁移末档保持不稳定、PNN 新列方向反转、冻结旧列稳定。B 暂缓，真机未验证。
- **依赖**　原 Linux 的 env_isaaclab、CUDA、同级 DDT_Lab_EGG/ddt_ros2_control/urdfs。Git 不携带这些资源，也不携带训练检查点。
- **初始组会问题（历史）**　与随机初始化相比，复用低速 Actor 在相同目标训练预算下能否更早达标？回测低速是否退化？参考 [Continual Humanoid Motion Learning](https://arxiv.org/abs/2610.04231)，本项目仅验证初始化收益。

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

### 2026-12-21 新版 A/B，反馈固定

- Legion，代码 50ef906，tmux src-ab，日志 runs/src-ab.log。运行 `bash run.sh --calibrated runs/calibrate_r80_25c91dd793_seed742/source/model_80.pt --steps 480 --interval 120`，先加 --smoke 验证，再执行正式命令。runs/e1024_s80_t480_i120_scaled-pd_precision_shared_4bee4bd155_seed42/，A 阶段保留于 stage_A/。为在 14 点前结束，四组统一用 1024 环境、480 轮、间隔 120，训练种子 42，测试 10042。与旧 600 轮实验的任务配置不同。无额外训练。13:52 进程、tmux 已退出。
- 两种初始化均使用 scaled-pd、precision 和相同 11 个固定反馈参数。随机组也使用了低速训练所得反馈，不能视为完全无先验。迁移组额外继承第 2000 轮 Actor 和观测统计量。校准 80 轮的导入文件在报告中记为 source 80。两组总时间均含相同源训练和校准成本 24.67 分钟，不含启动、评估与调参试验。
- CPU 12/12，短跑、正式 `python scripts/audit_transfer.py runs/e1024_s80_t480_i120_scaled-pd_precision_shared_4bee4bd155_seed42 --final` 通过。20 个目标存档参数有限，固定反馈一致，同任务初始 Critic、噪声与环境相同，优化器均为空。43 条评估与 JSON 一致。无组在目标任务达到 70%。每项 64 回合，按第 0、120、240、360、480 轮排列。
- A 高速达标数随机全零，迁移 33、0、0、0、0。末轮存活 14/64 和 64/64，存活者 MAE 1.687 和 1.220 m/s。迁移低速从 63 降至 10，随机末轮 0。含源分别 29.74、29.51 分钟。
- B 崎岖达标数随机全零，迁移 2、7、1、9、16。末轮存活 0/64 和 46/64，存活者 MAE 缺失和 0.129 m/s。迁移低速从 64 降至 37，随机末轮 0。含源分别 33.37、33.39 分钟。
- 相同 Actor 在独立源评估与迁移第 0 轮的低速或崎岖达标数相差至多 1 个回合，权重核验一致。比较退化采用各自第 0 轮。仅说明本次预算内的趋势。
- 2026-12-21 17:37 Legion｜训练源码摘要 `32c113c322e098377c82ca63e614af7f0ab7fd484478d09c48b9e9310f5c3f09`，本组源码、报告和汇总数据纳入 Git；模型与原始日志仍仅在本机。普通迁移从 `runs/a_bn_lr_480_60_seed42_min0.5/A_transfer/model_180.pt` 恢复，PNN 从同源独立开始；命令见 [报告复现节](results/a_pnn/summary.md)。普通迁移 290.04 s、PNN 359.11 s。标准末档高速/低速：普通 62/64、63/64；PNN 63/64、新列低速 38/64、冻结旧列 64/64。独立 10201–10203 合计高速/低速：普通 188/192、185/192；PNN 190/192、新列低速 111/192、冻结旧列 191/192。普通低速第 120 轮最低 32/64 后恢复；PNN 新列末档未通过 70%。日志 `runs/a-strict-ft-resume.log`、`runs/a-strict-pnn-480.log` 和六份 `*_strict.log`。CPU 13/13、两组严格 Isaac 短跑、18 个目标检查点参数/BN/反馈/父列核验通过。所有训练与评估已退出，B 不执行，真机未验证。下一步由用户决定，不自动开新实验。

- 换对话核对｜严格组两份 480 轮权重摘要与报告一致，GPU、进程和 tmux 无遗留作业。建议先只读分析 strict_metrics.csv，见 HANDOFF.md 顶部。未启动训练或评估。

- 科研交接｜基线 a77a887。严格 seed42 只读复核完成，新增 HANDOFF.md 顶部 A 组收尾计划。当前只更新文档，未改训练代码，未启动新训练或评估。下一项为 A-CL-01，按顶部入口执行。
- 2026-12-21 20:32 Legion｜A-CL-01，源码摘要 `32c113c322e098377c82ca63e614af7f0ab7fd484478d09c48b9e9310f5c3f09`，seed43，严格 x∈[0.5,1.5]。按 [plan](results/a_cl_01/plan.md) 串行执行普通迁移与 r4 LoRA-PNN 各 480 轮及 10201–10203 独立验证，日志 `runs/a_cl_01_logs/`。目录 `runs/a_bn_lr_480_60_seed43_min0.5`、`runs/a_bn_lr_480_60_seed43_pnn_r4_l4_min0.5`，末档 model_480.pt。普通净训练 287.70 s、PNN 359.17 s；标准末档高速/低速普通 64/64、47/64，PNN 63/64、新列 64/64、冻结旧列 61/64。独立末档合计普通高速/低速 188/192、140/192；PNN 高速 188/192、新列低速 188/192、旧列 191/192。普通迁移未复现 seed42 末档恢复，PNN 新列方向反转；冻结旧列复现保持。CPU 13/13、18 档审计、六验证哈希与 JSON/CSV 一致性通过，[完整报告](results/a_cl_01/summary.md)。无执行偏差、无活动作业、未提交 Git、真机未验证。停止等待审查；后续若获准优先 A-CL-03，不自动启动 02–04 或 B。

- 科研复审｜A-CL-01 两种子 212 条原始评估与明细一致，seed43 两组各 480 轮，核对 18 档关键项。发现派生 CL 指标混用方法及 70% 门槛误判。已写入 HANDOFF.md 顶部勘误和 03a/03b 方案。仅更新交接，原报告及脚本尚待执行 AI 修正，未启动新训练或仿真。

- A 组收尾安排｜用户指定 03、04 一次执行后统一审查。HANDOFF.md 顶部已补全 04 双种子随机初始化对照及统一验收要求，取代此前 03 后暂停的安排。本次只更新文档，未执行实验。
- 2026-12-21 Legion｜A-CL-03a 零 GPU 完成，基线 a77a887、源码摘要 `32c113c322e098377c82ca63e614af7f0ab7fd484478d09c48b9e9310f5c3f09`。修复 `scripts/audit_a_cl_01.py` 的完整唯一键索引，新增独立入口 `scripts/correct_a_cl_01.py` 与乱序/重复/缺失回归测试。212 条 JSON 逐字段核对，16 行重算纠正 31 个字段；原报告副本 SHA256 `1dc31b03…` 与原 CSV 保留。交付 [勘误](results/a_cl_01/errata.md)、[更正表](results/a_cl_01/forgetting_metrics_corrected.csv)，summary 正文及 16 行表格同步。03a 相关 16 项 CPU 测试通过；全量测试另含正在实现的 04 新测试。140/192 合计过线但 10201 未过；0.06919<0.08 为存活者均值。下一步执行 03b，GPU 尚未启动、未提交 Git、真机未验证。
- 2026-12-21 Legion｜A-CL-03b 完成，源码摘要 `32c113c3…`，脚本 `scripts/a_cl_03.py` SHA-256 `8acaa6a4…`。修正批处理建场方式后完成 0.4 矩阵 15 格（87.03 s，parity 3/3）与速度扫描 25 格（173.25 s），40 格无缺项，轨迹/汇总在 `runs/a_cl_03/` 与 `results/a_cl_03/`。关键：seed42 新列 0.4 达标 50→47→35/64、σ 0.0428→0.1068、未存活 0→3→3；seed43 普通 58→51→44、超差 5→8→13、未存活 1→5→7，机制混合；0.2/0.3/0.5 普通组也下降，0.8 不退化，1.5 源仅 2/64 不作遗忘证据。CPU 28/28 通过，无活动作业，未提交 Git，真机未验证。
- 2026-12-21 Legion｜A-CL-04 完成，脚本 `scripts/a_cl_04.py` SHA-256 `2fa5d578…`，源码摘要 `32c113c3…`。seed43 smoke 通过；seed43、42 各 1024 环境×480 轮随机训练与标准 fast/flat 评估通过；10201–10203 六套独立验证通过；18 检查点、72 目标行审计与离线汇总通过。随机组标准/独立高速末档均 0，普通迁移九档面积 0.9268/0.8896、首次≥45 为 60/120 轮、独立末档均 188/192；随机净秒 303.60/302.48，普通 287.70/290.04。统一交付见 [A 组收尾总结](results/a_final/summary.md)。停止等待科研负责人复核；未提交 Git、真机未验证。

- 科研负责人确认 A 组收尾，新增阶段总结与可复现曲线图；修正 03 角速度字段说明和最终报告参数表述。无新增训练或仿真。

- 2026-12-27 Legion Linux｜抓取后 main 与 origin/main 同为 dba2d23。仅拟定 B-CL-01，未启动训练，无新增日志或检查点。python3 scripts/status.py、bash run.sh --dry-run、env_isaaclab CPU 28/28 通过，校准源哈希匹配。沙箱内未见训练进程，GPU 和 tmux 状态未核实。恢复时先运行 python3 scripts/status.py 并按任务书预检。新 Isaac 实验及真机未验证。

- 2026-12-27 Legion｜2cc6bd0，env_isaaclab，python -u scripts/b_cl_01.py all。日志 runs/b_cl_01/all.log，四组 B_transfer/model_480.pt 均完成，进程正常退出。CPU 30/30、两臂 Isaac 短跑、36 档审计及 6528 回合评估通过。见 results/b_cl_01/summary.md。复核命令 python scripts/b_cl_report.py。未上真机。

- 2026-12-27 Legion Linux｜回放入口 b293173，python -u scripts/b_cl_02.py all 和 python -u scripts/b_cl_02_probe.py。沿用 B-CL-01 bn_lr 两个 model_480.pt，未训练。初版排除，日志 runs/b_cl_02/isolated/all.log、runs/b_cl_02/probe.log。CPU 34/34，Isaac 24 格 1536 回合，六格历史人数完全复现。已退出，真机未验证。离线复核 python scripts/b_cl_02_probe.py report && python scripts/b_cl_02_report.py。

- 2026-12-27 Legion Linux｜训练与反馈 8bf733f，python -u scripts/b_cl_03.py、python -u scripts/b_cl_03_feedback.py 和 python -u scripts/b_cl_03_extra.py run。训练无恢复，四组 runs/b_cl_03/{control,course}_seed{42,43}/B_transfer/model_480.pt 齐全。日志 all.log、feedback.log、extra*.log、debug.log。追加评估中断后补全。CPU 36/36，Isaac 96 格主矩阵、24 格追加及 18 格诊断。全部结束，真机未验证。复核 python scripts/b_cl_03_report.py && python scripts/b_cl_03_extra.py。
