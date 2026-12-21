# 实验交接与待办

## 当前交接卡（每轮更新这里）

- **下一步 L04**　先运行 `python3 scripts/status.py` 和 `tail -60 runs/D-20261221-095224.log`。正式 D 在 tmux 会话 continual-D 中串行执行，勿重复启动。eval_A 完成后先核对 source 平地低速及 A 的 summary.md，再跟进 B 和 L06。
- **目标**　四天内优先拿到一组可解释的 D1H 迁移对照。方案 D 先 A 后 B。A 扩展速度范围，B 保持低速并改为崎岖地形。先保证基本对照，暂不加 LoRA、旋转跳跃、世界模型。
- **进度**　2026-12-21 09:52:58 CST Legion，L01–L03 已完成。实验基线 71cdf1c，正式启动版本 f783a20。源策略日志迭代 34/1000，最近存档 source/model_0.pt，下一存档第 200 轮。正式目录 runs/e1024_s1000_t600_i200_seed42/。正式效果与真机均未验证。
- **依赖**　原 Linux 的 env_isaaclab、CUDA、同级 DDT_Lab_EGG/ddt_ros2_control/urdfs。Git 不携带这些资源，也不携带训练检查点。
- **组会主问题**　与随机初始化相比，复用低速 Actor 在相同目标训练预算下能否更早达标？回测低速是否退化？参考 [Continual Humanoid Motion Learning](https://arxiv.org/abs/2610.04231)，本项目仅验证初始化收益。

## Linux 清单

- [x] **L01 环境预检**　核对 Python 3.11、CUDA、12 个资产散列和 ddt_lab 的实际来源。应指向本项目 source。失败时先查 README 跨机排错。若旧环境变量指向 Mac 或其他模型，确认同级资产后用 `unset DDT_MODEL_DIR` 再试。
- [x] **L02 短跑**　`bash run.sh --smoke`。看 `python3 scripts/status.py` 中 runs/smoke_seed42，五个训练组各 2 轮，A/B 评估文件齐全，报告有 SMOKE 标识。首次必须实际执行，不能把已跳过的旧结果算作重新验证。短跑指标不能用于汇报。
- [x] **L03 正式启动**　L02 通过且用户要求继续实验时，在 tmux 中运行下方命令。一次启动即包含 L04、L05，不用每项重新启动。启动后记录日志、会话名和最新迭代。
- [ ] **L04 A 验收**　查看正式目录的 source、A_scratch、A_transfer，核对低速源策略是否有效及高速评估。A 完成先读 summary.md，保留阶段性结果。源策略若未学会，不据此下迁移结论。
- [ ] **L05 B 验收**　核对 B_scratch、B_transfer 以及 rough 测试，检查两组均回测 flat。A 的权重不能作为 B 的源。只需补 B 时用 `bash run.sh --suite B` 并沿用原预算。
- [ ] **L06 组会材料**　核对 metrics.csv、curves.svg、summary.md。记录各组首次达到 70% 达标率的检查点、最终存活率和速度 MAE、低速回测及含源训练的总耗时。没达到就写未达到。单种子只报告初步趋势，优先保留失败案例。将主要数字写进本文件，跨机也能看到。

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
