# DDT_Lab_Continual · D1H 运动策略迁移

**AI 接手**　先读 [AGENTS.md](AGENTS.md) 和 [当前交接卡](AI_TODO.md)，运行 `python3 scripts/status.py` 查看本机进度。

**问题**　低速平地学到的控制策略，能让同一台 D1H 更快学会高速行驶或通过崎岖地面吗？

基于 DDT_Lab_EGG 的 c7a332678f80a2aa9a98cbf1a784dcd7d36962b0，保留其 Isaac Lab 环境、执行器与 NP3O。受 [Continual Humanoid Motion Learning](https://arxiv.org/abs/2610.04231) 启发，只检验策略初始化的收益。这里不训练 LoRA-PNN，也没有自主进化或真机控制。

## Linux 上手

推荐从 GitHub 获取最新交接卡。已有克隆先检查工作区，在干净的 main 分支运行 `git pull --ff-only`。首次使用运行以下命令。

```bash
cd ~/DDT_ALL
git clone https://github.com/chenbinzhiegg/DDT_Lab_Continual.git
cd DDT_Lab_Continual
python3 scripts/status.py
```

离线时，将 DDT_Lab_Continual.bundle 放到 Linux 的 ~/DDT_ALL，与已有 DDT_Lab_EGG 文件夹并列。只在首次安装时克隆。

```bash
cd ~/DDT_ALL
git clone DDT_Lab_Continual.bundle DDT_Lab_Continual
cd DDT_Lab_Continual
bash run.sh --check
bash run.sh --smoke && bash run.sh
```

建议在 tmux 里运行最后一行。默认 D 顺序是源训练、A 两组和评估、B 两组和评估。各组串行共用一张 GPU。smoke 使用 32 环境，每组只更新 2 次，评估 10 步，单独存档，不能用于汇报。首次需要多次启动 Isaac Sim。完整运行时间和能否收敛需实测。若只有少量时间，优先 B 可用下面的单项命令，之后默认运行能复用已完成组。

| 命令 | 用途 |
|---|---|
| bash run.sh --dry-run | Mac 或 Linux 查看计划，不加载仿真器 |
| bash run.sh --suite B | 只做源训练和地形迁移对照 |
| bash run.sh --suite A | 只做源训练和速度扩展对照 |
| bash run.sh --suite A --freeze | 追加 A 的冻结策略头第一层对照 |
| bash run.sh --envs 512 --source 400 --steps 200 --interval 50 | 缩短预算的探索版，单独存档 |
| bash run.sh --seed 43 | 第二个独立种子 |
| bash run.sh --report | 用同一组预算和种子的已有结果重建图表 |

中断后重复原命令，跳过已完成组，同组从最近一次完整检查点恢复参数、优化器、归一化计数、学习率和约束系数。仿真状态及 RNG 重新开始，恢复结果不保证逐位一致。保持原参数以复用目录。不要在同一目录同时跑两个训练进程。要完全重跑请先移走对应实验目录。

## 先看这三处

1. [study.py](study.py) 的 STAGES、SPEED、PROBE 定义迁移对照和速度。
2. [transfer.py](transfer.py) 的 inherit 只载入 Actor（包括历史编码器、归一化计数及 BatchNorm 状态）。Critic、代价网络、动作探索标准差、优化器均按目标任务重新初始化。可选冻结只冻结 Actor 输出 MLP 第一层线性变换，历史编码器仍可学习。
3. [worker.py](worker.py) 的 config 和 evaluate 定义任务及统一测试。配置来自 [D1H 原环境](source/ddt_lab/ddt_lab/tasks/manager_based/locomotion/robots/d1h/rough_env_cfg.py)。

| 组 | 训练指令 m/s | 地形 | 训练初值 |
|---|---|---|---|
| source | 0–0.5 | 平地 | 随机 |
| A_scratch / A_transfer | 0–1.5 | 平地 | 随机 / source Actor |
| B_scratch / B_transfer | 0–0.5 | 随机起伏地形 | 随机 / source Actor |

只发前进指令，横向、偏航指令为零。保留 Isaac Lab UniformVelocityCommand 的小速度死区。A 是速度范围扩展，包含低速。B 使用 EGG Rough 的高度扫描和随机高度场子地形，噪声范围 ±2.5 cm、量化 5 mm，关闭地形课程，不包含楼梯。B 的 Critic 比平地多扫描输入，因此跨地形不能整网续训。每个目标组独立从相同种子开始，B 不继承 A。默认 1024 环境、每轮 24 步，源策略 1000 轮、目标各 600 轮，每 200 轮存档，包含第 0 轮。这是初探预算，低于原 EGG 的完整训练配置。

## 汇报时读什么

默认目录 runs/e1024_s1000_t600_i200_seed42/。打开 summary.md 看各组末次表现，curves.svg 可直接插入幻灯片，metrics.csv 含所有检查点。source.json 和各组 JSON 含训练秒数、可训练参数量。各组子目录存环境、网络配置和 TensorBoard 数据。时间不含启动/评估，纳入源训练时按每个迁移任务独立计算。

- 每个检查点最多 64 个并行环境，测试种子为训练种子加 10000，无探索噪声。关掉观测噪声、推搡和外力，保留初态和其余随机化。每次重置用相同测试种子。测试平地 0.4、平地 1.2、崎岖 0.4 m/s。所有目标组都回测平地低速。只有完成 B 后才有崎岖结果。
- 每回合 5 秒，首秒用于加速，其余 4 秒计算机身前向速度平均绝对误差 MAE。提前结束或出现非有限速度都算失败。表中 MAE 只统计存活者，必须同时看存活率。达标率以所有环境为分母，要求存活且 MAE 不超过指令的 20%。这是一项自定义仿真指标。
- 先看 source 在平地低速是否有效。若源策略本身没学会，不能解释为迁移失败。再比较两组相同迭代下的达标率以及首次达到 70% 达标率的检查点，未达到就如实记录。看低速回测是否退化。单种子只作趋势，固定速度不能代表全部地形与指令。
- 主实验不用旧的 EGG 权重。不能把从检查点继续优化等同于只继承策略，也不能直接比较 A 和 B 的奖励总分。

## 跨机检查与排错

参考旧项目 docs/Mac实验指南.md、docs/05_Linux验证报告.md 与 EGG docs/troubleshooting_zh.md。复用原 Linux env_isaaclab（Python 3.11、Isaac Sim 5.1、Isaac Lab 2.3.2、Torch 2.7 CUDA）。不在共享环境重新安装 ddt_lab。run.sh 将本仓库源码放在首位，预检和启动后分别核对路径。若找不到 isaaclab，先核对原安装是否仍指向 ~/Tools/IsaacLab。

- 资源默认读取 ../DDT_Lab_EGG/ddt_ros2_control/urdfs，或显式 export DDT_MODEL_DIR=/完整路径/urdfs。不要使用旧 Mac 资产。预检按 SuperMimic 留存的 SHA-256 清单核对 D1H URDF 与 11 个网格，失败时检查路径和 Git LFS 文件，不改散列。若之前 source 过其他仓库，可先 unset DDT_MODEL_DIR。
- 若 CUDA 内存不足，改用 --envs 512，整组预算保持一致。旧执行器参数与当前版本不同，不混用跨版本成绩。这里使用 Isaac Lab 物理步 5 ms、控制步 20 ms，未使用 MuJoCo。
- Mac 上用 conda run -n mujoco_env python -m unittest discover -s tests -v。测试使用真实 NP3O 和合成观测，模拟 Isaac 接口。Linux 的 --smoke 才会检查物理仿真、配置和资产能否共同运行。
