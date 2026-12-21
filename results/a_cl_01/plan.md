# A-CL-01 执行方案：严格新区间第二训练种子连续复现

- 基线提交：`a77a887`；实验前工作区仅 `AI_TODO.md`、`HANDOFF.md` 有未提交交接变更。
- 问题：在不重启仿真的独立训练中，普通迁移会否先退化再恢复？r4 新列会否再次出现低速失分和速度波动增大？冻结列应保持源行为。
- 假设：seed43 可复现严格 seed42 中普通迁移先退化后恢复、r4 新列低速失分且速度波动增大、冻结旧列保持源行为的现象。早期高速优势为探索项。
- 范围：只执行普通迁移与 r4 LoRA-PNN 的连续 seed43 训练、标准九档及六次独立验证；不执行 B、PPT、真机、rank 扫描或 A-CL-02–04，不修改训练/评估源码，不提交 Git。

## 预检（2026-12-21，Linux Legion）

- 机器：Linux，NVIDIA GeForce RTX 5070 Laptop GPU；实验前 GPU 15 MiB，无 study/worker/a_ablation 活动进程，无 tmux 会话。
- 环境：`env_isaaclab`，Python 3.11，Torch 2.7.0+cu128，CUDA 12.8；`ddt_lab` 指向本仓库 `source/ddt_lab`；Isaac Lab 与资产路径经 `study.preflight()` 核验。
- 资产：`DDT_MODEL_DIR=/home/egg/DDT_ALL/DDT_Lab_EGG/ddt_ros2_control/urdfs`。
- CPU 测试：`python -m unittest discover -s tests -v`，13/13 通过。原协议已有严格短跑，本计划不重复。
- 源码摘要：`32c113c322e098377c82ca63e614af7f0ab7fd484478d09c48b9e9310f5c3f09`。
- 共同源：`runs/calibrate_r80_25c91dd793_seed742/source/model_80.pt`，SHA-256 `4bee4bd1556d0529f133f774f6bac889a2c51efb6b3e2120de92c326840f1c42`。
- 两个目标训练目录及六个验证目录实验前均不存在。

## 共同配置

两组从同一校准源开始，目标训练 seed43，D1H 平地 x∈[0.5,1.5]，y/yaw=0，无旧指令回放。1024 环境 × 24 步 × 480 轮，每组 11,796,480 交互。scaled-pd、precision、11 参数固定反馈、原奖励和随机化、噪声 0.45、初始 LR 1e-5、自适应 KL 0.01。冻结编码器和隐变量层 BN 统计，输入归一化继续更新，projector BN 不在冻结范围。重建双 Critic、噪声和优化器。PNN 基权重和旧列冻结，alpha=1，LoRA 与侧向秩均 4。普通迁移沿用 bn_lr。实际配置除种子、输出路径与必要的方法差异外须与严格 seed42 一致。

## 操作顺序

在仓库根目录串行执行，每项成功并核对输出后再继续。标准评估由 train 自动执行。

```bash
set -euo pipefail
logs=runs/a_cl_01_logs
mkdir -p "$logs" results/a_cl_01
ft=runs/a_bn_lr_480_60_seed43_min0.5
pn=runs/a_bn_lr_480_60_seed43_pnn_r4_l4_min0.5
python -u scripts/a_ablation.py train --variant bn_lr --command-min 0.5 --steps 480 --interval 60 --seed 43 2>&1 | tee "$logs/ft.log"
python -u scripts/a_ablation.py train --variant bn_lr --command-min 0.5 --pnn-rank 4 --lateral-rank 4 --steps 480 --interval 60 --seed 43 2>&1 | tee "$logs/pnn.log"
for run in "$ft" "$pn"; do
  for ev in 10201 10202 10203; do
    python -u scripts/a_ablation.py validate --run "$run" --eval-seed "$ev" --checkpoints 360 420 480 2>&1 | tee "$logs/$(basename "$run")_$ev.log"
  done
done
```

## 固定评估

标准评估 10043，0 至 480 每 60 轮；额外 10201–10203 各自独立建场评估 360/420/480。保留源策略测试。普通及新列测 1.2/0.4，A_retained 测 0.4。每项 64 环境，250 步，前 50 步预热，后 200 步机身前向速度 MAE，任一步终止、超时或速度非有限均失败。存活且 MAE ≤ 指令的 20% 才达标，分母全环境，70% 门槛不变。无探索，关闭观测噪声、推搡和重置外力，其余随机化不变。速度指标只对存活者按人数加权，无存活记缺失。保留原始分数，不选择最佳档替代末档。

## 预先约定的分析

1. 主比较为三个额外测试种子末档普通与新列低速达标率差、各自相对源的变化，并列高速达标率和 MAE。按训练种子 42、43 分列，再按评估种子列明存活、达标、存活超差、未存活、mean_speed、speed_std、MAE。检查 360→420→480 的变化。speed_std 是回合内速度标准差的存活者均值，不能当作跨种子误差条。
2. 标准九档低速成功率 S，记录最低点及轮次、最大下降 S₀−min(S₀…S₄₈₀)、末档下降 S₀−S₄₈₀、恢复量 S₄₈₀−min(S₀…S₄₈₀)。是否跌破再回到 70% 单列，同时报告连续数值。高速首次过线只取实测档，未过写未达到，九档梯形积分除以 480。不同测试协议不拼接。
3. 同评估种子源低速 L、末档旧任务 O、末档高速 H。AA₂=(O+H)/2，AIA₂=(L+AA₂)/2，FM₂=L−O，BWT₂=O−L。PNN 的 O 使用旧列。新列低速单列。记录源高速零样本成绩。缺匹配参考不报论文 FWT/IM。报告 Actor 可训练/总参数、全模型可训练参数、交互量、目标净秒、评估耗时及含源成本。两个训练种子共享源，不将测试回合当训练重复。
4. 若普通迁移再恢复且新列再退化，优先 02 和 03。若普通不恢复，标明恢复的种子或重启依赖尚待区分。若新列不退化或方向反转，报告异质性，跳过针对低秩的扩展，优先看 03。若两组均退化而旧列保持，强调路由收益。任一结论都不以过线替代效应大小。

## 成本、停止与验收

参考历史净训练共约 11 分钟，含评估暂估 16–26 分钟。遇资源冲突、摘要不符、目录冲突、配置偏离、非有限参数、异常中断或旧列漂移，保留现场、记录最后有效档并停止相关工作。禁止擅自降环境数、续跑中断的正式组或因成绩差重抽种子。单次评估失败可核实权重后仅补缺项并记录。两组均由 0 连续到 480，核验 18 档轮次、参数有限、优化器状态、反馈只应用一次、BN、归一化计数、初始动作与源一致、非 Actor 初始化匹配、旧列逐张量等于源、基权重冻结、训练后适配与侧向增量非零。核对六个验证目录权重哈希、原始 JSON 与 CSV 逐条一致。失败结果照实验收，流程缺失标为未完成。

## 交付

原始 plan、YAML、TensorBoard、日志、全部模型及 test_*.json 保留于 runs/。在 results/a_cl_01/ 保存 plan.md、manifest.json、checkpoint_audit.json、metrics_seed43.csv、comparison_seed42_seed43.csv、forgetting_metrics.csv、summary.md。报告依次列目的、执行偏差、配置与核验、标准九档、三种子明细、跨训练种子比较、失败分解与波动、CL 指标、成本、逐假设结论及局限、证据路径和作业状态。更新 AI_TODO.md 顶部与末尾，停止等待审查。
