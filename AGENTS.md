# DDT_Lab_Continual 接手指南

先读 [AI_TODO.md](AI_TODO.md) 顶部的交接卡，再按需查 [README.md](README.md)。交接卡记录进度，本文件保留长期协作规则。用户当前指示优先。

## 每次接手

在本仓库根目录运行以下只读检查。先确认本机状态，再决定是否需要继续已有进程。

```bash
uname -s
git status -sb
git log -1 --oneline
python3 scripts/status.py
bash run.sh --dry-run
```

Linux 另查 `nvidia-smi`、`pgrep -af 'study[.]py|worker[.]py'` 及已有的 tmux 会话。结合进程工作目录、运行锁和日志判断。锁文件存在不代表正在训练，父进程退出也可能留下 worker。不要重复启动或结束他人的作业。

- 用户说“继续实验”时，从交接卡第一项未完成工作往下做。已有进程就先查进度。只问状态或讨论方案时不启动训练。
- Mac 负责编辑、干跑和 CPU 测试。Linux 用现有 env_isaaclab 做预检、短跑、训练和评估。不要在共享环境重装 ddt_lab，不改同级 EGG、SuperMimic 或模型资产。按 README 排查路径、版本与显存。
- 目标是给组会提供可信的小规模对照。默认 D 依次跑 A、B，共享同一个低速平地源策略。只继承 Actor，目标组重建 Critic、探索噪声和优化器。同组断点恢复才恢复优化器。更改实验变量时注明原因，保留旧结果。
- 修改后跑相关测试。Mac 可用 `conda run -n mujoco_env python -m unittest discover -s tests -v`，Linux 在 env_isaaclab 内用 `python -m unittest discover -s tests -v`。这些是合成输入测试。涉及 Isaac 的改动还要在 Linux 重新做短跑，确认没有跳过旧标记。
- 训练前留意 study.py 的源码摘要。根目录 Python 文件、source 下 Python 文件及资产清单变化会阻止旧目录续跑。先核对原版本和在跑任务，不删结果、不改 plan.json 绕过检查。单改文档不会触发这个问题。

## 每次交接

1. 结束一轮实验、换机器、暂停、出现阻塞或有实质变更时，更新 AI_TODO.md 顶部交接卡和清单，并在末尾追加简短记录。纯问答无需改文件。
2. 交接要留下实验用的代码提交、机器、命令、日志目录、当前检查点、是否仍在运行、验证范围和下一条命令。没有测到的写“未验证”。有结果时给出关键数字和相对路径。
3. 只提交相关源码、文档和必要的汇总数据。不要提交模型资产、权重、原始日志、密钥或环境目录。中文回复，先说进度和下一步，明确区分 CPU 测试、Isaac 仿真与真机。
4. 本地文件不会自动跨机。交接改动应纳入 Git。按用户授权的同步方式交付。若 origin 是本地 .bundle，不能靠 git push 更新它。需要离线交接时，在确认提交后用 `git bundle create ../DDT_Lab_Continual-$(git rev-parse --short HEAD).bundle --all` 导出新包并用 git bundle verify 核验。不要覆盖另一台机器上未合并的工作。
