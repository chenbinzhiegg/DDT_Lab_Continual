# B-CL-01 预注册 · 2026-12-27 Legion

基线 ff6d125 加 scripts/b_cl_01.py，训练摘要 08b157eac6ffea7b3cfef470de8aacf83ce413f2231e71a9db0c7d5374b4af29。
输入 4bee4bd1556d0529f133f774f6bac889a2c51efb6b3e2120de92c326840f1c42。
采用[任务书](../../B_CL_01.md)全部设置和判据。scaled-pd、precision、1024 环境、480 轮、每 60 轮，42 baseline → bn_lr，43 反序。两地形各 36 格标准测试、12 格末档独立测试及 3 格共同源。预计约 60 GPU 分钟，按实测更新。

在仓库根目录执行，日志位于 runs/b_cl_01/。all 包含 smoke、train 和 validate，已完成步骤复核后跳过。

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
export PYTHONPATH="$PWD/source/ddt_lab:$PWD:$PYTHONPATH"
export DDT_MODEL_DIR="$PWD/../DDT_Lab_EGG/ddt_ros2_control/urdfs"
python scripts/b_cl_01.py dry-run
python -u scripts/b_cl_01.py all
python scripts/b_cl_report.py
```
