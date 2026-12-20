#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
case " $* " in
  *" --dry-run "*|*" --help "*|*" --report "*) exec python3 study.py "$@" ;;
esac
if [[ "$(uname)" != Linux ]]; then
  echo 'Isaac Lab 训练需要 Linux。Mac 上请用 bash run.sh --dry-run' >&2
  exit 2
fi
if [[ "${CONDA_DEFAULT_ENV:-}" != env_isaaclab ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate env_isaaclab
fi
export PYTHONPATH="$PWD/source/ddt_lab:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DDT_MODEL_DIR="${DDT_MODEL_DIR:-$PWD/../DDT_Lab_EGG/ddt_ros2_control/urdfs}"
exec python -u study.py "$@"
