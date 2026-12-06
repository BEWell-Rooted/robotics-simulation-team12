# Spark 에서 실행 전에 source 한다 (~/.bashrc 는 고치지 않는다).  source ~/tp_smolvla/tools/env.sh
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate tp-arena
export W="$HOME/tp_smolvla"
export LW="$W/lightwheel_rby1_transfer"
export TP="$W"
export LOG_DIR="$W/run_logs"
export PYTHONUNBUFFERED=1
# aarch64 의 Isaac Sim 은 libgomp 를 먼저 올려야 뜬다 (Isaac Sim 이 시작할 때 직접 안내하는 설정, NVIDIA 설치 문서에도 있음).
# run_python.sh 는 기존 LD_PRELOAD 를 유지한 채 conda 의 libstdc++ 를 앞에 붙인다.
export LD_PRELOAD="/lib/aarch64-linux-gnu/libgomp.so.1"
