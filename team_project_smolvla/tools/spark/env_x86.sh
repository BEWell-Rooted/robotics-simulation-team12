# dell05(x86) 에서 실행 전에 source 한다 (~/.bashrc 는 고치지 않는다).
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate tp-arena
export W="$HOME/tp_smolvla"
export LW="$W/lightwheel_rby1_transfer"
export TP="$W"
export LOG_DIR="$W/run_logs"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
