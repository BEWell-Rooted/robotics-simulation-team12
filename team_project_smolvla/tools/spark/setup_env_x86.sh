#!/usr/bin/env bash
# x86 서버(dell05 = hg-robotlab, RTX 3090 ×4, 드라이버 580)에 평가용 conda 환경 tp-arena 를 만든다. lock 그대로 (x86 이라 torch 2.7.0+cu128 포함).
# sudo 없음, ~/.bashrc 수정 없음, 기존 ~/isaac (.venv-isaac 등)·다른 conda 환경은 건드리지 않는다. 레포는 ~/tp_smolvla/ 아래.
#   bash setup_env_x86.sh        (서버에서)
# Isaac Sim EULA 는 이 스크립트가 답하지 않는다 → 형근이 한 번 직접 수락한다.
set -uo pipefail
W="$HOME/tp_smolvla"
ENV=tp-arena
LOCK="$W/lightwheel_rby1_transfer/vla_lab/requirements-lock.txt"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
for d in lightwheel_rby1_transfer rby1-sim-isaac IsaacLab_RS lerobot; do [ -d "$W/$d" ] || { echo "MISSING $W/$d"; exit 1; }; done
echo "=== $(date '+%F %T') create env $ENV"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.11.16 || exit 1
conda activate "$ENV" || exit 1
conda install -y -c conda-forge ffmpeg=7.1.1 pinocchio=4.1.0 || exit 1
echo "=== $(date '+%F %T') lock (--no-deps, 한 번에)"
python -m pip install "setuptools==81.0.0" || exit 1
python -m pip install --no-build-isolation --no-deps flatdict==4.0.1 || exit 1
grep -v -E "^(flatdict|setuptools)==" "$LOCK" > "$W/lock_x86.txt"
python -m pip install --no-deps -r "$W/lock_x86.txt" || { echo "LOCK_FAIL"; exit 1; }
echo "=== $(date '+%F %T') editable installs"
python -m pip install --no-deps -e "$W/lerobot" \
    -e "$W/IsaacLab_RS/source/isaaclab" -e "$W/IsaacLab_RS/source/isaaclab_assets" \
    -e "$W/IsaacLab_RS/source/isaaclab_mimic" -e "$W/IsaacLab_RS/source/isaaclab_rl" \
    -e "$W/IsaacLab_RS/source/isaaclab_tasks" || echo "EDITABLE_FAIL"
python - <<'PY'
import importlib.metadata as m
for p in ["torch", "torchvision", "numpy", "isaacsim", "lerobot", "transformers", "av", "torchcodec"]:
    try: print(f"{p:14s} {m.version(p)}")
    except Exception: print(f"{p:14s} MISSING")
import torch; print("cuda", torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; print("import SmolVLAPolicy ok")
PY
python -m pip freeze > "$W/pip_freeze_tp-arena.txt"
echo "SETUP_DONE $(date '+%F %T')"
