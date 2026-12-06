#!/usr/bin/env bash
# Spark(GB10, aarch64)에 수집·학습·평가용 환경 tp-arena 를 만든다. 매뉴얼 "3. 환경 만들기"와 같은 순서.
# sudo 없음, ~/.bashrc 수정 없음, 기존 conda 환경·홈의 다른 폴더(~/IsaacLab_RS, ~/isaacsim 등)는 건드리지 않는다.
# 레포 네 개는 ~/tp_smolvla/ 아래에 둔다 (스크립트가 lightwheel_rby1_transfer 의 상위 폴더에서 나머지를 찾는다).
#   bash setup_sim_env.sh
# x86 lock 과 다르게 하는 것 (NVIDIA 공식 안내: aarch64 는 torch 2.9.0 + cu130):
#   torch 2.7.0+cu128 → 2.9.0 (cu130), torchvision 0.22.0+cu128 → 0.24.0, nvidia-* 와 triton 줄은 건너뜀(torch 가 고른 것 유지).
#   그 밖에 aarch64 휠이 없어 실패한 줄은 lock_failed.txt 에 남긴다.
set -uo pipefail
W="$HOME/tp_smolvla"
ENV=tp-arena
LOCK="$W/lightwheel_rby1_transfer/vla_lab/requirements-lock.txt"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
for d in lightwheel_rby1_transfer rby1-sim-isaac IsaacLab_RS lerobot; do [ -d "$W/$d" ] || { echo "MISSING $W/$d"; exit 1; }; done

echo "=== $(date '+%F %T') create env $ENV"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.11.16 || exit 1
conda activate "$ENV" || exit 1
python --version
conda install -y -c conda-forge ffmpeg=7.1.1 pinocchio=4.1.0 || exit 1

echo "=== $(date '+%F %T') torch 2.9.0 (cu130)"
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130 || exit 1

echo "=== $(date '+%F %T') lock (한 줄씩, --no-deps)"
python -m pip install "setuptools==81.0.0" || exit 1
python -m pip install --no-build-isolation --no-deps flatdict==4.0.1 || exit 1
: > "$W/lock_failed.txt"; : > "$W/lock_skipped.txt"
n=0
while IFS= read -r line; do
    line="${line%%#*}"; line="$(echo "$line" | xargs)"
    [ -z "$line" ] && continue
    case "$line" in --*) continue ;; esac
    name="${line%%==*}"
    case "$name" in
        torch|torchvision|triton|nvidia-*) echo "$line" >> "$W/lock_skipped.txt"; continue ;;
        flatdict|setuptools) continue ;;
    esac
    n=$((n + 1))
    if ! python -m pip install -q --no-deps --extra-index-url https://pypi.nvidia.com "$line" >"$W/.pip_last.log" 2>&1; then
        echo "FAIL $line :: $(grep -m1 -E 'ERROR' "$W/.pip_last.log")"
        echo "$line" >> "$W/lock_failed.txt"
    fi
    [ $((n % 25)) -eq 0 ] && echo "  $(date '+%T') $n lines done"
done < "$LOCK"
echo "lock lines tried: $n  failed: $(wc -l < "$W/lock_failed.txt")  skipped: $(wc -l < "$W/lock_skipped.txt")"

echo "=== $(date '+%F %T') editable installs"
python -m pip install --no-deps -e "$W/lerobot" \
    -e "$W/IsaacLab_RS/source/isaaclab" -e "$W/IsaacLab_RS/source/isaaclab_assets" \
    -e "$W/IsaacLab_RS/source/isaaclab_mimic" -e "$W/IsaacLab_RS/source/isaaclab_rl" \
    -e "$W/IsaacLab_RS/source/isaaclab_tasks" || echo "EDITABLE_FAIL"

echo "=== $(date '+%F %T') check"
python - <<'PY'
import importlib.metadata as m
for p in ["torch", "torchvision", "numpy", "scipy", "isaacsim", "lerobot", "lightwheel_sdk", "transformers", "warp-lang", "av", "torchcodec", "num2words", "pin"]:
    try: print(f"{p:16s} {m.version(p)}")
    except Exception: print(f"{p:16s} MISSING")
import numpy, scipy, torch
print("numpy", numpy.__version__, numpy.__file__)
print("scipy", scipy.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())
try:
    import pinocchio; print("pinocchio", pinocchio.__version__)
except Exception as e: print("pinocchio IMPORT FAIL", e)
try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; print("import SmolVLAPolicy ok")
except Exception as e: print("SmolVLAPolicy IMPORT FAIL", repr(e))
PY
python -m pip freeze > "$W/pip_freeze_tp-arena.txt"
conda list > "$W/conda_list_tp-arena.txt"
echo "--- failed lines"; cat "$W/lock_failed.txt"
echo "SETUP_DONE $(date '+%F %T')"
