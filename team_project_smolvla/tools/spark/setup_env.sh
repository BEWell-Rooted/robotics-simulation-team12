#!/usr/bin/env bash
# Spark(GB10, aarch64)에 SmolVLA 학습용 conda 환경을 만든다. sudo 없음, 기존 환경은 건드리지 않는다.
#   bash setup_env.sh <requirements-lock.txt>
set -uo pipefail
LOCK="$1"
W="$HOME/tp_smolvla"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
echo "=== $(date) create env"
conda env list | grep -q '^lerobot-arena ' || conda create -y -n lerobot-arena python=3.11 || exit 1
conda activate lerobot-arena || exit 1
python --version
echo "=== $(date) torch (lock 과 같은 2.7.0+cu128)"
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
echo "=== $(date) lerobot v0.4.3"
[ -d "$W/lerobot/.git" ] || git clone --branch v0.4.3 --depth 1 https://github.com/huggingface/lerobot.git "$W/lerobot" || exit 1
git -C "$W/lerobot" describe --tags
# 1) 의존성을 pip 이 풀게 해서 빠짐없이 넣고  2) lock 에 있는 패키지는 lock 버전으로 맞춘다 (조교 방식: --no-deps)
python -m pip install -e "$W/lerobot[smolvla]" "torch==2.7.0" "torchvision==0.22.0" --extra-index-url https://download.pytorch.org/whl/cu128 || exit 1
echo "=== $(date) align to lock"
python - "$LOCK" > "$W/lock_subset.txt" <<'PY'
import re, sys, importlib.metadata as m
norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()
inst = {norm(d.metadata["Name"]): d.version for d in m.distributions() if d.metadata["Name"]}
skip = {"torch", "torchvision", "torchcodec", "lerobot", "setuptools", "pip"}
for l in open(sys.argv[1]):
    mm = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", l.strip())
    if not mm: continue
    n, v = norm(mm.group(1)), mm.group(2)
    if n in inst and n not in skip and inst[n] != v and "+" not in v:
        print(f"{mm.group(1)}=={v}")
PY
echo "lock 과 버전이 달라 맞출 패키지: $(wc -l < "$W/lock_subset.txt")"; cat "$W/lock_subset.txt"
[ -s "$W/lock_subset.txt" ] && { python -m pip install --no-deps -r "$W/lock_subset.txt" || echo "ALIGN_PARTIAL_FAIL"; }
echo "=== $(date) weights"
hf download lerobot/smolvla_base >/dev/null && hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct >/dev/null || echo "HF_DOWNLOAD_FAIL"
echo "=== $(date) check"
python - <<'PY'
import importlib.metadata as m, torch
for p in ["torch", "torchvision", "numpy", "lerobot", "transformers", "accelerate", "safetensors", "datasets", "av", "huggingface-hub", "num2words", "tokenizers", "pandas", "pyarrow"]:
    try: print(p, m.version(p))
    except Exception: print(p, "MISSING")
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
print("import SmolVLAPolicy ok")
PY
python -m pip freeze > "$W/pip_freeze_spark.txt"
echo "SETUP_DONE $(date)"
