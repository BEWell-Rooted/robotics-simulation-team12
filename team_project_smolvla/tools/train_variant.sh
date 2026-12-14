#!/usr/bin/env bash
# 변형 학습 (tools/train_variants.py) 을 train_smolvla.sh 와 같은 lerobot-train 인자로 돌린다. STEPS 기본 100000 (감소 구간도 같게).
#   OUT=/data1/.../exp_X STEPS=100000 tools/train_variant.sh --grasp-weight 3
#   OUT=... tools/train_variant.sh --foresight-coef 0.1
# 마지막 "--" 뒤 인자는 lerobot-train 에 더해진다 (예: -- --steps=30).
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${OUT:?OUT 이 필요하다}"
: "${STEPS:=100000}"
: "${DATASET_ROOT:=/data1/team12_smolvla/datasets/vla_lab/merged/RBY1-T1-T10-Oracle}"
: "${SAVE_FREQ:=10000}"
VARGS=(); LARGS=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--" ]]; then shift; LARGS=("$@"); break; fi
    VARGS+=("$1"); shift
done
export HF_HUB_OFFLINE=1
export VARIANT_META="${VARIANT_META:-${OUT}_variant.json}"
cd "$LW"
exec ./run_python.sh "$TP/tools/train_variants.py" --dataset-root "$DATASET_ROOT" --max-vram-gb 7.5 "${VARGS[@]}" -- \
    --policy.path=lerobot/smolvla_base \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.scheduler_decay_steps="$STEPS" \
    --dataset.repo_id=local/RBY1-T1-T10-Oracle \
    --dataset.root="$DATASET_ROOT" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
    --batch_size=16 \
    --steps="$STEPS" \
    --save_freq="$SAVE_FREQ" \
    --log_freq=100 \
    --num_workers=4 \
    --seed=1000 \
    --wandb.enable=false \
    --output_dir="$OUT" \
    "${LARGS[@]}"
