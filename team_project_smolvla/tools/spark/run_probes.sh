#!/usr/bin/env bash
# Spark 에서 탐침 평가를 차례로 돌린다 (재학습 없음, 진단용 — 성공률 보고용이 아님).
#   bash run_probes.sh reeval ckpt010000
# 대상: 파지 실패가 주된 T3·T10, 관절 조작 미달이 주된 T4·T7, 각 task 의 앞 20 seed.
# 출력: ~/vla_lab_runs/probe_<이름>/ , 로그: ~/tp_smolvla/run_logs/probe_<이름>_*.log
set -uo pipefail
source "$HOME/tp_smolvla/tools/env.sh"
RUN="$HOME/vla_lab_runs/smolvla_t1_t10"
for name in "$@"; do
    ckpt="$RUN/checkpoints/last/pretrained_model"; extra=""
    case "$name" in
        reeval) ;;
        nas25) extra="--n-action-steps 25" ;;
        nas10) extra="--n-action-steps 10" ;;
        ckpt010000) ckpt="$RUN/checkpoints/010000/pretrained_model" ;;
        ckpt020000) ckpt="$RUN/checkpoints/020000/pretrained_model" ;;
        *) echo "unknown probe $name"; exit 2 ;;
    esac
    [ -f "$ckpt/model.safetensors" ] || { echo "PROBE_STOP $name: no checkpoint $ckpt"; exit 1; }
    echo "=== $(date '+%F %T') probe $name ckpt=$ckpt extra=[$extra]"
    COND="probe_$name" CKPT="$ckpt" EVAL_DIR="$HOME/vla_lab_runs/probe_$name" EVAL_TASKS="T3 T10 T4 T7" EPISODES=20 \
        EVAL_EXTRA="$extra" PAR_EVAL=4 bash "$HOME/tp_smolvla/tools/chain.sh" eval failure || { echo "PROBE_STOP $name"; exit 1; }
done
echo "PROBES_DONE $* $(date '+%F %T')"
