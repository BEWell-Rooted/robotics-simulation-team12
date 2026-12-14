#!/usr/bin/env bash
# 체크포인트 하나를 공식 평가(eval_smolvla.sh --tasks) 로 Spark 3대에 task 를 나눠 1회 잰다 (이 PC 의 tmux 에서 돈다).
#   bash eval_split.sh <이름> <이 PC 의 pretrained_model 폴더> [회차 접미사 _r2 ...]
# 나눔 (eval_horizons 합이 비슷하게): spark1 T10 T3 T4 · spark2 T7 T5 T1 · spark3 T9 T8 T2 T6
# 끝나면 세 대의 결과를 $STORE/vla_lab_runs/eval_<이름><접미사>/ 한 폴더로 모으고 eval_summary.py 로 합계를 낸다.
# 지우지 않는다. 이미 있는 폴더·세션이면 멈춘다.
set -uo pipefail
TP="${TP:-$HOME/robotics-simulation-team12/team_project_smolvla}"
STORE="${STORE:-/data1/team12_smolvla}"
FLEET="bash $TP/tools/spark/fleet.sh"
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
NAME="$1"; CK="$2"; SFX="${3:-}"
declare -A SPLIT=( [spark1]="T10 T3 T4" [spark2]="T7 T5 T1" [spark3]="T9 T8 T2 T6" )
EV="eval_${NAME}${SFX}"
log() { echo "[split $(date '+%F %T')] $*"; }
stop() { log "SPLIT_STOP: $*"; exit 1; }
[ -f "$CK/model.safetensors" ] || stop "체크포인트 없음: $CK"
[ -e "$STORE/vla_lab_runs/$EV" ] && stop "이미 있음: $STORE/vla_lab_runs/$EV"
md5=$(md5sum "$CK/model.safetensors" | cut -d' ' -f1); log "ckpt $CK md5 $md5"
for h in spark1 spark2 spark3; do
    $S "$h" "test -e ~/vla_lab_runs/$EV" && stop "$h 에 이미 있음: ~/vla_lab_runs/$EV"
    $S "$h" "mkdir -p ~/vla_lab_runs/ckpt_${NAME}"
    rsync -a "$CK" "$h:vla_lab_runs/ckpt_${NAME}/" || stop "push ckpt $h"
    r=$($S "$h" "md5sum ~/vla_lab_runs/ckpt_${NAME}/pretrained_model/model.safetensors | cut -d' ' -f1")
    [ "$r" = "$md5" ] || stop "md5 다름 $h"
done
for h in spark1 spark2 spark3; do
    $FLEET start "$h" "${NAME}${SFX}_ev" "COND=${NAME}${SFX} EVAL_DIR=\$HOME/vla_lab_runs/$EV CKPT=\$HOME/vla_lab_runs/ckpt_${NAME}/pretrained_model EVAL_TASKS=\"${SPLIT[$h]}\" TASKS=\"${SPLIT[$h]}\" LOG_DIR=\$HOME/tp_smolvla/run_logs" eval failure || stop "start $h"
    sleep 60
done
for h in spark1 spark2 spark3; do
    while $S "$h" "tmux has-session -t tp_${NAME}${SFX}_ev 2>/dev/null"; do sleep 120; done
    log "$h 끝"
done
mkdir -p "$STORE/vla_lab_runs/$EV"
for h in spark1 spark2 spark3; do
    for T in ${SPLIT[$h]}; do
        rsync -a "$h:vla_lab_runs/$EV/$T" "$STORE/vla_lab_runs/$EV/" || log "pull $h $T 실패"
        [ -f "$STORE/vla_lab_runs/$EV/$T/summary.json" ] || log "summary 없음: $T ($h)"
    done
done
cd "$HOME/lightwheel_rby1_transfer" && source "$TP/tools/env.sh" && ./run_python.sh vla_lab/scripts/eval_summary.py --output "$STORE/vla_lab_runs/$EV" | tail -20
python3 - "$STORE/vla_lab_runs/$EV" <<'EOF'
import json, sys, os
d = sys.argv[1]; tot = 0; row = []
for i in range(1, 11):
    f = os.path.join(d, f"T{i}", "summary.json")
    s = json.load(open(f))["successes"] if os.path.exists(f) else None
    row.append(f"T{i}={s}"); tot += s or 0
print("SPLIT_RESULT", os.path.basename(d), "total", tot, " ".join(row))
EOF
log "SPLIT_DONE $EV"
