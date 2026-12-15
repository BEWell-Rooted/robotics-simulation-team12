#!/usr/bin/env bash
# dell05 에서 (이름 task) 목록을 GPU 4장 × SLOTS 개로 나눠 공식 평가를 차례로 돌린다. 서버의 tmux 안에서 실행.
#   SLOTS=1 OUT_SUFFIX=_b bash ~/tp_smolvla/tools/dell05_queue.sh "W_graspweight3_100k:T10" "P_foresight01_100k:T10" ...
# 각 작업은 dell05_eval.sh (tmux tp_<이름>_<task>). 이미 결과 폴더가 있으면 그 작업은 건너뛴다.
set -uo pipefail
SLOTS="${SLOTS:-1}"; NG=4
running_on() {  # running_on <gpu> : 그 GPU 에 도는 평가 세션 수
    local n=0 s
    for s in $(tmux ls -F '#S' 2>/dev/null | grep '^tp_' | grep -v '_test$' | grep -v '^tp_queue'); do
        [ "$(cat "$HOME/tp_smolvla/run_logs/$s.gpu" 2>/dev/null)" = "$1" ] && n=$((n + 1))
    done
    echo $n
}
for job in "$@"; do
    NAME="${job%%:*}"; T="${job#*:}"
    while :; do
        best=-1; bestn=99
        for g in $(seq 0 $((NG - 1))); do n=$(running_on $g); [ $n -lt $SLOTS ] && [ $n -lt $bestn ] && { best=$g; bestn=$n; }; done
        [ $best -ge 0 ] && break
        sleep 30
    done
    echo "$best" > "$HOME/tp_smolvla/run_logs/tp_${NAME}${OUT_SUFFIX:-}_${T}.gpu"
    echo "[queue $(date '+%F %T')] $NAME $T -> gpu $best"
    bash "$HOME/tp_smolvla/tools/dell05_eval.sh" "$NAME" "$T" "$best" || echo "[queue] start failed $NAME $T"
    sleep 20   # Isaac Sim 시작이 겹치지 않게
done
echo "[queue $(date '+%F %T')] all started"
while tmux ls -F '#S' 2>/dev/null | grep '^tp_' | grep -v '_test$' | grep -qv '^tp_queue'; do sleep 60; done
echo "QUEUE_DONE $(date '+%F %T')"
