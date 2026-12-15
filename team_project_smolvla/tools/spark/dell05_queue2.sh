#!/usr/bin/env bash
# dell05 기기 차이 검증 대기열 (12/15 20:20 형근 지시): 경한 10만 step → W·P 남은 seed → W+P 를 모두 dell05 에서 잰다.
# 서버의 tmux 안에서 돈다:  bash ~/tp_smolvla/tools/dell05_queue2.sh ~/tp_smolvla/run_logs/queue2_jobs.txt
# 작업 파일 한 줄 = "이름 task [접미사] [seed 시작 seed 끝]"  (# 줄은 무시)
#   seed 범위가 있으면 원본 eval_smolvla.sh --tasks T --seeds-dir <그 seed 만 든 폴더> (세션 tp_t9fill_<이름>_<a>_<b>)
#   없으면 dell05_eval.sh (세션 tp_<이름><접미사>_<task>, 결과 runs/eval_<이름><접미사>/<task>)
# 동시 평가는 전체 TOTAL 개, GPU 당 PER_GPU 개까지. 체크포인트가 아직 없으면 생길 때까지 기다린다(W+P).
# 이미 결과 폴더가 있으면 건너뛴다(덮어쓰지 않음).
set -uo pipefail
TOTAL="${TOTAL:-9}"; PER_GPU="${PER_GPU:-3}"; NG=4
W="$HOME/tp_smolvla"; JOBS="$1"
sessions() { tmux ls -F '#S' 2>/dev/null | grep '^tp_' | grep -v '_test$' | grep -v '^tp_queue'; }
running_on() { local n=0 s; for s in $(sessions); do [ "$(cat "$W/run_logs/$s.gpu" 2>/dev/null)" = "$1" ] && n=$((n + 1)); done; echo $n; }
# W·P 순차 T9 는 seed 100025 까지만 필요하다 (100026~ 는 seed 나눠 돈다). 넘으면 그 세션만 멈춘다.
trim_seq_t9() {
    local n s
    for n in W_graspweight3_100k P_foresight01_100k; do
        s="tp_${n}_b_T9"
        tmux has-session -t "$s" 2>/dev/null || continue
        if grep -qE "^\[T9\] episode [0-9]+/50 seed 100025:" "$W/run_logs/$s.log"; then
            tmux kill-session -t "$s" && echo "[queue2 $(date '+%F %T')] stopped $s after seed 100025 (seeds 100026~ run split)"
        fi
    done
}
pick_gpu() {  # 전체·GPU 상한 안에서 가장 한가한 GPU, 없으면 -1
    [ "$(sessions | wc -l)" -ge "$TOTAL" ] && { echo -1; return; }
    local best=-1 bestn=99 g n
    for g in $(seq 0 $((NG - 1))); do n=$(running_on $g); [ $n -lt $PER_GPU ] && [ $n -lt $bestn ] && { best=$g; bestn=$n; }; done
    echo $best
}
grep -vE '^\s*(#|$)' "$JOBS" | while read -r NAME T SUF A B; do
    [ "$SUF" = "-" ] && SUF=""
    CK="$W/ckpt_${NAME}/pretrained_model"
    until [ -f "$CK/model.safetensors" ] && [ -f "$W/ckpt_${NAME}/MD5_OK" ]; do trim_seq_t9; sleep 60; done
    while :; do trim_seq_t9; g=$(pick_gpu); [ "$g" -ge 0 ] && break; sleep 30; done
    if [ -n "${A:-}" ]; then
        S="tp_t9fill_${NAME}_${A}_${B}"; OUT="$W/runs/t9fill_${NAME}_${A}_${B}"; SD="$W/seeds_${T}_${A}_${B}"
        [ -e "$OUT" ] && { echo "[queue2] skip (exists) $OUT"; continue; }
        mkdir -p "$SD"; [ -f "$SD/$T.json" ] || python3 < /dev/null -c "import json;json.dump({'task':'$T','seeds':list(range($A,$B+1))},open('$SD/$T.json','w'))"
        echo "$g" > "$W/run_logs/$S.gpu"
        tmux new -d -s "$S" "source $W/tools/env_x86.sh; cd \$LW; CUDA_VISIBLE_DEVICES=$g ./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks $T --seeds-dir $SD 2>&1 | tee -a $W/run_logs/$S.log; echo EXIT \$? >> $W/run_logs/$S.log"
        echo "[queue2 $(date '+%F %T')] $S -> gpu $g"
    else
        [ -e "$W/runs/eval_${NAME}${SUF}/$T" ] && { echo "[queue2] skip (exists) eval_${NAME}${SUF}/$T"; continue; }
        echo "$g" > "$W/run_logs/tp_${NAME}${SUF}_${T}.gpu"
        OUT_SUFFIX="$SUF" bash "$W/tools/dell05_eval.sh" "$NAME" "$T" "$g" < /dev/null && echo "[queue2 $(date '+%F %T')] ${NAME}${SUF} $T -> gpu $g"
    fi
    sleep 25   # Isaac Sim 시작이 겹치지 않게
done
echo "[queue2 $(date '+%F %T')] all started"
while sessions | grep -q .; do trim_seq_t9; sleep 60; done
echo "QUEUE2_DONE $(date '+%F %T')"
