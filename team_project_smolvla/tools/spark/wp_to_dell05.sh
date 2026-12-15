#!/usr/bin/env bash
# W+P(exp_WP_gw3_fs01_100k) 학습이 10만 step 까지 끝나면 마지막 체크포인트를 dell05 로 보내고
# 공식 평가 대기열을 T9(가장 긴 task)부터 건다. 이 PC 의 tmux 에서 돈다.
#   bash tools/spark/wp_to_dell05.sh 2>&1 | tee docs/run_logs/wp_to_dell05.log
# dell05 동시 평가는 GPU 당 2개(전체 8개)를 넘기지 않는다 (12/15 오후 12개 동시 → 멈춤).
set -uo pipefail
NAME=WP_gw3_fs01_100k
RUN=/data1/team12_smolvla/vla_lab_runs/exp_${NAME}
CK=$RUN/checkpoints/100000/pretrained_model
D=hg@192.168.20.30
log() { echo "[wp $(date '+%F %T')] $*"; }
log "waiting for $CK"
while [ ! -f "$CK/model.safetensors" ] || tmux has-session -t tp_WP100k 2>/dev/null; do sleep 120; done
sleep 60
md5=$(md5sum "$CK/model.safetensors" | cut -d' ' -f1); log "ckpt md5 $md5"
ssh $D "test -e ~/tp_smolvla/ckpt_${NAME}" && { log "STOP: dell05 에 이미 있음 ckpt_${NAME}"; exit 1; }
ssh $D "mkdir -p ~/tp_smolvla/ckpt_${NAME}"
rsync -a "$CK" "$D:tp_smolvla/ckpt_${NAME}/" || { log "STOP: rsync 실패"; exit 1; }
r=$(ssh $D "md5sum ~/tp_smolvla/ckpt_${NAME}/pretrained_model/model.safetensors | cut -d' ' -f1")
[ "$r" = "$md5" ] || { log "STOP: md5 다름 $r"; exit 1; }
JOBS=""; for T in T9 T10 T7 T3 T5 T2 T8 T4 T1 T6; do JOBS="$JOBS ${NAME}:$T"; done
ssh $D "tmux has-session -t tp_queue_wp 2>/dev/null" && { log "STOP: tp_queue_wp 이미 있음"; exit 1; }
ssh $D "tmux new -d -s tp_queue_wp 'SLOTS=2 bash ~/tp_smolvla/tools/dell05_queue.sh $JOBS 2>&1 | tee -a ~/tp_smolvla/run_logs/queue_wp.log'"
log "WP_QUEUE_STARTED (T9 first, SLOTS=2)"
