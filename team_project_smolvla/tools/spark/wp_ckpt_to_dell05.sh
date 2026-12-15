#!/usr/bin/env bash
# W+P 학습이 10만 step 까지 끝나면 마지막 체크포인트를 dell05 로 보내고 md5 가 맞으면 MD5_OK 를 남긴다.
# 평가는 dell05_queue2.sh 가 MD5_OK 를 보고 시작한다 (wp_to_dell05.sh 의 대기열 시작 부분을 뺀 판).
#   bash tools/spark/wp_ckpt_to_dell05.sh 2>&1 | tee -a docs/run_logs/wp_to_dell05.log
set -uo pipefail
NAME=WP_gw3_fs01_100k
CK=/data1/team12_smolvla/vla_lab_runs/exp_${NAME}/checkpoints/100000/pretrained_model
D=hg@192.168.20.30
log() { echo "[wp2 $(date '+%F %T')] $*"; }
log "waiting for $CK"
while [ ! -f "$CK/model.safetensors" ] || tmux has-session -t tp_WP100k 2>/dev/null; do sleep 120; done
sleep 60
md5=$(md5sum "$CK/model.safetensors" | cut -d' ' -f1); log "ckpt md5 $md5"
ssh $D "test -e ~/tp_smolvla/ckpt_${NAME}" && { log "STOP: dell05 에 이미 있음 ckpt_${NAME}"; exit 1; }
ssh $D "mkdir -p ~/tp_smolvla/ckpt_${NAME}"
rsync -a "$CK" "$D:tp_smolvla/ckpt_${NAME}/" || { log "STOP: rsync 실패"; exit 1; }
r=$(ssh $D "md5sum ~/tp_smolvla/ckpt_${NAME}/pretrained_model/model.safetensors | cut -d' ' -f1")
[ "$r" = "$md5" ] || { log "STOP: md5 다름 $r"; exit 1; }
ssh $D "echo $md5 > ~/tp_smolvla/ckpt_${NAME}/MD5_OK"
log "WP_CKPT_READY md5 $md5 (dell05_queue2 가 평가 시작)"
