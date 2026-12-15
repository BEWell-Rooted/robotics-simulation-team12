#!/usr/bin/env bash
# dell05(hg-robotlab) 에서 공식 평가 스크립트로 task 하나를 GPU 하나에 돌린다 (tmux tp_<이름>_<task>). 서버에서 실행.
#   bash ~/tp_smolvla/tools/dell05_eval.sh <이름> <task> <gpu> [에피소드 수: 기본 50 = 공식]
# 체크포인트: ~/tp_smolvla/ckpt_<이름>/pretrained_model,  결과: ~/tp_smolvla/runs/eval_<이름>/<task>/
# OUT_SUFFIX=_b 이면 결과 폴더·세션 이름 뒤에 붙인다 (이전 폴더를 덮지 않음).
# GPU 는 CUDA_VISIBLE_DEVICES 로만 고른다 (평가 인자 --device 는 쓰지 않는다).
set -euo pipefail
NAME="$1"; T="$2"; G="$3"; EP="${4:-50}"
W="$HOME/tp_smolvla"; OUT="$W/runs/eval_${NAME}${OUT_SUFFIX:-}"; [ "$EP" = 50 ] || OUT="$W/runs/test_${NAME}_ep${EP}"
CK="$W/ckpt_${NAME}/pretrained_model"
[ -f "$CK/model.safetensors" ] || { echo "no ckpt $CK"; exit 1; }
[ -e "$OUT/$T" ] && { echo "already exists: $OUT/$T"; exit 1; }
mkdir -p "$OUT" "$W/run_logs"
S="tp_${NAME}${OUT_SUFFIX:-}_${T}"; [ "$EP" = 50 ] || S="${S}_test"
EXTRA=""; [ "$EP" = 50 ] || EXTRA="--episodes $EP"
tmux new -d -s "$S" "source $W/tools/env_x86.sh; cd \$LW; CUDA_VISIBLE_DEVICES=$G ./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks $T $EXTRA 2>&1 | tee -a $W/run_logs/${S}.log; echo EXIT \$? >> $W/run_logs/${S}.log"
echo "started $S gpu=$G -> $OUT/$T"
