#!/usr/bin/env bash
# 조건 G·N (prereg "G·N 추가 등록") 을 Spark 3대에서 끝까지 잇는다 (이 PC 의 tmux tp_orch_GN 에서 돈다).
#   G·N 수집(이미 시작됨) → 데이터셋을 이 PC 로 모아 spark3 로 보냄 → spark3 에서 G 학습, 이어서 N 학습
#   → 체크포인트 배포 → 평가 6회: G r1 spark1 · r2 spark2 · r3 spark3(N 학습 뒤), N r1·r2·r3 은 같은 머신의 G 평가가 끝난 뒤
# 각 단계는 Spark 쪽 chain.sh 의 산출물 판정이 done 일 때만 넘어간다. 아니면 멈추고 ORCH_STOP 을 남긴다.
# 지우지 않는다. 이미 끝난 단계·이미 도는 세션은 건너뛰므로 다시 실행해도 된다.
#   bash orchestrate_GN.sh
set -uo pipefail
TP="${TP:-$HOME/robotics-simulation-team12/team_project_smolvla}"
STORE="${STORE:-/data1/team12_smolvla}"
FLEET="bash $TP/tools/spark/fleet.sh"
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
TRAIN_HOST=spark3
LOGV='LOG_DIR=$HOME/tp_smolvla/run_logs'

# 조건별: 폴더 이름, 수집 job (host:job:tasks)
declare -A NAME=( [G]=G_regrasp_check [N]=N_check )
declare -A DATA_JOBS=(
  [G]="spark1:G_data_1:T10,T1 spark2:G_data_2:T7,T3,T8 spark3:G_data_3:T2 spark3:G_data_T9:T9"
  [N]="spark1:N_data_1:T10,T1 spark2:N_data_2:T7,T8 spark3:N_data_3:T9,T3,T2" )

log() { echo "[orch $(date '+%F %T')] $*"; }
stop() { log "ORCH_STOP: $*"; exit 1; }
session_state() { $S "$1" "tmux has-session -t tp_$2 2>/dev/null && echo RUN || echo END" 2>/dev/null || true; }
wait_session() { while [ "$(session_state "$1" "$2")" != END ]; do sleep 120; done; }
remote_status() { $S "$1" "cd ~/tp_smolvla && source tools/env.sh >/dev/null 2>&1 && source run_logs/job_$2.env && bash tools/chain.sh status" 2>/dev/null; }
require_done() {  # require_done <host> <job> <awk 행 선택> <설명>
    local out bad
    out=$(remote_status "$1" "$2") || stop "$1 $2 status 실패"
    [ -n "$(echo "$out" | awk "$3")" ] || stop "$1 $2 $4: 해당 단계 행이 없음"
    bad=$(echo "$out" | awk "$3" | awk '$3 != "done"')
    if [ -n "$bad" ]; then echo "$bad"; stop "$1 $2 $4 가 done 이 아님"; fi
    log "$1 $2 $4: 모두 done"
}
start_job() {  # start_job <host> <job> <vars> <phases...> : 이미 있으면 건너뜀
    local h="$1" j="$2" v="$3"; shift 3
    if [ "$(session_state "$h" "$j")" = RUN ]; then log "$h tp_$j 이미 도는 중"; return 0; fi
    $FLEET start "$h" "$j" "$v" "$@" || stop "$h $j 시작 실패"
}
run_vars() {  # run_vars <C> : 학습·평가 공통 변수
    local n=${NAME[$1]}
    echo "COND=$n DATA_ROOT=\$HOME/datasets/vla_lab_exp/$n MERGED=\$HOME/datasets/vla_lab_exp/$n/merged/RBY1-T1-T10-Oracle RUN_DIR=\$HOME/vla_lab_runs/exp_$n $LOGV"
}

gather() {  # gather <C> : 수집 끝 확인 → 이 PC 로 모음 → spark3 로 보냄 → T4·T5·T6 은 기준 시범 링크
    local C="$1" n=${NAME[$1]} it h j ts T
    for it in ${DATA_JOBS[$C]}; do IFS=: read -r h j ts <<<"$it"; log "$C: $h tp_$j 기다리는 중"; wait_session "$h" "$j"; done
    for it in ${DATA_JOBS[$C]}; do IFS=: read -r h j ts <<<"$it"; require_done "$h" "$j" '$1 == "collect" || $1 == "export"' "수집·변환"; done
    for it in ${DATA_JOBS[$C]}; do
        IFS=: read -r h j ts <<<"$it"
        for T in ${ts//,/ }; do
            local rel="datasets/vla_lab_exp/$n/$T"
            mkdir -p "$STORE/$rel/oracle_raw"
            rsync -a "$h:$rel/oracle" "$h:$rel/validation.json" "$STORE/$rel/" || stop "pull $h $T"
            rsync -a "$h:$rel/oracle_raw/oracle_summary.json" "$h:$rel/oracle_raw/oracle_attempts.jsonl" "$h:$rel/oracle_raw/variant.json" \
                "$h:$rel/oracle_raw/grasp_variant.jsonl" "$STORE/$rel/oracle_raw/" || stop "pull raw $h $T"
            if [ "$h" != "$TRAIN_HOST" ]; then
                $S "$TRAIN_HOST" "mkdir -p ~/$rel/oracle_raw"
                rsync -a "$STORE/$rel/oracle" "$STORE/$rel/validation.json" "$TRAIN_HOST:$rel/" || stop "push $T"
                rsync -a "$STORE/$rel/oracle_raw/" "$TRAIN_HOST:$rel/oracle_raw/" || stop "push raw $T"
            fi
        done
    done
    $S "$TRAIN_HOST" "cd ~/datasets/vla_lab_exp/$n && for T in T4 T5 T6; do [ -e \$T ] || ln -s \$HOME/datasets/vla_lab/\$T \$T; done; ls -l" || stop "$C T4-6 링크"
    log "$C: 7개 task 시범을 $TRAIN_HOST 에 모음"
}
train() {  # train <C>
    local C="$1"
    start_job "$TRAIN_HOST" "${C}_train" "$(run_vars "$C") EVAL_DIR=\$HOME/vla_lab_runs/eval_exp_${NAME[$C]}" merge summarize train
    wait_session "$TRAIN_HOST" "${C}_train"
    require_done "$TRAIN_HOST" "${C}_train" '$1 == "merge" || $1 == "summarize" || $1 == "train"' "병합·요약·학습"
}
ckpt() {  # ckpt <C> <host...> : 이 PC 로 가져와 다른 머신에 배포 (md5 확인)
    local C="$1"; shift; local run="vla_lab_runs/exp_${NAME[$C]}" md5 r h
    mkdir -p "$STORE/$run/checkpoints/last"
    rsync -aL "$TRAIN_HOST:$run/checkpoints/last/pretrained_model" "$STORE/$run/checkpoints/last/" || stop "pull ckpt $C"
    md5=$(md5sum "$STORE/$run/checkpoints/last/pretrained_model/model.safetensors" | cut -d' ' -f1)
    log "$C ckpt md5=$md5"
    for h in "$@"; do
        $S "$h" "mkdir -p ~/$run/checkpoints/last"
        rsync -a "$STORE/$run/checkpoints/last/pretrained_model" "$h:$run/checkpoints/last/" || stop "push ckpt $C $h"
        r=$($S "$h" "md5sum ~/$run/checkpoints/last/pretrained_model/model.safetensors | cut -d' ' -f1")
        [ "$r" = "$md5" ] || stop "$h $C ckpt md5 불일치 ($r)"
    done
}
eval_start() {  # eval_start <C> <host> <회차 접미사: "" | _r2 | _r3>
    local C="$1" h="$2" sfx="$3" n=${NAME[$1]}
    start_job "$h" "${C}_eval${sfx:-_r1}" "COND=${n}${sfx} EVAL_DIR=\$HOME/vla_lab_runs/eval_exp_${n}${sfx} CKPT=\$HOME/vla_lab_runs/exp_${n}/checkpoints/last/pretrained_model $LOGV" eval failure
}
eval_wait() {  # eval_wait <C> <host> <sfx> → 끝나면 이 PC 로 가져옴
    local C="$1" h="$2" sfx="$3" n=${NAME[$1]}
    wait_session "$h" "${C}_eval${sfx:-_r1}"
    require_done "$h" "${C}_eval${sfx:-_r1}" '$1 == "eval" || $1 == "failure"' "평가"
    rsync -a "$h:vla_lab_runs/eval_exp_${n}${sfx}" "$STORE/vla_lab_runs/" || stop "pull eval $C$sfx"
    mkdir -p "$STORE/vla_lab_runs/vram/$h"; rsync -a --include 'vram_*.csv' --exclude '*' "$h:vla_lab_runs/" "$STORE/vla_lab_runs/vram/$h/" || true
    log "$C$sfx 평가 끝: $STORE/vla_lab_runs/eval_exp_${n}${sfx}"
}

log "start store=$STORE train_host=$TRAIN_HOST"
gather G
train G
ckpt G spark1 spark2
eval_start G spark1 ""
eval_start G spark2 _r2
gather N
train N
ckpt N spark1 spark2
eval_start G spark3 _r3
eval_wait G spark1 "";   eval_start N spark1 ""
eval_wait G spark2 _r2;  eval_start N spark2 _r2
eval_wait G spark3 _r3;  eval_start N spark3 _r3
eval_wait N spark1 ""
eval_wait N spark2 _r2
eval_wait N spark3 _r3
for h in spark1 spark2 spark3; do mkdir -p "$TP/docs/run_logs/$h"; rsync -a --exclude '*.mp4' "$h:tp_smolvla/run_logs/" "$TP/docs/run_logs/$h/" || true; done
log "ORCH_DONE"
