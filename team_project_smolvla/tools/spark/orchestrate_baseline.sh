#!/usr/bin/env bash
# 베이스라인을 Spark 3대에서 끝까지 잇는다 (이 PC 의 tmux tp_orch 에서 돈다).
#   수집·변환(세 대, 이미 시작됨) → 데이터셋을 이 PC 로 모음 → 학습 Spark 로 보냄 → 병합·요약·재생·학습
#   → 체크포인트를 세 대에 배포 → task 를 나눠 평가 → 결과를 모아 요약·실패 분석
# 각 단계는 Spark 쪽 chain.sh 의 산출물 판정(stage_status)이 done 일 때만 다음으로 넘어간다. 아니면 멈추고 ORCH_STOP 을 남긴다.
# 지우지 않는다. 이미 끝난 단계는 건너뛰므로 다시 실행해도 된다.
#   bash orchestrate_baseline.sh [시작 단계: data|gather|train|ckpt|eval|collect_eval]   (기본 data)
set -uo pipefail
TP="${TP:-$HOME/robotics-simulation-team12/team_project_smolvla}"
STORE="${STORE:-/data1/team12_smolvla}"
FLEET="bash $TP/tools/spark/fleet.sh"
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
HOSTS="spark1 spark2 spark3"
declare -A GROUP=( [spark1]="T10 T5 T6" [spark2]="T7 T3 T8" [spark3]="T9 T1 T2 T4" )
TRAIN_HOST=spark3
ALL="T1 T2 T3 T4 T5 T6 T7 T8 T9 T10"
RUN=vla_lab_runs/smolvla_t1_t10
EVAL=vla_lab_runs/eval_smolvla_t1_t10
PAR_EVAL="${PAR_EVAL:-3}"
START="${1:-data}"

log() { echo "[orch $(date '+%F %T')] $*"; }
stop() { log "ORCH_STOP: $*"; exit 1; }
session_state() {  # RUN / END / 빈 줄(연결 실패)
    $S "$1" "tmux has-session -t tp_$2 2>/dev/null && echo RUN || echo END" 2>/dev/null || true
}
wait_session() {  # wait_session <host> <name>
    local st
    while :; do
        st=$(session_state "$1" "$2")
        [ "$st" = END ] && return 0
        sleep 120
    done
}
remote_status() {  # remote_status <host> <job name> -> chain.sh status 표
    $S "$1" "cd ~/tp_smolvla && source tools/env.sh >/dev/null 2>&1 && source run_logs/job_$2.env && bash tools/chain.sh status" 2>/dev/null
}
require_done() {  # require_done <host> <job> <awk 조건(행 선택)> <설명>
    local out bad
    out=$(remote_status "$1" "$2") || stop "$1 status 실패"
    bad=$(echo "$out" | awk "$3" | awk '$3 != "done"')
    if [ -n "$bad" ]; then echo "$bad"; stop "$1 $4 가 done 이 아님"; fi
    log "$1 $4: 모두 done"
}
reached() {  # 시작 단계 이후인가
    local order="data gather train ckpt eval collect_eval" seen=0 s
    for s in $order; do [ "$s" = "$START" ] && seen=1; [ "$s" = "$1" ] && { [ "$seen" = 1 ]; return; }; done
    return 1
}

mkdir -p "$STORE"
log "start=$START store=$STORE train_host=$TRAIN_HOST par_eval=$PAR_EVAL"

# ---------- 1. 수집·변환이 끝나기를 기다림 ----------
if reached data; then
    for h in $HOSTS; do log "$h tp_data 기다리는 중"; wait_session "$h" data; done
    for h in $HOSTS; do require_done "$h" data '$1 == "collect" || $1 == "export"' "수집·변환(${GROUP[$h]})"; done
fi

# ---------- 2. 데이터셋을 이 PC 로 모으고 학습 Spark 로 보냄 ----------
if reached gather; then
    for h in $HOSTS; do
        for T in ${GROUP[$h]}; do
            mkdir -p "$STORE/datasets/vla_lab/$T/oracle_raw"
            rsync -a "$h:datasets/vla_lab/$T/oracle" "$h:datasets/vla_lab/$T/validation.json" "$STORE/datasets/vla_lab/$T/" || stop "pull $h $T"
            rsync -a "$h:datasets/vla_lab/$T/oracle_raw/oracle_summary.json" "$h:datasets/vla_lab/$T/oracle_raw/oracle_attempts.jsonl" "$STORE/datasets/vla_lab/$T/oracle_raw/" || stop "pull raw summary $h $T"
        done
        log "pulled ${GROUP[$h]} from $h"
    done
    for h in $HOSTS; do
        [ "$h" = "$TRAIN_HOST" ] && continue
        for T in ${GROUP[$h]}; do
            $S "$TRAIN_HOST" "mkdir -p ~/datasets/vla_lab/$T/oracle_raw"
            rsync -a "$STORE/datasets/vla_lab/$T/oracle" "$STORE/datasets/vla_lab/$T/validation.json" "$TRAIN_HOST:datasets/vla_lab/$T/" || stop "push $T"
            rsync -a "$STORE/datasets/vla_lab/$T/oracle_raw/" "$TRAIN_HOST:datasets/vla_lab/$T/oracle_raw/" || stop "push raw summary $T"
        done
    done
    log "pushed all datasets to $TRAIN_HOST: $(du -sh "$STORE/datasets/vla_lab" | cut -f1) in store"
fi

# ---------- 3. 병합·요약·재생·학습 ----------
if reached train; then
    if [ "$(session_state "$TRAIN_HOST" train)" != RUN ]; then
        $FLEET start "$TRAIN_HOST" train 'COND=baseline' merge summarize replay train || stop "train 시작 실패"
    fi
    wait_session "$TRAIN_HOST" train
    require_done "$TRAIN_HOST" train '$1 == "merge" || $1 == "summarize" || $1 == "replay" || $1 == "train"' "병합·요약·재생·학습"
fi

# ---------- 4. 체크포인트 배포 ----------
if reached ckpt; then
    mkdir -p "$STORE/$RUN/checkpoints/last"
    rsync -aL "$TRAIN_HOST:$RUN/checkpoints/last/pretrained_model" "$STORE/$RUN/checkpoints/last/" || stop "pull ckpt"
    for c in 010000 020000 025000; do
        mkdir -p "$STORE/$RUN/checkpoints/$c"
        rsync -a "$TRAIN_HOST:$RUN/checkpoints/$c/pretrained_model" "$STORE/$RUN/checkpoints/$c/" || log "ckpt $c pull 실패(탐침용, 계속)"
    done
    md5=$(md5sum "$STORE/$RUN/checkpoints/last/pretrained_model/model.safetensors" | cut -d' ' -f1)
    log "ckpt last md5=$md5"
    for h in $HOSTS; do
        [ "$h" = "$TRAIN_HOST" ] && continue
        $S "$h" "mkdir -p ~/$RUN/checkpoints/last"
        rsync -a "$STORE/$RUN/checkpoints/last/pretrained_model" "$h:$RUN/checkpoints/last/" || stop "push ckpt $h"
        r=$($S "$h" "md5sum ~/$RUN/checkpoints/last/pretrained_model/model.safetensors | cut -d' ' -f1")
        [ "$r" = "$md5" ] || stop "$h ckpt md5 불일치 ($r)"
    done
    log "ckpt 배포 완료 (세 대 md5 동일)"
fi

# ---------- 5. 평가 (세 대에 task 를 나눔) ----------
if reached eval; then
    for h in $HOSTS; do
        if [ "$(session_state "$h" eval)" != RUN ]; then
            $FLEET start "$h" eval "EVAL_TASKS=\"${GROUP[$h]}\" PAR_EVAL=$PAR_EVAL" eval || stop "$h eval 시작 실패"
        fi
    done
    for h in $HOSTS; do wait_session "$h" eval; done
    for h in $HOSTS; do require_done "$h" eval '$1 == "eval"' "평가(${GROUP[$h]})"; done
fi

# ---------- 6. 평가 결과를 모아 요약·실패 분석 ----------
if reached collect_eval; then
    mkdir -p "$STORE/$EVAL" "$STORE/vla_lab_runs/vram"
    for h in $HOSTS; do
        for T in ${GROUP[$h]}; do rsync -a "$h:$EVAL/$T" "$STORE/$EVAL/" || stop "pull eval $h $T"; done
        mkdir -p "$STORE/vla_lab_runs/vram/$h"
        rsync -a --include 'vram_*.csv' --exclude '*' "$h:vla_lab_runs/" "$STORE/vla_lab_runs/vram/$h/" || true
    done
    for h in $HOSTS; do
        [ "$h" = "$TRAIN_HOST" ] && continue
        for T in ${GROUP[$h]}; do rsync -a "$STORE/$EVAL/$T" "$TRAIN_HOST:$EVAL/" || stop "push eval $T"; done
    done
    $S "$TRAIN_HOST" "cd ~/tp_smolvla && source tools/env.sh >/dev/null 2>&1 && cd \$LW && ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/$EVAL 2>&1 | grep -v Warning | tee ~/tp_smolvla/run_logs/baseline_eval_summary_all.log | tail -n 14 && COND=baseline bash ~/tp_smolvla/tools/chain.sh failure" || stop "요약·실패 분석 실패"
    rsync -a "$TRAIN_HOST:$EVAL/" "$STORE/$EVAL/" || stop "pull eval summary"
    for h in $HOSTS; do mkdir -p "$TP/docs/run_logs/$h"; rsync -a --exclude '*.mp4' "$h:tp_smolvla/run_logs/" "$TP/docs/run_logs/$h/" || true; done
    log "평가 결과: $STORE/$EVAL"
fi
log "ORCH_DONE"
