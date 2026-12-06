#!/usr/bin/env bash
# 수집 → 변환·검증 → 병합 → 요약 → 재생 확인 → 학습 → 평가 → 실패 분석을 순서대로 돌린다.
#
#   chain.sh run                      # 전 단계 (이미 끝난 단계는 건너뛴다)
#   chain.sh status                   # 단계별 done / fail / running 표
#   chain.sh data merge               # 일부 단계만 (data merge summarize replay train eval failure)
#   COND=probe_nas25 CKPT=... EVAL_DIR=... EVAL_TASKS="T3 T7" EPISODES=20 EVAL_EXTRA="--n-action-steps 25" chain.sh eval failure
#
# 완주는 rc 가 아니라 산출물로 판정한다 (stage_status). 실패한 단계는 1번만 다시 시도한다.
# 설정은 전부 환경변수로 받는다 (아래 기본값 = 매뉴얼의 베이스라인).
set -euo pipefail

: "${COND:=baseline}"
: "${LW:=$HOME/lightwheel_rby1_transfer}"
: "${TP:=$HOME/robotics-simulation-team12/team_project_smolvla}"
: "${TASKS:=T1 T2 T3 T4 T5 T6 T7 T8 T9 T10}"
: "${NUM_DEMOS:=50}"                       # task당 목표 시범 수
: "${SEED_START:=0}"
: "${DATA_ROOT:=$HOME/datasets/vla_lab}"   # <DATA_ROOT>/<task>/oracle, oracle_raw, validation.json
: "${MERGED:=$DATA_ROOT/merged/RBY1-T1-T10-Oracle}"
: "${RUN_DIR:=$HOME/vla_lab_runs/smolvla_t1_t10}"
: "${STEPS:=25000}"                        # 마지막 체크포인트 step (판정용. 학습 인자는 TRAIN_EXTRA 로)
: "${CKPT:=$RUN_DIR/checkpoints/last/pretrained_model}"
: "${EVAL_DIR:=$HOME/vla_lab_runs/eval_smolvla_t1_t10}"
: "${EVAL_TASKS:=$TASKS}"
: "${EPISODES:=50}"                        # task당 평가 에피소드 수
: "${EVAL_EXTRA:=}"                        # 예: "--n-action-steps 25"
: "${TRAIN_EXTRA:=}"                       # lerobot-train 추가 인자
: "${COLLECT_EXTRA:=}"
: "${COLLECT_SH:=./vla_lab/collect_oracle.sh}"
: "${TRAIN_SH:=./vla_lab/train_smolvla.sh}"
: "${REPLAY_TASK:=T1}"
: "${PAR_DATA:=3}"                         # 동시에 도는 task 파이프라인(수집→변환) 수
: "${PAR_EVAL:=4}"                         # 동시에 도는 평가 프로세스 수
: "${POOL_STAGGER:=30}"                    # Isaac Sim 시작이 겹치지 않게 두는 간격(초)
: "${LOG_DIR:=$TP/docs/run_logs}"
: "${STATUS_TSV:=$LOG_DIR/chain_status.tsv}"
: "${VRAM_DIR:=$HOME/vla_lab_runs}"
: "${REPLAY_VIDEO_DIR:=$HOME/vla_lab_runs/replay$([ "$COND" = baseline ] || echo "_$COND")}"
_n_tasks=$(wc -w <<<"$TASKS")
: "${TOTAL_EPISODES:=$((_n_tasks * NUM_DEMOS))}"
SUMMARY_OUT="${SUMMARY_OUT:-$LOG_DIR/${COND}_summarize.log}"
REPLAY_OUT="${REPLAY_OUT:-$LOG_DIR/${COND}_replay.log}"
TRAIN_LOG="${TRAIN_LOG:-$LOG_DIR/${COND}_train.log}"
TRY_MARK="=== chain try"

now() { date '+%F %T'; }
re_escape() { sed -e 's/[][\.^$*+?(){}|/]/\\&/g' <<<"$1"; }
json_get() {  # json_get <file> <key> -> JSON 값 (true/false/숫자/문자열), 없으면 빈 줄
    python3 - "$1" "$2" <<'PY' 2>/dev/null || true
import json, sys
try:
    v = json.load(open(sys.argv[1])).get(sys.argv[2])
    print(v if isinstance(v, str) else json.dumps(v))
except Exception:
    print("")
PY
}
last_try() {  # 로그에서 마지막 시도 구간만 출력
    [ -f "$1" ] || return 0
    awk -v m="$TRY_MARK" 'index($0, m) == 1 { buf = ""; next } { buf = buf $0 "\n" } END { printf "%s", buf }' "$1"
}

# ---------- 판정 ----------
stage_pattern() {  # 그 단계 프로세스의 명령줄 정규식 (pgrep -f)
    local stage="$1" task="${2:-}"
    case "$stage" in
        collect)   echo "collect_[^ ]*\.py .*--task ${task} .*--output $(re_escape "$DATA_ROOT/$task/oracle")( |\$)" ;;
        export)    echo "export_dataset\.py .*--output $(re_escape "$DATA_ROOT/$task/oracle")( |\$)" ;;
        merge)     echo "merge_datasets\.py .*--output $(re_escape "$MERGED")( |\$)" ;;
        summarize) echo "summarize_dataset\.py .*--root $(re_escape "$MERGED")( |\$)" ;;
        replay)    echo "replay_episode\.py .*--root $(re_escape "$DATA_ROOT/$REPLAY_TASK/oracle")( |\$)" ;;
        train)     echo "train_smolvla[^ ]*\.py .*--output_dir[ =]$(re_escape "$RUN_DIR")( |\$)" ;;
        eval)      echo "eval_smolvla\.py --task ${task} .*--output $(re_escape "$EVAL_DIR")( |\$)|eval_smolvla\.sh .*--output $(re_escape "$EVAL_DIR")( .*)? --tasks ${task}( |\$)" ;;
        failure)   echo "failure_analysis\.py .*--eval $(re_escape "$EVAL_DIR")( |\$)" ;;
        *) echo "unknown stage $stage" >&2; return 2 ;;
    esac
}
stage_proc_alive() { pgrep -f -- "$(stage_pattern "$@")" >/dev/null 2>&1; }

stage_artifacts_ok() {
    local stage="$1" task="${2:-}" f
    case "$stage" in
        collect)
            f="$DATA_ROOT/$task/oracle_raw/oracle_summary.json"
            [ -f "$f" ] && [ "$(json_get "$f" saved)" = "$NUM_DEMOS" ] ;;
        export)
            f="$DATA_ROOT/$task/validation.json"
            [ -f "$f" ] && [ "$(json_get "$f" episodes)" = "$NUM_DEMOS" ] \
                && [ "$(json_get "$f" numeric_arrays_exact_to_raw)" = true ] \
                && [ "$(json_get "$f" all_video_frame_counts_match)" = true ] ;;
        merge)
            f="$MERGED/meta/info.json"
            [ -f "$f" ] && [ "$(json_get "$f" total_episodes)" = "$TOTAL_EPISODES" ] ;;
        summarize)
            last_try "$SUMMARY_OUT" | grep -q "^total: ${TOTAL_EPISODES} episodes" ;;
        replay)
            local n bad
            n=$(last_try "$REPLAY_OUT" | grep -c '^RESULT ' || true)
            bad=$(last_try "$REPLAY_OUT" | grep '^RESULT ' | grep -vc '"replayed_success_original": true' || true)
            [ "$n" -ge 1 ] && [ "$bad" -eq 0 ] ;;
        train)
            f="$RUN_DIR/checkpoints/$(printf '%06d' "$STEPS")/pretrained_model/model.safetensors"
            [ -f "$f" ] && last_try "$TRAIN_LOG" | grep -q "End of training" \
                && last_try "$TRAIN_LOG" | grep -q "dataset.num_episodes=${TOTAL_EPISODES}\b" ;;
        eval)
            f="$EVAL_DIR/$task/summary.json"
            [ -f "$f" ] || return 1
            [ "$(json_get "$f" episodes)" = "$EPISODES" ] || return 1
            local pp; pp=$(json_get "$f" policy_path)
            [ "$pp" = "$CKPT" ] || [ "$(realpath -m "$pp")" = "$(realpath -m "$CKPT")" ] ;;
        failure)
            f="$EVAL_DIR/failure_analysis.json"
            [ -f "$f" ] || return 1
            local s
            for s in "$EVAL_DIR"/T*/summary.json; do   # 평가를 다시 돌린 뒤의 옛 분석은 인정하지 않는다
                [ -e "$s" ] && [ "$s" -nt "$f" ] && return 1
            done
            return 0 ;;
        *) return 2 ;;
    esac
}

stage_status() {  # stage_status <단계> [task] -> done / fail / running
    if stage_proc_alive "$@"; then echo running; return 0; fi   # 프로세스 확인이 먼저다
    if stage_artifacts_ok "$@"; then echo done; else echo fail; fi
}

# ---------- 실행 ----------
tsv() {  # start end stage task try rc status
    [ -f "$STATUS_TSV" ] || printf 'start\tend\tcond\tstage\ttask\ttry\trc\tstatus\n' >"$STATUS_TSV"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$COND" "$3" "$4" "$5" "$6" "$7" >>"$STATUS_TSV"
}

run_stage() {  # run_stage <단계> <task|-> <최대 시도> <log> <명령...>
    local stage="$1" task="$2" tries="$3" log="$4"; shift 4
    local t="$task"; [ "$t" = "-" ] && t=""
    local st; st=$(stage_status "$stage" "$t")
    if [ "$st" = done ]; then
        echo "[chain $(now)] $stage $task: 이미 done, 건너뜀"; tsv "$(now)" "$(now)" "$stage" "$task" 0 - done; return 0
    fi
    if [ "$st" = running ]; then
        echo "[chain $(now)] $stage $task: 이미 다른 프로세스가 돌고 있음 — 띄우지 않음" >&2
        tsv "$(now)" "$(now)" "$stage" "$task" 0 - running; return 2
    fi
    local try rc start
    for try in $(seq 1 "$tries"); do
        start=$(now)
        echo "[chain $start] $stage $task: 시작 (시도 $try/$tries) → $log"
        printf '%s %s %s %s try %s cmd: %s\n' "$TRY_MARK" "$start" "$stage" "$task" "$try" "$*" >>"$log"
        rc=0; "$@" >>"$log" 2>&1 || rc=$?
        st=$(stage_status "$stage" "$t")
        tsv "$start" "$(now)" "$stage" "$task" "$try" "$rc" "$st"
        echo "[chain $(now)] $stage $task: rc=$rc 판정=$st (시도 $try/$tries)"
        [ "$st" = done ] && return 0
    done
    return 1
}

pool() {  # pool <동시 수> <함수> <항목...> : 항목마다 함수를 백그라운드로, 동시 수 제한
    local n="$1" fn="$2"; shift 2
    local -a live=() all=() keep=()
    local it p fail=0
    for it in "$@"; do
        while :; do
            keep=()
            for p in "${live[@]}"; do kill -0 "$p" 2>/dev/null && keep+=("$p"); done
            live=("${keep[@]}")
            [ "${#live[@]}" -lt "$n" ] && break
            sleep 5
        done
        "$fn" "$it" &
        live+=("$!"); all+=("$!")
        sleep "$POOL_STAGGER"
    done
    for p in "${all[@]}"; do wait "$p" || fail=1; done
    return "$fail"
}

data_task() {  # task 하나: 수집 → 변환·검증
    local T="$1"
    # shellcheck disable=SC2086
    run_stage collect "$T" 2 "$LOG_DIR/${COND}_collect_${T}.log" \
        $COLLECT_SH --task "$T" --num-demos "$NUM_DEMOS" --seed-start "$SEED_START" $COLLECT_EXTRA --output "$DATA_ROOT/$T/oracle" || return 1
    run_stage export "$T" 2 "$LOG_DIR/${COND}_export_${T}.log" \
        ./export_dataset.sh --output "$DATA_ROOT/$T/oracle" --format rby1 --validate || return 1
}

phase_data() {
    # shellcheck disable=SC2086
    pool "$PAR_DATA" data_task $TASKS
}

phase_merge() {
    local -a inputs=(); local T
    for T in $TASKS; do inputs+=("$DATA_ROOT/$T/oracle"); done
    run_stage merge - 2 "$LOG_DIR/${COND}_merge.log" \
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${inputs[@]}" --output "$MERGED"
}

phase_summarize() {
    run_stage summarize - 2 "$SUMMARY_OUT" ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$MERGED"
}

phase_replay() {
    run_stage replay - 2 "$REPLAY_OUT" \
        ./replay_dataset.sh --root "$DATA_ROOT/$REPLAY_TASK/oracle" --episode 0,1 --mode action --headless --video "$REPLAY_VIDEO_DIR/"
}

fresh_csv() {  # 이미 있으면 덮어쓰지 않게 시각을 붙인다
    local f="$1"; [ -e "$f" ] && f="${f%.csv}_$(date +%m%d_%H%M%S).csv"; echo "$f"
}

phase_train() {
    export VLA_DATASET_ROOT="$MERGED"   # 붙이지 않으면 train_smolvla.sh 가 조용히 베이스라인 데이터로 학습한다
    local csv; csv=$(fresh_csv "$VRAM_DIR/vram_train_${COND}.csv")
    # 학습은 자동 재시도하지 않는다: --output_dir 이 남아 있으면 LeRobot 이 에러를 내고, 폴더를 지우지 않기로 했다.
    # shellcheck disable=SC2086
    run_stage train - 1 "$TRAIN_LOG" \
        python vla_lab/scripts/vram_monitor.py --out "$csv" -- "$TRAIN_SH" --output_dir "$RUN_DIR" $TRAIN_EXTRA
}

eval_task() {
    local T="$1"
    local -a extra=()
    [ "$EPISODES" = 50 ] || extra+=(--episodes "$EPISODES")
    # shellcheck disable=SC2086
    run_stage eval "$T" 2 "$LOG_DIR/${COND}_eval_${T}.log" \
        ./vla_lab/eval_smolvla.sh --policy-path "$CKPT" --output "$EVAL_DIR" "${extra[@]}" $EVAL_EXTRA --tasks "$T"
}

phase_eval() {
    local csv pidlog mon watch rc=0
    csv=$(fresh_csv "$VRAM_DIR/vram_eval_${COND}.csv")
    pidlog="$LOG_DIR/${COND}_eval_pids.log"
    { echo "=== $(now) 평가 시작 전 GPU compute PID"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; } >>"$pidlog"
    python vla_lab/scripts/vram_monitor.py --out "$csv" >>"$LOG_DIR/${COND}_eval_vram_monitor.log" 2>&1 &
    mon=$!
    ( while :; do { echo "--- $(now)"; pgrep -af "eval_smolvla\.py .*--output $(re_escape "$EVAL_DIR")( |\$)" || true; } >>"$pidlog"; sleep 60; done ) &
    watch=$!
    # shellcheck disable=SC2086
    pool "$PAR_EVAL" eval_task $EVAL_TASKS || rc=$?
    kill "$watch" "$mon" 2>/dev/null || true
    wait "$watch" "$mon" 2>/dev/null || true
    { echo "=== $(now) VRAM 요약 ($csv)"; python vla_lab/scripts/vram_monitor.py --summary "$csv"; } >>"$pidlog" 2>&1 || true
    ./run_python.sh vla_lab/scripts/eval_summary.py --output "$EVAL_DIR" 2>&1 | tee -a "$LOG_DIR/${COND}_eval_summary.log" || rc=1
    return "$rc"
}

phase_failure() {
    run_stage failure - 2 "$LOG_DIR/${COND}_failure_analysis.log" ./run_python.sh vla_lab/scripts/failure_analysis.py --eval "$EVAL_DIR"
}

print_status() {
    local T
    printf '%-10s %-5s %s\n' stage task status
    for T in $TASKS; do printf '%-10s %-5s %s\n' collect "$T" "$(stage_status collect "$T")"; done
    for T in $TASKS; do printf '%-10s %-5s %s\n' export "$T" "$(stage_status export "$T")"; done
    for s in merge summarize replay train; do printf '%-10s %-5s %s\n' "$s" - "$(stage_status "$s")"; done
    for T in $EVAL_TASKS; do printf '%-10s %-5s %s\n' eval "$T" "$(stage_status eval "$T")"; done
    printf '%-10s %-5s %s\n' failure - "$(stage_status failure)"
}

main() {
    local phases=("$@")
    [ "${#phases[@]}" -gt 0 ] || { echo "usage: chain.sh run|status|<data merge summarize replay train eval failure ...>" >&2; exit 2; }
    if [ "${phases[0]}" = status ]; then print_status; return 0; fi
    [ "${phases[0]}" = run ] && phases=(data merge summarize replay train eval failure)
    mkdir -p "$LOG_DIR" "$VRAM_DIR"
    cd "$LW"
    echo "[chain $(now)] cond=$COND phases=${phases[*]} data=$DATA_ROOT run=$RUN_DIR eval=$EVAL_DIR ckpt=$CKPT"
    echo "[chain $(now)] LW $(git -C "$LW" rev-parse --short HEAD) ($(git -C "$LW" branch --show-current)) par_data=$PAR_DATA par_eval=$PAR_EVAL"
    local ph
    for ph in "${phases[@]}"; do
        echo "[chain $(now)] ===== phase $ph ====="
        if ! "phase_$ph"; then
            echo "[chain $(now)] phase $ph 실패 — 여기서 멈춤" >&2
            exit 1
        fi
    done
    echo "[chain $(now)] 모든 phase 완료: ${phases[*]}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
