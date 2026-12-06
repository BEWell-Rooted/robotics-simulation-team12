#!/usr/bin/env bash
# 이 PC(Precision)에서 Spark 1~3 의 작업을 시작·확인하고, Spark 사이의 파일을 이 PC 를 거쳐 옮긴다.
# (Spark 끼리는 서로 ssh 이름을 모른다. 그래서 데이터셋·체크포인트는 이 PC 의 $STORE 를 거친다.)
#
#   fleet.sh sync                                  # tools/ 를 세 대에 다시 복사
#   fleet.sh start spark2 data_a 'TASKS="T1 T4 T7 T10" PAR_DATA=2' data
#                                                  # spark2 의 tmux tp_data_a 에서 chain.sh data 를 돌린다
#   fleet.sh status                                # 세 대의 tmux 세션과 작업별 chain.sh status
#   fleet.sh tail spark2 data_a [줄 수]
#   fleet.sh pull spark2 datasets/vla_lab/T1/oracle        # spark2:~/datasets/vla_lab/T1/oracle → $STORE/datasets/vla_lab/T1/oracle
#   fleet.sh push spark1 datasets/vla_lab/T1/oracle        # $STORE/... → spark1:~/...
# 지우지 않는다(rsync --delete 없음). 이미 있는 tmux 세션 이름으로는 시작하지 않는다.
set -euo pipefail
HOSTS="${HOSTS:-spark1 spark2 spark3}"
TP="${TP:-$HOME/robotics-simulation-team12/team_project_smolvla}"
STORE="${STORE:-/data1/team12_smolvla}"          # Spark 에서 가져온 데이터셋·체크포인트·평가 결과를 두는 곳
S="ssh -o BatchMode=yes -o ConnectTimeout=10"

cmd="${1:-status}"; shift || true
case "$cmd" in
sync)
    for h in $HOSTS; do rsync -a "$TP/tools/spark/" "$TP/tools/chain.sh" "$TP/tools/bench_train_step.py" "$h:tp_smolvla/tools/" && echo "synced $h"; done ;;
start)
    h="$1"; name="$2"; vars="$3"; shift 3
    if $S "$h" "tmux has-session -t tp_$name 2>/dev/null"; then echo "tp_$name already exists on $h"; exit 1; fi
    # 작업 설정을 Spark 쪽 파일로 남긴다 → status 가 같은 설정으로 판정한다
    printf 'export %s\nCHAIN_ARGS="%s"\n' "$vars" "$*" | $S "$h" "cat > ~/tp_smolvla/run_logs/job_$name.env"
    $S "$h" "cd ~/tp_smolvla && tmux new -d -s tp_$name 'source tools/env.sh; source run_logs/job_$name.env; bash tools/chain.sh $* 2>&1 | tee -a run_logs/job_$name.log'"
    echo "started tp_$name on $h: $vars :: chain.sh $*" ;;
status)
    for h in $HOSTS; do
        echo "================ $h  $(date '+%F %T')"
        $S "$h" 'cd ~/tp_smolvla 2>/dev/null || exit 0
            tmux ls 2>/dev/null | grep "^tp_" || echo "(tp_ 세션 없음)"
            nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr "\n" ";"; echo
            for f in run_logs/job_*.env; do [ -f "$f" ] || continue
                echo "--- $f: $(tr "\n" " " < "$f")"
                ( source tools/env.sh; source "$f"; bash tools/chain.sh status 2>&1 | grep -v -E "^\s*$" )
            done' || echo "(연결 실패)"
    done ;;
tail)
    $S "$1" "tail -n ${3:-20} ~/tp_smolvla/run_logs/job_$2.log" ;;
pull)
    h="$1"; rel="${2%/}"; mkdir -p "$STORE/$(dirname "$rel")"
    rsync -a --info=stats1 "$h:$rel" "$STORE/$(dirname "$rel")/" ;;
push)
    h="$1"; rel="${2%/}"; $S "$h" "mkdir -p ~/$(dirname "$rel")"
    rsync -a --info=stats1 "$STORE/$rel" "$h:$(dirname "$rel")/" ;;
*) echo "unknown command: $cmd"; exit 1 ;;
esac
