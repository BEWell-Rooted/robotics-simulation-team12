#!/usr/bin/env bash
# 수집 프로세스 N 개를 동시에 돌려 시범 1개당 걸린 시간을 잰다 (동시 실행 수 결정용). 결과는 ~/datasets/vla_lab/_smoke/par<N>_<i>/.
#   bash par_probe.sh 2
set -uo pipefail
N="$1"; source "$HOME/tp_smolvla/tools/env.sh"; cd "$LW"
t0=$(date +%s)
for i in $(seq 1 "$N"); do
    ( ./vla_lab/collect_oracle.sh --task T1 --num-demos 2 --seed-start $((10 * i)) --output "$HOME/datasets/vla_lab/_smoke/par${N}_$i/T1/oracle" 2>&1 | grep -E "SAVED|FAILED|SUMMARY|Traceback|Error" | sed "s/^/[par$N #$i] /" ) &
    sleep 20
done
( while sleep 5; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';'; echo " load $(cut -d' ' -f1 /proc/loadavg) mem_avail_gb $(awk '/MemAvailable/ {printf "%.0f", $2/1048576}' /proc/meminfo)"; done ) > "$HOME/tp_smolvla/run_logs/s0_par_probe_${N}_usage.log" &
mon=$!
wait $(jobs -p | grep -v "^$mon$")
kill $mon 2>/dev/null
echo "PAR_PROBE N=$N total_wall_s=$(( $(date +%s) - t0 ))"
sort -t' ' -k4 -n "$HOME/tp_smolvla/run_logs/s0_par_probe_${N}_usage.log" | tail -n 1
