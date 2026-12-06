#!/usr/bin/env bash
# stage_status 시험: 가짜 폴더·가짜 프로세스로 (a) 완성 (b) 수 모자람+프로세스 없음 (c) 파일 없음+프로세스 없음
# (d) 파일 없음+프로세스 있음 (e) 수 모자람+프로세스 있음 → done / fail / fail / running / running.
# chain.sh 를 source 하므로 chain.sh 와 같은 셸 옵션(set -euo pipefail)으로 돈다.
ROOT="${1:-$(mktemp -d)}"
export COND=test TASKS="T1 T2" NUM_DEMOS=3 STEPS=100 EPISODES=4
export DATA_ROOT="$ROOT/data" MERGED="$ROOT/data/merged/M" RUN_DIR="$ROOT/runs/train" EVAL_DIR="$ROOT/runs/eval"
export CKPT="$ROOT/runs/train/checkpoints/last/pretrained_model" LOG_DIR="$ROOT/logs" VRAM_DIR="$ROOT/runs"
source "$(dirname "${BASH_SOURCE[0]}")/chain.sh"
echo "shell options: $-  pipefail: $(set -o | awk '$1=="pipefail"{print $2}')  root: $ROOT"
mkdir -p "$LOG_DIR"
PASS=0; FAIL=0; FAKE_PIDS=()

fake_proc() { ( exec -a "$1" sleep 600 ) & FAKE_PIDS+=("$!"); sleep 0.3; }
kill_fakes() { for p in "${FAKE_PIDS[@]}"; do kill "$p" 2>/dev/null || true; wait "$p" 2>/dev/null || true; done; FAKE_PIDS=(); }
trap kill_fakes EXIT
check() {  # check <케이스> <기대> <단계> [task]
    local label="$1" want="$2"; shift 2
    local got; got=$(stage_status "$@")
    if [ "$got" = "$want" ]; then PASS=$((PASS + 1)); r=PASS; else FAIL=$((FAIL + 1)); r=FAIL; fi
    printf '%-4s %-9s %-3s case %-28s want %-7s got %s\n' "$r" "$1" "${2:--}" "$label" "$want" "$got"
}
reset_tree() { rm -rf "$ROOT/data" "$ROOT/runs" "$ROOT/logs"; mkdir -p "$LOG_DIR"; }   # 가짜 폴더(임시)만 지운다

# 가짜 산출물 작성기 ------------------------------------------------------------
mk_collect() { mkdir -p "$DATA_ROOT/T1/oracle_raw"; echo "{\"task\":\"T1\",\"attempts\":5,\"saved\":$1}" >"$DATA_ROOT/T1/oracle_raw/oracle_summary.json"; }
mk_export()  { mkdir -p "$DATA_ROOT/T1"; echo "{\"episodes\":$1,\"numeric_arrays_exact_to_raw\":$2,\"all_video_frame_counts_match\":true}" >"$DATA_ROOT/T1/validation.json"; }
mk_merge()   { mkdir -p "$MERGED/meta"; echo "{\"total_episodes\":$1,\"total_frames\":999}" >"$MERGED/meta/info.json"; }
mk_summ()    { printf '%s old try\ntotal: 6 episodes, 1 steps\n%s new try\nT1 3 ...\ntotal: %s episodes, 1234 steps (1.4 min)\n' "$TRY_MARK" "$TRY_MARK" "$1" >"$SUMMARY_OUT"; }
mk_replay()  { printf '%s t\nRESULT {"episode": "episode 0", "replayed_success_original": true}\nRESULT {"episode": "episode 1", "replayed_success_original": %s}\n' "$TRY_MARK" "$1" >"$REPLAY_OUT"; }
mk_train()   { mkdir -p "$RUN_DIR/checkpoints/$1/pretrained_model"; : >"$RUN_DIR/checkpoints/$1/pretrained_model/model.safetensors"
               printf '%s t\nINFO dataset.num_episodes=6\n%s\n' "$TRY_MARK" "$2" >"$TRAIN_LOG"; }
mk_eval()    { mkdir -p "$EVAL_DIR/T1"; echo "{\"task\":\"T1\",\"episodes\":$1,\"successes\":1,\"policy_path\":\"$2\"}" >"$EVAL_DIR/T1/summary.json"; }
mk_fail()    { mkdir -p "$EVAL_DIR"; echo '{"table":[]}' >"$EVAL_DIR/failure_analysis.json"; }

P_collect="python collect_oracle.py --task T1 --num-demos 3 --seed-start 0 --output $DATA_ROOT/T1/oracle"
P_export="python scripts/export_dataset.py --output $DATA_ROOT/T1/oracle --format rby1 --validate"
P_merge="python vla_lab/scripts/merge_datasets.py --inputs x y --output $MERGED"
P_summ="python vla_lab/scripts/summarize_dataset.py --root $MERGED"
P_replay="python scripts/replay_episode.py --root $DATA_ROOT/T1/oracle --episode 0,1"
P_train="python vla_lab/scripts/train_smolvla.py --max-vram-gb 7.0 -- --steps=25000 --output_dir $RUN_DIR"
P_eval="python vla_lab/scripts/eval_smolvla.py --task T1 --policy-path $CKPT --output $EVAL_DIR"
P_evalsh="bash ./vla_lab/eval_smolvla.sh --policy-path $CKPT --output $EVAL_DIR --tasks T1"
P_fail="python vla_lab/scripts/failure_analysis.py --eval $EVAL_DIR"

echo "===== (a) 완성된 산출물 → done"
reset_tree
mk_collect 3; mk_export 3 true; mk_merge 6; mk_summ 6; mk_replay true; mk_train 000100 "INFO End of training"; mk_eval 4 "$CKPT"; sleep 1.1; mk_fail
check "a complete" done collect T1; check "a complete" done export T1; check "a complete" done merge; check "a complete" done summarize
check "a complete" done replay; check "a complete" done train; check "a complete" done eval T1; check "a complete" done failure

echo "===== (b) 수가 모자람 + 프로세스 없음 → fail"
reset_tree
mk_collect 2; mk_export 2 true; mk_merge 5; mk_summ 5; mk_replay false; mk_train 000100 "INFO step:100"; mk_eval 3 "$CKPT"; mk_fail; sleep 1.1; mk_eval 3 "$CKPT"
check "b short" fail collect T1; check "b short" fail export T1; check "b short" fail merge; check "b short" fail summarize
check "b replay false" fail replay; check "b no End of training" fail train; check "b short" fail eval T1; check "b stale analysis" fail failure
mk_export 3 false;                      check "b validate false" fail export T1
mk_train 000050 "INFO End of training"; rm -rf "$RUN_DIR/checkpoints/000100"; check "b wrong last step" fail train
mk_eval 4 "/some/other/ckpt";           check "b wrong policy_path" fail eval T1
mk_collect 3;                           check "b T2 has no files (T1 ok)" fail collect T2

echo "===== (c) 파일 없음 + 프로세스 없음 → fail"
reset_tree
check "c nothing" fail collect T1; check "c nothing" fail export T1; check "c nothing" fail merge; check "c nothing" fail summarize
check "c nothing" fail replay; check "c nothing" fail train; check "c nothing" fail eval T1; check "c nothing" fail failure

echo "===== (d) 파일 없음 + 프로세스 있음 → running"
fake_proc "$P_collect"; fake_proc "$P_export"; fake_proc "$P_merge"; fake_proc "$P_summ"; fake_proc "$P_replay"; fake_proc "$P_train"; fake_proc "$P_eval"; fake_proc "$P_fail"
check "d proc only" running collect T1; check "d proc only" running export T1; check "d proc only" running merge; check "d proc only" running summarize
check "d proc only" running replay; check "d proc only" running train; check "d proc only" running eval T1; check "d proc only" running failure
check "d T1 proc must not match T10" fail collect T10; check "d T1 proc must not match T2" fail eval T2
kill_fakes
fake_proc "$P_evalsh"; check "d eval wrapper proc" running eval T1; check "d wrapper T1 not T2" fail eval T2; kill_fakes
check "d after kill" fail collect T1

echo "===== (e) 수가 모자람 + 프로세스 있음 → running"
mk_collect 2; mk_export 2 true; mk_merge 5; mk_summ 5; mk_replay false; mk_train 000050 "INFO step:50"; mk_eval 3 "$CKPT"
fake_proc "$P_collect"; fake_proc "$P_export"; fake_proc "$P_merge"; fake_proc "$P_summ"; fake_proc "$P_replay"; fake_proc "$P_train"; fake_proc "$P_eval"; fake_proc "$P_fail"
check "e short+proc" running collect T1; check "e short+proc" running export T1; check "e short+proc" running merge; check "e short+proc" running summarize
check "e short+proc" running replay; check "e short+proc" running train; check "e short+proc" running eval T1; check "e short+proc" running failure
kill_fakes

echo "===== 다른 조건(다른 폴더)의 프로세스는 이 조건의 판정에 섞이지 않는다"
fake_proc "python collect_oracle.py --task T1 --num-demos 3 --seed-start 0 --output /other/root/T1/oracle"
fake_proc "python vla_lab/scripts/eval_smolvla.py --task T1 --policy-path x --output ${EVAL_DIR}_other"
check "other cond proc" fail collect T1; check "other cond proc" fail eval T1
kill_fakes

echo "RESULT pass=$PASS fail=$FAIL"
[ "$FAIL" -eq 0 ]
