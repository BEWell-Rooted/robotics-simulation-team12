"""dell05 W·P 공식 평가(_b) 진행 스냅샷 한 줄(JSON)을 낸다. 실시간 비교 대시보드용.

    python3 tools/spark/dell05_progress.py            # stdout 에 JSON
    python3 tools/spark/dell05_progress.py --append F # F(jsonl) 끝에 한 줄 더함

각 조건: 끝난 에피소드 수, 성공 수, 그리고 같은 (task, seed) 에서 기준 25k 의 기대 성공 수
(우리 공식 평가 3회 평균). task 섞임이 달라도 기준과 같은 조건으로 비교하려고 쓴다.
"""
import datetime as dt
import json
import re
import subprocess
import sys

BASE = "/data1/team12_smolvla/vla_lab_runs"
RUNS = ["eval_smolvla_t1_t10", "eval_smolvla_t1_t10_r2", "eval_smolvla_t1_t10_r3"]
CONDS = {"W": "W_graspweight3_100k", "P": "P_foresight01_100k"}
PAT = re.compile(r"^\[(T\d+)\] episode \d+/50 seed (\d+): (SUCCESS|fail\w*)")

base = {}
for r in RUNS:
    for t in range(1, 11):
        for e in json.load(open(f"{BASE}/{r}/T{t}/episodes.json")):
            k = (e["task"], e["seed"])
            base[k] = base.get(k, 0.0) + (1.0 if e["success"] else 0.0) / len(RUNS)

cmd = "cd ~/tp_smolvla/run_logs && for f in tp_*_b_T*.log; do echo \"## $f\"; grep -E '^\\[T[0-9]+\\] episode' $f; done"
out = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "hg@192.168.20.30", cmd],
                     capture_output=True, text=True, timeout=60).stdout
now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
snap = {"t": now}
cur = None
per = {c: {"done": 0, "succ": 0, "base": 0.0, "tasks": {}} for c in CONDS}
for line in out.splitlines():
    if line.startswith("## "):
        cur = next((c for c, n in CONDS.items() if f"tp_{n}_b_" in line), None)
        continue
    m = PAT.match(line)
    if not m or cur is None:
        continue
    t, seed, res = m.group(1), int(m.group(2)), m.group(3)
    p = per[cur]
    p["done"] += 1
    p["succ"] += res == "SUCCESS"
    p["base"] += base[(t, seed)]
    tk = p["tasks"].setdefault(t, [0, 0, 0.0])  # [끝난 수, 성공 수, 같은 seed 기준 기대 성공]
    tk[0] += 1
    tk[1] += res == "SUCCESS"
    tk[2] = round(tk[2] + base[(t, seed)], 2)
rows = []
for c, p in per.items():
    rows.append({"t": now, "cond": c, "done": p["done"], "succ": p["succ"],
                 "base_exp": round(p["base"], 2), "tasks": p["tasks"]})
if "--append" in sys.argv:
    with open(sys.argv[sys.argv.index("--append") + 1], "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(rows, ensure_ascii=False))
