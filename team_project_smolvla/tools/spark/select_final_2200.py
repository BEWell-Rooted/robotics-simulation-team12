"""12/15 22:00 최종 제출 모델 선택 (docs/log_1214.md 「12/15 17:50 제출 모델 규칙 변경」 그대로).

    python3 tools/spark/select_final_2200.py <경한 failure_analysis.json> [--out 결과.json]

비교 집합 = dell05 _b 로그에서 W와 P가 둘 다 끝낸 (task, seed).
그 집합에서 W·P 성공(dell05 로그), 경한 10만 step 성공(경한 failure_analysis 실패 목록에 없으면 성공)을 센다.
가장 많은 쪽이 최종. 같으면 경한(K) → W → P.
"""
import datetime as dt
import json
import re
import subprocess
import sys

CONDS = {"W": "W_graspweight3_100k", "P": "P_foresight01_100k"}
PAT = re.compile(r"^\[(T\d+)\] episode \d+/50 seed (\d+): (SUCCESS|fail\w*)")
ORDER = ["K", "W", "P"]

k_fail = {(e["task"], int(e["seed"])) for e in json.load(open(sys.argv[1]))["episodes"]}
cmd = "cd ~/tp_smolvla/run_logs && for f in tp_*_b_T*.log; do echo \"## $f\"; grep -E '^\\[T[0-9]+\\] episode' $f; done"
out = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "hg@192.168.20.30", cmd],
                     capture_output=True, text=True, timeout=90, check=True).stdout
res = {c: {} for c in CONDS}
cur = None
for line in out.splitlines():
    if line.startswith("## "):
        cur = next((c for c, n in CONDS.items() if f"tp_{n}_b_" in line), None)
        continue
    m = PAT.match(line)
    if m and cur:
        res[cur][(m.group(1), int(m.group(2)))] = m.group(3) == "SUCCESS"

common = sorted(set(res["W"]) & set(res["P"]), key=lambda k: (int(k[0][1:]), k[1]))
score = {"K": sum((k not in k_fail) for k in common),
         "W": sum(res["W"][k] for k in common),
         "P": sum(res["P"][k] for k in common)}
per_task = {}
for t, s in common:
    d = per_task.setdefault(t, {"n": 0, "K": 0, "W": 0, "P": 0})
    d["n"] += 1
    d["K"] += (t, s) not in k_fail
    d["W"] += res["W"][(t, s)]
    d["P"] += res["P"][(t, s)]
best = max(ORDER, key=lambda c: (score[c], -ORDER.index(c)))
report = {"at": dt.datetime.now().isoformat(timespec="seconds"), "n_common": len(common),
          "score": score, "per_task": per_task, "final": best,
          "done": {c: len(v) for c, v in res.items()}}
print(json.dumps(report, ensure_ascii=False, indent=1))
if "--out" in sys.argv:
    json.dump(report, open(sys.argv[sys.argv.index("--out") + 1], "w"), ensure_ascii=False, indent=1)
