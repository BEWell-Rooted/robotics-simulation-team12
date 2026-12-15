"""12/15 22:00 최종 제출 모델 선택 v2 (docs/log_1214.md 「12/15 18:25 제출 모델 규칙 변경 2」 그대로).

    python3 tools/spark/select_final_2200_v2.py <경한 failure_analysis.json> [--out 결과.json]

- 조건(W·P) × task 마다 22:00 까지 50회를 다 채운 기기의 50회를 쓴다. 둘 다 채웠으면 먼저 끝난 쪽
  (seed 100049 에피소드 파일 mtime, epoch 기준이라 기기 시간대와 무관).
- W·P 중 하나라도 50회를 못 채운 task 는 W·P 가 같은 기기에서 둘 다 끝낸 seed 만 쓴다. 두 기기 다 있으면 dell05 먼저.
- 비교 집합 = W·P 둘 다 값이 있는 (task, seed). 같은 집합에서 경한 10만 step(실패 목록에 없으면 성공)도 센다.
- 가장 많은 쪽이 최종. 같으면 경한(K) → W → P.
"""
import datetime as dt
import json
import re
import subprocess
import sys

CONDS = {"W": "W_graspweight3_100k", "P": "P_foresight01_100k"}
TASKS = [f"T{i}" for i in range(1, 11)]
ORDER = ["K", "W", "P"]
PAT = re.compile(r"^\[(T\d+)\] episode \d+/50 seed (\d+): (SUCCESS|fail\w*)")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
# 기기: (ssh 대상, 로그 경로 틀, 결과 폴더 틀)
HOSTS = {
    "dell05": ("hg@192.168.20.30", "~/tp_smolvla/run_logs/tp_{n}_b_{t}.log", "~/tp_smolvla/runs/eval_{n}_b/{t}"),
    "spark1": ("spark1", "~/tp_smolvla/run_logs/{n}_eval_{t}.log", "~/vla_lab_runs/eval_{n}/{t}"),
    "spark2": ("spark2", "~/tp_smolvla/run_logs/{n}_eval_{t}.log", "~/vla_lab_runs/eval_{n}/{t}"),
    "spark3": ("spark3", "~/tp_smolvla/run_logs/{n}_eval_{t}.log", "~/vla_lab_runs/eval_{n}/{t}"),
}


def read_host(host):
    tgt, lg, rd = HOSTS[host]
    parts = []
    for c, n in CONDS.items():
        for t in TASKS:
            l, r = lg.format(n=n, t=t), rd.format(n=n, t=t)
            parts.append(f"echo '## {c} {t}'; [ -f {l} ] && grep -E '^\\[T[0-9]+\\] episode' {l}; "
                         f"echo MTIME $(stat -c %Y {r}/episode_seed100049.npz 2>/dev/null || echo 0)")
    out = subprocess.run(SSH + [tgt, "; ".join(parts)], capture_output=True, text=True, timeout=120).stdout
    res, cur = {}, None
    for line in out.splitlines():
        if line.startswith("## "):
            c, t = line[3:].split()
            cur = res.setdefault((c, t), {"seeds": {}, "mtime": 0})
        elif line.startswith("MTIME") and cur is not None:
            cur["mtime"] = int(line.split()[1])
        else:
            m = PAT.match(line)
            if m and cur is not None and m.group(1) == t:
                cur["seeds"][int(m.group(2))] = m.group(3) == "SUCCESS"
    return res


data = {h: read_host(h) for h in HOSTS}
k_fail = {(e["task"], int(e["seed"])) for e in json.load(open(sys.argv[1]))["episodes"]}

chosen = {"W": {}, "P": {}}
source = {}
for t in TASKS:
    full = {}
    for c in CONDS:
        cand = [(d[(c, t)]["mtime"], h) for h, d in data.items()
                if (c, t) in d and len(d[(c, t)]["seeds"]) == 50 and d[(c, t)]["mtime"] > 0]
        if cand:
            _, h = min(cand)
            full[c] = h
            for s, ok in data[h][(c, t)]["seeds"].items():
                chosen[c][(t, s)] = ok
    if len(full) == 2:
        source[t] = {"W": full["W"], "P": full["P"], "mode": "full"}
        continue
    # 50회 미완(W·P 중 하나라도): 같은 기기에서 W·P 둘 다 끝낸 seed 만 쓴다 (dell05 먼저)
    for c in CONDS:
        for k in [k for k in chosen[c] if k[0] == t]:
            del chosen[c][k]
    used = []
    for h in ["dell05", "spark1", "spark2", "spark3"]:
        w, p = data[h].get(("W", t)), data[h].get(("P", t))
        if not w or not p:
            continue
        for s in sorted(set(w["seeds"]) & set(p["seeds"])):
            if (t, s) not in chosen["W"]:
                chosen["W"][(t, s)] = w["seeds"][s]
                chosen["P"][(t, s)] = p["seeds"][s]
                if h not in used:
                    used.append(h)
    source[t] = {"mode": "partial_same_machine", "hosts": used}

common = sorted(set(chosen["W"]) & set(chosen["P"]), key=lambda k: (int(k[0][1:]), k[1]))
score = {"K": sum((k not in k_fail) for k in common),
         "W": sum(chosen["W"][k] for k in common), "P": sum(chosen["P"][k] for k in common)}
per_task = {}
for t, s in common:
    d = per_task.setdefault(t, {"n": 0, "K": 0, "W": 0, "P": 0})
    d["n"] += 1
    d["K"] += (t, s) not in k_fail
    d["W"] += chosen["W"][(t, s)]
    d["P"] += chosen["P"][(t, s)]
best = max(ORDER, key=lambda c: (score[c], -ORDER.index(c)))
report = {"at": dt.datetime.now().isoformat(timespec="seconds"), "rule": "log_1214 12/15 18:25",
          "n_common": len(common), "score": score, "final": best, "per_task": per_task, "source": source}
print(json.dumps(report, ensure_ascii=False, indent=1))
if "--out" in sys.argv:
    json.dump(report, open(sys.argv[sys.argv.index("--out") + 1], "w"), ensure_ascii=False, indent=1)
