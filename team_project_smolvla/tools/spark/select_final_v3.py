"""최종 제출 모델 선택 v3 (docs/log_1214.md 「12/15 18:50 제출 모델 규칙 변경 3」 그대로).

    python3 tools/spark/select_final_v3.py <경한 failure_analysis.json> [--out 결과.json]

- T1~T8·T10: 조건(W·P)마다 50회를 먼저 채운 기기(dell05 _b 또는 Spark 2회차)의 50회.
  먼저 = seed 100049 에피소드 파일 mtime (epoch).
- T9: seed 마다 dell05 순차 → spark3 순차 → dell05 분할 → spark2 분할 → spark1 분할 순서로 처음 있는 값.
- W·P 모두 500회가 차면 complete=true. 같은 500회에서 경한 10만 step 도 세고, 가장 많은 쪽이 최종
  (같으면 경한 → W → P). 500회가 안 찼으면 final 은 null 이고 빠진 수만 알린다.
"""
import datetime as dt
import json
import re
import subprocess
import sys

CONDS = {"W": "W_graspweight3_100k", "P": "P_foresight01_100k"}
TASKS = [f"T{i}" for i in range(1, 11)]
SEEDS = list(range(100000, 100050))
ORDER = ["K", "W", "P"]
PAT = re.compile(r"^\[(T\d+)\] episode \d+/\d+ seed (\d+): (SUCCESS|fail\w*)")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
HOSTS = {
    "dell05": ("hg@192.168.20.30", "~/tp_smolvla/run_logs/tp_{n}_b_{t}.log", "~/tp_smolvla/runs/eval_{n}_b/{t}"),
    "spark1": ("spark1", "~/tp_smolvla/run_logs/{n}_eval_{t}.log", "~/vla_lab_runs/eval_{n}/{t}"),
    "spark2": ("spark2", "~/tp_smolvla/run_logs/{n}_eval_{t}.log", "~/vla_lab_runs/eval_{n}/{t}"),
    "spark3": ("spark3", "~/tp_smolvla/run_logs/{n}_eval_{t}.log", "~/vla_lab_runs/eval_{n}/{t}"),
}
FILL = {"dell05": "100026_100033", "spark2": "100034_100041", "spark1": "100042_100049"}
T9_ORDER = [("dell05", "seq"), ("spark3", "seq"), ("dell05", "fill"), ("spark2", "fill"), ("spark1", "fill")]


def parse(out):
    res, cur = {}, None
    for line in out.splitlines():
        if line.startswith("## "):
            key = tuple(line[3:].split())
            cur = res.setdefault(key, {"seeds": {}, "mtime": 0})
        elif line.startswith("MTIME") and cur is not None:
            cur["mtime"] = int(line.split()[1])
        else:
            m = PAT.match(line)
            if m and cur is not None:
                cur["seeds"][int(m.group(2))] = m.group(3) == "SUCCESS"
    return res


def read_host(host):
    tgt, lg, rd = HOSTS[host]
    parts = []
    for c, n in CONDS.items():
        for t in TASKS:
            l, r = lg.format(n=n, t=t), rd.format(n=n, t=t)
            parts.append(f"echo '## seq {c} {t}'; [ -f {l} ] && grep -E '^\\[{t}\\] episode' {l}; "
                         f"echo MTIME $(stat -c %Y {r}/episode_seed100049.npz 2>/dev/null || echo 0)")
        if host in FILL:
            l = f"~/tp_smolvla/run_logs/tp_t9fill_{n}_{FILL[host]}.log"
            parts.append(f"echo '## fill {c} T9'; [ -f {l} ] && grep -E '^\\[T9\\] episode' {l}; echo MTIME 0")
    out = subprocess.run(SSH + [tgt, "; ".join(parts)], capture_output=True, text=True, timeout=120).stdout
    return parse(out)


data = {h: read_host(h) for h in HOSTS}
k_fail = {(e["task"], int(e["seed"])) for e in json.load(open(sys.argv[1]))["episodes"]}

val = {"W": {}, "P": {}}
source = {}
for t in TASKS:
    if t == "T9":
        src = {"W": {}, "P": {}}
        for c in CONDS:
            for s in SEEDS:
                for h, kind in T9_ORDER:
                    d = data[h].get((kind, c, t))
                    if d and s in d["seeds"]:
                        val[c][(t, s)] = d["seeds"][s]
                        src[c][f"{h}_{kind}"] = src[c].get(f"{h}_{kind}", 0) + 1
                        break
        source[t] = src
        continue
    source[t] = {}
    for c in CONDS:
        cand = [(d[("seq", c, t)]["mtime"], h) for h, d in data.items()
                if ("seq", c, t) in d and len(d[("seq", c, t)]["seeds"]) == 50 and d[("seq", c, t)]["mtime"] > 0]
        if cand:
            _, h = min(cand)
            source[t][c] = h
            for s, ok in data[h][("seq", c, t)]["seeds"].items():
                val[c][(t, s)] = ok
        else:
            source[t][c] = "incomplete"

need = {(t, s) for t in TASKS for s in SEEDS}
missing = {c: len(need - set(val[c])) for c in CONDS}
complete = all(v == 0 for v in missing.values())
common = sorted(set(val["W"]) & set(val["P"]), key=lambda k: (int(k[0][1:]), k[1]))
per_task = {}
for t, s in common:
    d = per_task.setdefault(t, {"n": 0, "K": 0, "W": 0, "P": 0})
    d["n"] += 1
    d["K"] += (t, s) not in k_fail
    d["W"] += val["W"][(t, s)]
    d["P"] += val["P"][(t, s)]
report = {"at": dt.datetime.now().isoformat(timespec="seconds"), "rule": "log_1214 12/15 18:50 (v3)",
          "complete": complete, "missing": missing, "n_common": len(common), "source": source}
if complete:
    score = {k: sum(v[k] for v in per_task.values()) for k in ORDER}
    report.update(score=score, per_task=per_task,
                  final=max(ORDER, key=lambda c: (score[c], -ORDER.index(c))))
else:
    report["final"] = None
print(json.dumps(report, ensure_ascii=False, indent=1))
if "--out" in sys.argv:
    json.dump(report, open(sys.argv[sys.argv.index("--out") + 1], "w"), ensure_ascii=False, indent=1)
