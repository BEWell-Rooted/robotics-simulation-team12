"""W·P 평가를 모든 기기(dell05 + Spark 1~3, 순차 평가 + T9 seed 나눠 돈 평가)에서 모아 스냅샷을 낸다.

    python3 tools/spark/all_progress.py <경한 failure_analysis.json>                 # 지금 스냅샷 (stdout)
    python3 tools/spark/all_progress.py <경한 json> --backfill 30 --since 2026-12-15T14:30+09:00
        # 에피소드 파일 시각으로 과거 스냅샷을 30분 간격으로 다시 만든다

(task, seed) 하나에 값 하나만 센다. 어느 기기 값을 쓰는지는 select_final_v3.py 와 같다:
T9 외 task 는 50회를 먼저 채운 기기, 그다음 dell05 → spark1 → spark2 → spark3 순서.
T9 는 dell05 순차 → spark3 순차 → dell05 분할 → spark2 분할 → spark1 분할 순서.
각 task 값: [끝난 seed 수, 성공 수, 같은 seed 기준 25k 기대 성공, 같은 seed 경한 10만 step 성공].
"""
import contextlib
import datetime as dt
import io
import json
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KF = sys.argv[1]
sys_argv = sys.argv
sys.argv = ["select_final_v3.py", KF]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(HERE / "select_final_v3.py"))
sys.argv = sys_argv
data, k_fail, HOSTS, FILL, CONDS, TASKS, SSH = (g[k] for k in ["data", "k_fail", "HOSTS", "FILL", "CONDS", "TASKS", "SSH"])

BASE = "/data1/team12_smolvla/vla_lab_runs"
base = {}
for r in ["eval_smolvla_t1_t10", "eval_smolvla_t1_t10_r2", "eval_smolvla_t1_t10_r3"]:
    for t in TASKS:
        for e in json.load(open(f"{BASE}/{r}/{t}/episodes.json")):
            base[(e["task"], e["seed"])] = base.get((e["task"], e["seed"]), 0.0) + (1.0 if e["success"] else 0.0) / 3


def mtimes(host):
    """{(kind, cond, task): {seed: mtime}} — 에피소드 파일 시각."""
    tgt, _, rd = HOSTS[host]
    root = "~/tp_smolvla/runs" if host == "dell05" else "~/vla_lab_runs"
    parts = []
    for c, n in CONDS.items():
        for t in TASKS:
            parts.append(f"echo '## seq {c} {t}'; stat -c '%Y %n' {rd.format(n=n, t=t)}/episode_seed*.npz 2>/dev/null")
        if host in FILL:
            parts.append(f"echo '## fill {c} T9'; stat -c '%Y %n' {root}/t9fill_{n}_{FILL[host]}/T9/episode_seed*.npz 2>/dev/null")
    out = subprocess.run(SSH + [tgt, "; ".join(parts)], capture_output=True, text=True, timeout=120).stdout
    res, cur = {}, None
    for line in out.splitlines():
        if line.startswith("## "):
            cur = res.setdefault(tuple(line[3:].split()), {})
        elif cur is not None and "episode_seed" in line:
            ts, path = line.split(" ", 1)
            cur[int(path.rsplit("episode_seed", 1)[1].split(".")[0])] = int(ts)
    return res


def pick():
    """{cond: {(task, seed): (ok, source)}}"""
    out = {c: {} for c in CONDS}
    for c in CONDS:
        for t in TASKS:
            order = []
            if t != "T9":
                full = [(d[("seq", c, t)]["mtime"], h) for h, d in data.items()
                        if ("seq", c, t) in d and len(d[("seq", c, t)]["seeds"]) == 50 and d[("seq", c, t)]["mtime"] > 0]
                order += [(min(full)[1], "seq")] if full else []
                order += [(h, "seq") for h in ["dell05", "spark1", "spark2", "spark3"]]
            else:
                order = [("dell05", "seq"), ("spark3", "seq"), ("dell05", "fill"), ("spark2", "fill"), ("spark1", "fill")]
            for h, kind in order:
                d = data[h].get((kind, c, t))
                if not d:
                    continue
                for s, ok in d["seeds"].items():
                    out[c].setdefault((t, s), (ok, (h, kind)))
    return out


def snapshot(sel, at, mt=None):
    rows = []
    for c in CONDS:
        tasks, done, succ, bexp, ksucc = {}, 0, 0, 0.0, 0
        for (t, s), (ok, (h, kind)) in sel[c].items():
            if mt is not None:
                ts = mt[h].get((kind, c, t), {}).get(s)
                if ts is None or ts > at.timestamp():
                    continue
            x = tasks.setdefault(t, [0, 0, 0.0, 0])
            k = (t, s) not in k_fail
            x[0] += 1; x[1] += ok; x[2] = round(x[2] + base[(t, s)], 2); x[3] += k
            done += 1; succ += ok; bexp += base[(t, s)]; ksucc += k
        rows.append({"t": at.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), "cond": c, "scope": "all",
                     "done": done, "succ": succ, "base_exp": round(bexp, 2), "k_succ": ksucc, "tasks": tasks})
    return rows


sel = pick()
now = dt.datetime.now(dt.timezone.utc)
if "--backfill" in sys.argv:
    step = int(sys.argv[sys.argv.index("--backfill") + 1])
    since = dt.datetime.fromisoformat(sys.argv[sys.argv.index("--since") + 1])
    mt = {h: mtimes(h) for h in HOSTS}
    t, rows = since, []
    while t < now:
        rows += snapshot(sel, t, mt)
        t += dt.timedelta(minutes=step)
    rows += snapshot(sel, now)
else:
    rows = snapshot(sel, now)
for r in rows:
    print(json.dumps(r, ensure_ascii=False))
