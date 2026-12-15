"""최종 500회 비교 집합(select_final_v3 규칙)에서 W·P 실패 에피소드의 단계를 원본 failure_analysis.classify 로 판정해 모은다.

    python3 tools/spark/stages_final.py <경한 failure_analysis.json> --out <결과 json>

seed 마다 어느 기기 값을 쓰는지는 select_final_v3.py / all_progress.py 와 같다. 판정은 각 기기에서 stage_wrap.py 로 하고
결과 폴더에는 아무것도 쓰지 않는다. 경한 10만 step 은 경한 PC 의 failure_analysis.json, Baseline 은 numbers.json 의 3회 평균.
"""
import contextlib
import io
import json
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KF = sys.argv[1]
argv = sys.argv
sys.argv = ["select_final_v3.py", KF]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(HERE / "select_final_v3.py"))
sys.argv = argv
data, HOSTS, FILL, CONDS, TASKS, SSH = (g[k] for k in ["data", "HOSTS", "FILL", "CONDS", "TASKS", "SSH"])
STAGES = ["approach", "grasp", "transport", "place", "timeout"]
ENV = {"dell05": "source ~/tp_smolvla/tools/env_x86.sh", "spark1": "source ~/tp_smolvla/tools/env.sh",
       "spark2": "source ~/tp_smolvla/tools/env.sh", "spark3": "source ~/tp_smolvla/tools/env.sh"}
FA = "~/tp_smolvla/lightwheel_rby1_transfer/vla_lab/scripts/failure_analysis.py"


def root(h, kind, n):
    base = "~/tp_smolvla/runs" if h == "dell05" else "~/vla_lab_runs"
    if kind == "seq":
        return HOSTS[h][2].format(n=n, t="X").rsplit("/", 1)[0]
    return f"{base}/t9fill_{n}_{FILL[h]}"


# 판정 시점(select_v3.json 의 at) 뒤에 끝난 에피소드는 빼서 그때의 선택을 그대로 재현한다
import datetime as dt
CUT = dt.datetime.fromisoformat(json.load(open(HERE.parent.parent / "docs/run_logs/select_final/select_v3.json"))["at"]).astimezone().timestamp()


def mtimes(h):
    parts = []
    for c, n in CONDS.items():
        for t in TASKS:
            parts.append(f"echo '## seq {c} {t}'; stat -c '%Y %n' {root(h, 'seq', n)}/{t}/episode_seed*.npz 2>/dev/null")
        if h in FILL:
            parts.append(f"echo '## fill {c} T9'; stat -c '%Y %n' {root(h, 'fill', n)}/T9/episode_seed*.npz 2>/dev/null")
    out = subprocess.run(SSH + [HOSTS[h][0], "; ".join(parts)], capture_output=True, text=True, timeout=120).stdout
    res, cur = {}, None
    for line in out.splitlines():
        if line.startswith("## "):
            cur = res.setdefault(tuple(line[3:].split()), {})
        elif cur is not None and "episode_seed" in line:
            ts, path = line.split(" ", 1)
            cur[int(path.rsplit("episode_seed", 1)[1].split(".")[0])] = int(ts)
    return res


MT = {h: mtimes(h) for h in HOSTS}
for h, d in data.items():
    for key, v in d.items():
        kind, c, t = key
        ok_t = MT[h].get((kind, c, t), {})
        v["seeds"] = {s: r for s, r in v["seeds"].items() if ok_t.get(s, 10**12) <= CUT}
        if len(v["seeds"]) < 50:
            v["mtime"] = 0
sel = {c: {} for c in CONDS}  # (task, seed) -> (ok, host, kind)
for c in CONDS:
    for t in TASKS:
        if t != "T9":
            full = [(d[("seq", c, t)]["mtime"], h) for h, d in data.items()
                    if ("seq", c, t) in d and len(d[("seq", c, t)]["seeds"]) == 50 and d[("seq", c, t)]["mtime"] > 0]
            order = [(min(full)[1], "seq")] + [(h, "seq") for h in ["dell05", "spark1", "spark2", "spark3"]]
        else:
            order = [("dell05", "seq"), ("spark3", "seq"), ("dell05", "fill"), ("spark2", "fill"), ("spark1", "fill")]
        for h, kind in order:
            d = data[h].get((kind, c, t))
            if d:
                for s, ok in d["seeds"].items():
                    sel[c].setdefault((t, s), (ok, h, kind))

res = {}
for c, n in CONDS.items():
    jobs = {}
    for (t, s), (ok, h, kind) in sel[c].items():
        if not ok:
            jobs.setdefault(h, []).append([root(h, kind, n), t, s])
    stages = []
    for h, js in jobs.items():
        cmd = f"{ENV[h]} >/dev/null 2>&1; python ~/tp_smolvla/tools/stage_wrap.py {FA} -"
        r = subprocess.run(SSH + [HOSTS[h][0], cmd], input=json.dumps(js), capture_output=True, text=True, timeout=900)
        stages += json.loads(r.stdout.strip().splitlines()[-1])
    per = {t: {k: 0 for k in STAGES} for t in TASKS}
    missing = [x for x in stages if x[2] is None]
    for t, s, st, _ in stages:
        if st:
            per[t][st] += 1
    tot = {k: sum(per[t][k] for t in TASKS) for k in STAGES}
    res[c] = {"episodes": len(sel[c]), "failures": sum(1 for v in sel[c].values() if not v[0]),
              "total": tot, "per_task": per, "missing": missing, "episodes_detail": stages}

kf = json.load(open(KF))
ktot = {k: 0 for k in STAGES}
for e in kf["episodes"]:
    ktot[e["stage"]] += 1
res["K"] = {"failures": len(kf["episodes"]), "total": ktot, "note": "경한 PC (환경 B), 경한 failure_analysis.json"}
res["baseline"] = {"failures": 218.7, "total": {"approach": 3.7, "grasp": 103.0, "transport": 29.0, "place": 76.3, "timeout": 6.7},
                   "note": "3회 평균, 환경 A"}
for c in CONDS:
    src = {}
    for (t, _), (_, h, kind) in sel[c].items():
        if t == "T9":
            src[f"{h}_{kind}"] = src.get(f"{h}_{kind}", 0) + 1
    res[c]["t9_source"] = src
    print(c, "successes", sum(1 for v in sel[c].values() if v[0]), "T9", src)
for k in ["W", "P", "K"]:
    print(k, res[k]["failures"], res[k]["total"], "missing", len(res[k].get("missing", [])))
if "--out" in sys.argv:
    json.dump(res, open(sys.argv[sys.argv.index("--out") + 1], "w"), ensure_ascii=False, indent=1)
