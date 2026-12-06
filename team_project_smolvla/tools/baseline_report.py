"""베이스라인 판정용 표를 만든다: 우리(Spark) 결과와 조교(x86) 결과를 나란히 놓는다.

  python3 tools/baseline_report.py --eval /data1/team12_smolvla/vla_lab_runs/eval_smolvla_t1_t10 \
      --ta-fail ~/lightwheel_rby1_transfer/vla_lab/reports/failure_analysis.json \
      --ta-eval ~/lightwheel_rby1_transfer/vla_lab/reports/eval_results.json
"""
import argparse, json, statistics as st
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--eval", type=Path, required=True)
p.add_argument("--ta-fail", type=Path, required=True)
p.add_argument("--ta-eval", type=Path, required=True)
p.add_argument("--out", type=Path)
a = p.parse_args()
TASKS = [f"T{i}" for i in range(1, 11)]
STAGES = ["approach", "grasp", "transport", "place", "timeout"]

ours = json.load(open(a.eval.expanduser() / "failure_analysis.json"))
ta = json.load(open(a.ta_fail.expanduser()))
ot = {r["task"]: r for r in ours["table"]}; tt = {r["task"]: r for r in ta["table"]}
of = {t: {e["seed"] for e in ours["episodes"] if e["task"] == t} for t in TASKS}
tf = {t: {e["seed"] for e in ta["episodes"] if e["task"] == t} for t in TASKS}
res = {"success": {}, "stages": {}, "overlap": {}}
print("| Task | 우리 성공 | 조교 성공 | 차이 | 우리 실패 seed | 조교 실패 seed | 겹침 |")
print("| --- | --- | --- | --- | --- | --- | --- |")
so = sc = 0
rates_o, rates_t = [], []
for t in TASKS:
    o = 50 - ot[t]["failures"]; c = 50 - tt[t]["failures"]
    so += o; sc += c; rates_o.append(o / 50 * 100); rates_t.append(c / 50 * 100)
    inter = len(of[t] & tf[t])
    res["success"][t] = {"ours": o, "ta": c}; res["overlap"][t] = {"ours": len(of[t]), "ta": len(tf[t]), "both": inter}
    print(f"| {t} | {o}/50 | {c}/50 | {o - c:+d} | {len(of[t])} | {len(tf[t])} | {inter} |")
print(f"| 합계 | {so}/500 | {sc}/500 | {so - sc:+d} | {sum(len(v) for v in of.values())} | {sum(len(v) for v in tf.values())} | {sum(len(of[t] & tf[t]) for t in TASKS)} |")
print(f"\n10개 task 평균 ± task 간 표준편차(n-1): 우리 {st.mean(rates_o):.1f} ± {st.stdev(rates_o):.1f} %, 조교 {st.mean(rates_t):.1f} ± {st.stdev(rates_t):.1f} %")
print(f"재현 판정 범위 255~317: 우리 합계 {so} → {'범위 안' if 255 <= so <= 317 else '범위 밖'}")
res["total"] = {"ours": so, "ta": sc, "mean_ours": st.mean(rates_o), "sd_ours": st.stdev(rates_o), "mean_ta": st.mean(rates_t), "sd_ta": st.stdev(rates_t)}
print("\n| Task | 실패(우리/조교) | 접근 | 파지 | 운반 | 배치·조작 | 시간 초과 |")
print("| --- | --- | --- | --- | --- | --- | --- |")
tot_o = dict.fromkeys(STAGES, 0); tot_t = dict.fromkeys(STAGES, 0)
for t in TASKS:
    cells = []
    for s in STAGES:
        tot_o[s] += ot[t][s]; tot_t[s] += tt[t][s]; cells.append(f"{ot[t][s]} / {tt[t][s]}")
    res["stages"][t] = {s: {"ours": ot[t][s], "ta": tt[t][s]} for s in STAGES}
    print(f"| {t} | {ot[t]['failures']} / {tt[t]['failures']} | " + " | ".join(cells) + " |")
print(f"| 합계 | {sum(tot_o.values())} / {sum(tot_t.values())} | " + " | ".join(f"{tot_o[s]} / {tot_t[s]}" for s in STAGES) + " |")
res["stages"]["total"] = {s: {"ours": tot_o[s], "ta": tot_t[s]} for s in STAGES}
if a.out:
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
