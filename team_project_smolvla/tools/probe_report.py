#!/usr/bin/env python3
"""탐침 평가를 베이스라인의 같은 seed 와 나란히 놓는다 (재학습 없는 진단용, 성공률 보고용이 아니다).

  python tools/probe_report.py --root /data1/team12_smolvla/vla_lab_runs \
      --base eval_smolvla_t1_t10 --probes reeval nas25 nas10 ckpt010000 ckpt020000 \
      --out docs/run_logs/probe_report.json

입력은 각 폴더의 <T>/episode_seed<seed>.npz (success, trace, actions, landmarks) 뿐이다.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

TASKS = ["T3", "T10", "T4", "T7"]
OBJ = {"T3": ["ketchup"], "T10": ["alphabet_soup", "tomato_sauce"]}
DRAWER = "StorageFurniture136_Drawer001_joint"
NEED = {"T4": 0.1148, "T7": 0.0689}
NEAR, LIFT, WIN = 0.20, 0.03, 60


def load(folder, task, seeds=None):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, task, "episode_seed*.npz"))):
        s = int(re.search(r"seed(\d+)", f).group(1))
        if seeds is not None and s not in seeds:
            continue
        z = np.load(f, allow_pickle=True)
        out[s] = dict(ok=bool(z["success"]), tr=[json.loads(x) for x in z["trace"]], act=z["actions"])
    return out


def first_close(ep, obj):
    tr, act = ep["tr"], ep["act"]
    best = None
    for hand, idx in (("right", 14), ("left", 15)):
        o = act[:, idx] > 0.5
        ev = [int(x) + 1 for x in np.where(o[:-1] & ~o[1:])[0]]
        ev = [x for x in ev if np.linalg.norm(np.array(tr[x][f"tcp_{hand}"]) - np.array(tr[x][obj])) <= NEAR]
        if ev and (best is None or ev[0] < best[0]):
            best = (ev[0], hand)
    if best is None:
        return None
    k, hand = best
    z = np.array([r[obj][2] for r in tr])
    p, o0, ok = np.array(tr[k][f"tcp_{hand}"]), np.array(tr[0][obj]), np.array(tr[k][obj])
    return dict(k=k, lifted=bool(z[k:k + WIN].max() - z[k] >= LIFT), dist=float(np.linalg.norm(p[:2] - ok[:2])),
                tcp=p[:2].tolist(), obj0=o0[:2].tolist())


def grasp_stats(eps, obj):
    rows = [r for r in (first_close(e, obj) for e in eps.values()) if r]
    if len(rows) < 3:
        return dict(n=len(rows))
    O, P = np.array([r["obj0"] for r in rows]), np.array([r["tcp"] for r in rows])
    slope = [float(np.polyfit(O[:, i], P[:, i], 1)[0]) for i in (0, 1)]
    res = (P - O) - (P - O).mean(0)
    return dict(n=len(rows), lifted=int(sum(r["lifted"] for r in rows)),
                dist_med_cm=float(np.median([r["dist"] for r in rows]) * 100),
                slope=slope, res_sd_cm=(res.std(0) * 100).tolist(),
                close_step_med=float(np.median([r["k"] for r in rows])))


def drawer_stats(eps, task):
    need, pk, fin, cat = NEED[task], [], [], dict(never=0, lost=0, open=0)
    for e in eps.values():
        q = np.array([r[DRAWER] for r in e["tr"]])
        pk.append(q.max()); fin.append(q[-1])
        if not e["ok"]:
            cat["never" if q.max() < need else ("lost" if q[-1] < need else "open")] += 1
    pk, fin = np.array(pk), np.array(fin)
    return dict(n=len(pk), peak_med_mm=float(np.median(pk) * 1000), final_med_mm=float(np.median(fin) * 1000),
                back_med_mm=float(np.median(pk - fin) * 1000), near5=int(((fin > need - 0.005) & (fin < need + 0.005)).sum()),
                fail_never_reached=cat["never"], fail_reached_then_lost=cat["lost"], fail_drawer_ok=cat["open"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--base", default="eval_smolvla_t1_t10")
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = {}
    base_all = {t: load(os.path.join(a.root, a.base), t) for t in TASKS}
    for name in ["baseline"] + a.probes:
        rep[name] = {}
        for t in TASKS:
            if name == "baseline":
                seeds = sorted(base_all[t])[:20]
                eps = {s: base_all[t][s] for s in seeds}
            else:
                eps = load(os.path.join(a.root, f"probe_{name}"), t)
            b = base_all[t]
            common = [s for s in eps if s in b]
            r = dict(n=len(eps), ok=sum(e["ok"] for e in eps.values()),
                     base_ok_same_seeds=sum(b[s]["ok"] for s in common),
                     flips=sum(b[s]["ok"] != eps[s]["ok"] for s in common),
                     gained=sum((not b[s]["ok"]) and eps[s]["ok"] for s in common),
                     lost=sum(b[s]["ok"] and (not eps[s]["ok"]) for s in common))
            if t in OBJ:
                r["grasp"] = {o: grasp_stats(eps, o) for o in OBJ[t]}
            else:
                r["drawer"] = drawer_stats(eps, t)
            rep[name][t] = r
        tot = rep[name]
        rep[name]["total"] = dict(n=sum(tot[t]["n"] for t in TASKS), ok=sum(tot[t]["ok"] for t in TASKS),
                                  base_ok_same_seeds=sum(tot[t]["base_ok_same_seeds"] for t in TASKS),
                                  flips=sum(tot[t]["flips"] for t in TASKS))
    # ---- 표 ----
    print("| 설정 | T3 | T10 | T4 | T7 | 합계 | 같은 seed 의 베이스라인 | 차이 | 바뀐 seed (얻음/잃음) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in rep.items():
        n = r["total"]["n"]
        d = (r["total"]["ok"] - r["total"]["base_ok_same_seeds"]) / max(n, 1) * 100
        g = sum(r[t]["gained"] for t in TASKS); l = sum(r[t]["lost"] for t in TASKS)
        print(f"| {name} | " + " | ".join(f"{r[t]['ok']}/{r[t]['n']}" for t in TASKS)
              + f" | {r['total']['ok']}/{n} | {r['total']['base_ok_same_seeds']}/{n} | {d:+.1f}%p | {r['total']['flips']} ({g}/{l}) |")
    print("\n| 설정 | 물체 | 첫 닫힘 수 | 첫 시도 들림 | 닫힘 순간 수평 거리 중앙값 | 기울기 (앞뒤, 좌우) | 남는 오차 표준편차 | 닫힘 step 중앙값 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in rep.items():
        for t in OBJ:
            for o, g in r[t]["grasp"].items():
                if g["n"] < 3:
                    print(f"| {name} | {t} {o} | {g['n']} | — | — | — | — | — |"); continue
                print(f"| {name} | {t} {o} | {g['n']} | {g['lifted']} | {g['dist_med_cm']:.1f}cm | {g['slope'][0]:.2f}, {g['slope'][1]:.2f} | "
                      f"{g['res_sd_cm'][0]:.1f} · {g['res_sd_cm'][1]:.1f}cm | {g['close_step_med']:.0f} |")
    print("\n| 설정 | task | 최대 중앙값 | 최종 중앙값 | 되돌아감 중앙값 | 기준 ±5mm 안 | 실패: 기준 못 넘김 / 넘겼다 잃음 / 서랍은 됨 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for name, r in rep.items():
        for t in ("T4", "T7"):
            d = r[t]["drawer"]
            print(f"| {name} | {t} | {d['peak_med_mm']:.1f}mm | {d['final_med_mm']:.1f}mm | {d['back_med_mm']:.1f}mm | {d['near5']}/{d['n']} | "
                  f"{d['fail_never_reached']} / {d['fail_reached_then_lost']} / {d['fail_drawer_ok']} |")
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
