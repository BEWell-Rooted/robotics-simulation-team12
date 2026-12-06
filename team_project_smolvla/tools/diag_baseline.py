"""평가 폴더의 궤적 기록으로 실패를 진단한다 (분석 A~E). 시뮬레이터가 필요 없다.

  python tools/diag_baseline.py --eval /data1/team12_smolvla/vla_lab_runs/eval_smolvla_t1_t10 \
      --oracle /data1/team12_smolvla/datasets/vla_lab --fig reports/assets --tag baseline --json docs/run_logs/diag_baseline.json

입력: <eval>/<task>/episodes.json, episode_seed*.npz (trace: step 별 TCP·그리퍼 열림·물체 중심·관절, actions: 16차원),
      <eval>/failure_analysis.json (조교 도구의 단계 분류), <oracle>/<task>/oracle_raw/oracle_attempts.jsonl (오라클 최종 관절값).
A 단계 분포와 실패 사유 묶음 / B 파지 순간의 TCP-물체 거리 / C 닫힘 명령이 50 step 묶음의 몇 번째에서 나왔나
D 첫 파지 실패 뒤의 행동 / E 서랍·문 관절의 최종값과 성공 기준·오라클 최종값
그림 색은 파랑(성공)·회색(실패)·녹색(기준선·오라클)만 쓴다.
"""
import argparse, json, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--eval", type=Path, required=True)
p.add_argument("--oracle", type=Path)
p.add_argument("--fig", type=Path)
p.add_argument("--tag", default="baseline")
p.add_argument("--json", type=Path)
p.add_argument("--chunk", type=int, default=50, help="관측을 새로 받는 주기 (n_action_steps)")
a = p.parse_args()

TASKS = [f"T{i}" for i in range(1, 11)]
PICK = {"T1": ["bowl"], "T2": ["bowl"], "T3": ["ketchup"], "T8": ["middle_bowl"], "T10": ["alphabet_soup", "tomato_sauce"], "T7": ["bowl"], "T9": ["bowl"]}
JOINT = {  # task: (관절 이름, 성공 기준, 닫는 과제인가, 오라클 기록의 그룹)
    "T4": ("StorageFurniture136_Drawer001_joint", 0.5 * 0.2296, False),
    "T5": ("microjoint", 0.6 * np.pi / 2, False),
    "T7": ("StorageFurniture136_Drawer001_joint", 0.3 * 0.2296, False),
    "T9": ("StorageFurniture136_Drawer003_joint", 0.005 * 0.2296, True),
}
NEAR = 0.20      # 닫힘 명령을 "그 물체에 대한 파지 시도"로 보는 TCP-물체 거리 (m)
BLUE, GRAY, GREEN = "#2f6fb5", "#8c8c8c", "#2e8b57"

stage_of = {}
fa = json.load(open(a.eval / "failure_analysis.json"))
for e in fa["episodes"]:
    stage_of[(e["task"], e["seed"])] = (e["stage"], e["why"])


def load(task):
    eps = json.load(open(a.eval / task / "episodes.json"))
    out = []
    for e in eps:
        z = np.load(a.eval / task / f"episode_seed{e['seed']}.npz", allow_pickle=True)
        tr = [json.loads(x) for x in z["trace"]]
        marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
        out.append({"seed": e["seed"], "success": bool(e["success"]), "steps": e["steps"], "tr": tr, "act": z["actions"], "marks": marks,
                    "stage": stage_of.get((task, e["seed"]), ("success", ""))[0], "why": stage_of.get((task, e["seed"]), ("", ""))[1]})
    return out


def close_events(act):
    """(step, hand) 목록: 그리퍼 명령이 열기(>0.5)에서 닫기(<=0.5)로 바뀐 step. act[14]=오른손, act[15]=왼손."""
    ev = []
    for hand, idx in (("right", 14), ("left", 15)):
        o = act[:, idx] > 0.5
        for t in np.where(o[:-1] & ~o[1:])[0] + 1:
            ev.append((int(t), hand))
        if not o[0]:
            ev.append((0, hand))
    return sorted(ev)


def grasp_attempts(ep, obj):
    """obj 에 대한 파지 시도: 닫힘 명령 순간 그 손 TCP 가 물체 중심에서 NEAR 안에 있는 것."""
    out = []
    for t, hand in close_events(ep["act"]):
        if t >= len(ep["tr"]):
            continue
        r = ep["tr"][t]
        tcp = np.array(r[f"tcp_{hand}"]); o = np.array(r[obj])
        d3 = float(np.linalg.norm(tcp - o))
        if d3 <= NEAR:
            out.append({"t": t, "hand": hand, "dxy": float(np.linalg.norm(tcp[:2] - o[:2])), "dz": float(tcp[2] - o[2]), "d3": d3,
                        "vec_xy": (tcp[:2] - o[:2]).tolist()})
    return out


def lifted_after(ep, obj, t, win=60, th=0.03):
    z = np.array([r[obj][2] for r in ep["tr"]])
    return bool(z[t:t + win].max() - z[t] >= th) if t < len(z) else False


res = {"tag": a.tag, "eval": str(a.eval), "A": {}, "B": {}, "C": {}, "D": {}, "E": {}}
data = {t: load(t) for t in TASKS}

# ---------- A. 단계 분포와 실패 사유 묶음 ----------
print("## A. 실패 사유 묶음 (숫자를 뺀 문장 기준)")
for t in TASKS:
    c = Counter()
    for ep in data[t]:
        if not ep["success"]:
            c[(ep["stage"], re.sub(r"[-+]?\d+\.\d+|\d+", "#", ep["why"]))] += 1
    res["A"][t] = [{"stage": k[0], "why": k[1], "n": n} for k, n in c.most_common()]
    for (st, why), n in c.most_common():
        print(f"  {t} {n:3d}  [{st}] {why}")

# ---------- B·C. 파지 순간 ----------
print("\n## B. 첫 파지 시도(닫힘 명령) 순간의 TCP-물체 거리  /  C. 그 명령이 묶음의 몇 번째 step 인가")
print("| Task | 물체 | 구분 | n | 수평 거리 중앙값(cm) | 25~75% | 높이 차 중앙값(cm) | 묶음 안 위치 중앙값 | 묶음 시작 때 거리 중앙값(cm) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
B_rows = defaultdict(list)
for t, objs in PICK.items():
    for obj in objs:
        for ep in data[t]:
            at = grasp_attempts(ep, obj)
            if not at:
                B_rows[(t, obj)].append({"seed": ep["seed"], "success": ep["success"], "stage": ep["stage"], "attempts": 0})
                continue
            f = at[0]
            t0 = f["t"] - f["t"] % a.chunk
            r0 = ep["tr"][t0]
            d_start = float(np.linalg.norm(np.array(r0[f"tcp_{f['hand']}"]) - np.array(r0[obj])))
            first_ok = lifted_after(ep, obj, f["t"])
            B_rows[(t, obj)].append({"seed": ep["seed"], "success": ep["success"], "stage": ep["stage"], "attempts": len(at), "t": f["t"],
                                     "dxy": f["dxy"], "dz": f["dz"], "phase": f["t"] % a.chunk, "d_chunk_start": d_start, "first_lifted": first_ok,
                                     "vec_xy": f["vec_xy"], "attempt_ts": [x["t"] for x in at], "steps": ep["steps"]})
for (t, obj), rows in B_rows.items():
    have = [r for r in rows if r["attempts"]]
    groups = {"첫 시도에서 들림": [r for r in have if r["first_lifted"]], "첫 시도에서 안 들림": [r for r in have if not r["first_lifted"]]}
    res["B"][f"{t}:{obj}"] = {"no_attempt": len(rows) - len(have), "rows": rows}
    for g, rr in groups.items():
        if not rr:
            continue
        q = lambda k: np.percentile([r[k] for r in rr], [25, 50, 75])
        dxy, dz, ph, ds = q("dxy"), q("dz"), q("phase"), q("d_chunk_start")
        print(f"| {t} | {obj} | {g} | {len(rr)} | {dxy[1] * 100:.1f} | {dxy[0] * 100:.1f}~{dxy[2] * 100:.1f} | {dz[1] * 100:.1f} | {ph[1]:.0f} | {ds[1] * 100:.1f} |")
    print(f"| {t} | {obj} | 닫힘 명령 없음 | {len(rows) - len(have)} | | | | | |")

# C 요약: 묶음 안 위치를 앞(0~16)·중간(17~33)·뒤(34~49)로 나눠 첫 시도 성공률
print("\n## C. 닫힘 명령이 묶음의 앞·중간·뒤에서 나왔을 때 첫 시도에서 물체가 들린 비율 (모든 집기 task 합)")
allrows = [r for rows in B_rows.values() for r in rows if r["attempts"]]
third = a.chunk / 3
for name, lo, hi in (("앞 1/3", 0, third), ("중간 1/3", third, 2 * third), ("뒤 1/3", 2 * third, a.chunk)):
    rr = [r for r in allrows if lo <= r["phase"] < hi]
    ok = sum(r["first_lifted"] for r in rr)
    res["C"][name] = {"n": len(rr), "lifted": ok}
    print(f"  {name}: {ok}/{len(rr)} = {100 * ok / max(1, len(rr)):.0f}%")
near = [r for r in allrows if r["d_chunk_start"] <= 0.10]; far = [r for r in allrows if r["d_chunk_start"] > 0.10]
for name, rr in (("묶음 시작 때 TCP 가 물체에서 10cm 이내", near), ("10cm 밖", far)):
    ok = sum(r["first_lifted"] for r in rr)
    res["C"][name] = {"n": len(rr), "lifted": ok}
    print(f"  {name}: {ok}/{len(rr)} = {100 * ok / max(1, len(rr)):.0f}%")

# ---------- D. 첫 파지 실패 뒤의 행동 ----------
print("\n## D. 첫 파지 시도에서 물체가 안 들린 에피소드: 그 뒤의 행동")
print("| Task | 물체 | 첫 시도 실패 | 다시 닫음(재시도) | 그중 결국 성공 | 재시도 없음 | 실패 시점에 남은 step 비율(중앙값) | 재시도 없는 경우 손 이동(중앙값, cm) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for (t, obj), rows in B_rows.items():
    eps = {e["seed"]: e for e in data[t]}
    ff = [r for r in rows if r["attempts"] and not r["first_lifted"]]
    if not ff:
        continue
    retry = [r for r in ff if r["attempts"] >= 2]
    noretry = [r for r in ff if r["attempts"] < 2]
    hor = json.load(open(a.eval / t / "summary.json"))["horizon_steps"]
    remain = np.median([1 - r["t"] / hor for r in ff])
    travel = []
    for r in noretry:
        ep = eps[r["seed"]]
        hand = "left" if abs(ep["tr"][r["t"]]["tcp_left"][1] - ep["tr"][r["t"]][obj][1]) < abs(ep["tr"][r["t"]]["tcp_right"][1] - ep["tr"][r["t"]][obj][1]) else "right"
        P = np.array([x[f"tcp_{hand}"] for x in ep["tr"][r["t"]:]])
        travel.append(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0)
    res["D"][f"{t}:{obj}"] = {"first_fail": len(ff), "retry": len(retry), "retry_success": sum(r["success"] for r in retry), "no_retry": len(noretry),
                              "remain_frac_median": float(remain), "no_retry_travel_median_m": float(np.median(travel)) if travel else None}
    print(f"| {t} | {obj} | {len(ff)} | {len(retry)} | {sum(r['success'] for r in retry)} | {len(noretry)} | {remain:.2f} | {np.median(travel) * 100 if travel else float('nan'):.0f} |")

# ---------- E. 관절 조작 여유 ----------
print("\n## E. 서랍·문 관절: 최종값과 성공 기준, 오라클 최종값")
print("| Task | 관절 | 기준 | 오라클 최종값(중앙값, 최소~최대) | 성공 에피소드 최종값 중앙값 | 실패 에피소드 최종값 중앙값 | 실패 중 최대값이 기준을 넘은 적 있는 수 | 기준의 90% 이상까지 간 실패 |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for t, (joint, need, closing) in JOINT.items():
    fin = {True: [], False: []}; peak = {True: [], False: []}
    for ep in data[t]:
        q = np.array([r.get(joint, np.nan) for r in ep["tr"]])
        fin[ep["success"]].append(float(q[-1])); peak[ep["success"]].append(float(np.nanmin(q) if closing else np.nanmax(q)))
    orc = []
    if a.oracle and (a.oracle / t / "oracle_raw/oracle_attempts.jsonl").exists():
        for line in open(a.oracle / t / "oracle_raw/oracle_attempts.jsonl"):
            d = json.loads(line)
            if d.get("saved"):
                for g in d["final_state"]["joints"].values():
                    if joint in g:
                        orc.append(g[joint])
    crossed = sum((pk <= need) if closing else (pk >= need) for pk in peak[False])
    close90 = sum((f <= need * 1.1 + 1e-9) if closing else (f >= 0.9 * need) for f in fin[False])
    res["E"][t] = {"joint": joint, "need": need, "closing": closing, "oracle": orc, "final_success": fin[True], "final_fail": fin[False],
                   "peak_fail": peak[False], "fail_crossed": crossed, "fail_within_90pct": close90}
    med = lambda v: f"{np.median(v):.4f}" if v else "-"
    oo = f"{np.median(orc):.4f} ({min(orc):.4f}~{max(orc):.4f})" if orc else "-"
    print(f"| {t} | {joint.replace('StorageFurniture136_', '')} | {'<=' if closing else '>='} {need:.4f} | {oo} | {med(fin[True])} (n={len(fin[True])}) | {med(fin[False])} (n={len(fin[False])}) | {crossed} | {close90} |")

if a.json:
    json.dump(res, open(a.json, "w"), ensure_ascii=False)

# ---------- 그림 ----------
if a.fig:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"):
        if any(f in x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    plt.rcParams["axes.unicode_minus"] = False
    a.fig.mkdir(parents=True, exist_ok=True)

    # B: task 별 첫 닫힘 순간의 TCP 위치 (물체 중심 기준, 위에서 본 그림)
    keys = [k for k in B_rows if any(r["attempts"] for r in B_rows[k])]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for ax, k in zip(axes.ravel(), keys):
        rows = [r for r in B_rows[k] if r["attempts"]]
        for ok, col, lab in ((True, BLUE, "첫 시도에서 들림"), (False, GRAY, "안 들림")):
            v = np.array([r["vec_xy"] for r in rows if r["first_lifted"] == ok])
            if len(v):
                ax.scatter(v[:, 1] * 100, v[:, 0] * 100, s=22, c=col, label=f"{lab} ({len(v)})", alpha=0.85, edgecolors="none")
        ax.scatter([0], [0], marker="+", c=GREEN, s=120, label="물체 중심")
        ax.set_title(f"{k[0]} · {k[1]}"); ax.set_xlabel("좌우 차이 (cm)"); ax.set_ylabel("앞뒤 차이 (cm)")
        ax.set_aspect("equal", adjustable="datalim"); ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle("그리퍼를 닫으라는 첫 명령이 나온 순간, 손끝(TCP)이 물체 중심에서 어디에 있었나")
    fig.tight_layout(); fig.savefig(a.fig / f"diag_{a.tag}_B_grasp_offset.png", dpi=130); plt.close(fig)

    # C: 묶음 안 위치 히스토그램
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, a.chunk + 1, 5)
    okp = [r["phase"] for r in allrows if r["first_lifted"]]; ngp = [r["phase"] for r in allrows if not r["first_lifted"]]
    h1, _ = np.histogram(okp, bins); h2, _ = np.histogram(ngp, bins)
    ax.bar(bins[:-1] + 1.1, h1, width=1.9, color=BLUE, label=f"첫 시도에서 들림 ({len(okp)})")
    ax.bar(bins[:-1] + 3.1, h2, width=1.9, color=GRAY, label=f"안 들림 ({len(ngp)})")
    for x, v in list(zip(bins[:-1] + 1.1, h1)) + list(zip(bins[:-1] + 3.1, h2)):
        ax.text(x, v + 0.3, str(v), ha="center", fontsize=8)
    ax.set_xlabel(f"닫힘 명령이 나온 위치 ({a.chunk} step 묶음 안에서 몇 번째 step)"); ax.set_ylabel("에피소드 수"); ax.legend()
    ax.set_title("닫힘 명령은 마지막 관측에서 몇 step 뒤에 실행됐나")
    fig.tight_layout(); fig.savefig(a.fig / f"diag_{a.tag}_C_chunk_phase.png", dpi=130); plt.close(fig)

    # E: 관절 최종값
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (t, e) in zip(axes, res["E"].items()):
        allv = e["final_success"] + e["final_fail"] + e["oracle"] + [e["need"]]
        lo, hi = min(allv), max(allv); bins = np.linspace(lo, hi + 1e-9, 21)
        ax.hist([e["final_success"], e["final_fail"]], bins=bins, color=[BLUE, GRAY], stacked=True,
                label=[f"성공 ({len(e['final_success'])})", f"실패 ({len(e['final_fail'])})"])
        ax.axvline(e["need"], color=GREEN, lw=2, label=f"성공 기준 {e['need']:.4f}")
        if e["oracle"]:
            ax.axvline(float(np.median(e["oracle"])), color=GREEN, lw=2, ls="--", label=f"오라클 최종값 {np.median(e['oracle']):.4f}")
        ax.set_title(f"{t} · {e['joint'].replace('StorageFurniture136_', '')}"); ax.set_xlabel("에피소드가 끝났을 때 관절 값"); ax.legend(fontsize=8)
    fig.suptitle("서랍·문을 얼마나 움직이고 끝났나 (정책 평가 50회) — 성공 기준과 오라클 시범의 최종값")
    fig.tight_layout(); fig.savefig(a.fig / f"diag_{a.tag}_E_joint_margin.png", dpi=130); plt.close(fig)
    print(f"\nfigures → {a.fig}/diag_{a.tag}_*.png")
