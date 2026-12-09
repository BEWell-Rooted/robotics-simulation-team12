#!/usr/bin/env python3
"""결과 보고서 그림 4장. 입력은 평가 폴더(results.json, failure_analysis.json, T4 궤적)와 잔차 RL 기록.
색은 파랑·녹색·회색만 쓰고, 값 라벨을 붙여 색만으로 구분하지 않는다.

  python tools/fig_results.py --runs /data1/team12_smolvla/vla_lab_runs --fig reports/assets

  results_success.png  task별 성공 수 (조건별 3회 평균, 선은 3회 최소~최대)
  results_t4_drawer.png  T4 서랍 관절 최종값 분포 (조건별 150회)
  results_stages.png   실패 단계별 수 (조건별 3회 평균)
  results_rl.png       잔차 RL: 학습 seed check 와 학습 곡선
"""
import argparse, glob, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
BLUE, GRAY, GREEN, INK = "#2f6fb5", "#8c8c8c", "#2e8b57", "#1f2328"
T = [f"T{i}" for i in range(1, 11)]
COND = [  # 이름, 평가 폴더 3개, 색
    ("기준", ["eval_smolvla_t1_t10", "eval_smolvla_t1_t10_r2", "eval_smolvla_t1_t10_r3"], GRAY),
    ("A 서랍 여유", ["eval_exp_A_t4pull018", "eval_exp_A_t4pull018_r2", "eval_exp_A_t4pull018_r3"], BLUE),
    ("R′ 고정 보정 시범", ["eval_exp_R_scripted", "eval_exp_R_scripted_r2", "eval_exp_R_scripted_r3"], GREEN),
]
J4, NEED4 = "StorageFurniture136_Drawer001_joint", 0.5 * 0.2296 * 1000

ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=Path, required=True); ap.add_argument("--fig", type=Path, required=True)
a = ap.parse_args()


def succ(d):
    return {x["task"]: x["successes"] for x in json.load(open(a.runs / d / "results.json"))["tasks"]}


def stages(d):
    return {x["task"]: x for x in json.load(open(a.runs / d / "failure_analysis.json"))["table"]}


# 1. 성공 수
fig, ax = plt.subplots(figsize=(11.5, 4.4)); w = 0.27
for j, (name, ds, col) in enumerate(COND):
    v = np.array([[succ(d)[t] for t in T] for d in ds])
    m, lo, hi = v.mean(0), v.min(0), v.max(0); x = np.arange(10) + (j - 1) * w
    ax.bar(x, m, w * 0.92, color=col, label=f"{name} · 합계 {v.sum(1).mean():.1f} ± {v.sum(1).std(ddof=1):.1f}", zorder=2)
    ax.vlines(x, lo, hi, color=INK, lw=0.9, zorder=3)
    for xi, mi, h in zip(x, m, hi):
        ax.text(xi, h + 0.8, f"{mi:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(range(10)); ax.set_xticklabels(T); ax.set_ylim(0, 60); ax.set_yticks(range(0, 51, 10)); ax.set_ylabel("성공 수 (50회 중)")
ax.set_title("task별 성공 수 — 막대는 평가 3회 평균, 선은 3회 최소~최대, 숫자는 평균", fontsize=11)
ax.legend(loc="upper left", fontsize=9, ncol=3, frameon=False); ax.grid(axis="y", alpha=0.3, zorder=0)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(a.fig / "results_success.png", dpi=130); plt.close(fig)

# 2. T4 서랍 최종값
fig, ax = plt.subplots(figsize=(11.5, 3.6)); bins = np.arange(60, 200, 4)
for j, (name, ds, col) in enumerate(COND):
    fin = []
    for d in ds:
        for f in sorted(glob.glob(str(a.runs / d / "T4" / "episode_seed*.npz"))):
            z = np.load(f, allow_pickle=True); tr = [json.loads(x) for x in z["trace"]]
            fin.append(tr[-1].get(J4, np.nan) * 1000)
    fin = np.array(fin)
    ax.hist(fin, bins=bins, color=col, alpha=0.75, label=f"{name} · 중앙값 {np.median(fin):.1f}mm · 성공 기준 ±5mm 안 {int((abs(fin - NEED4) <= 5).sum())}/{len(fin)}",
            histtype="stepfilled", edgecolor="white", lw=0.6)
ax.axvline(NEED4, color=INK, ls="--", lw=1.2); ax.text(NEED4 - 1, ax.get_ylim()[1] * 0.92, f"성공 기준 {NEED4:.1f}mm", fontsize=9, color=INK, ha="right")
ax.axvline(129, color=INK, ls=":", lw=1); ax.text(130, ax.get_ylim()[1] * 0.6, "기준 시범 끝 129mm", fontsize=9, color=INK)
ax.set_xlabel("T4 서랍 관절 최종값 (mm, 3회 × 50 = 150회)"); ax.set_ylabel("에피소드 수")
ax.set_title("T4 서랍을 얼마나 열고 끝났나", fontsize=11); ax.legend(fontsize=8.5, loc="upper right", frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(a.fig / "results_t4_drawer.png", dpi=130); plt.close(fig)

# 3. 실패 단계
K = [("approach", "접근"), ("grasp", "파지"), ("transport", "운반"), ("place", "배치·조작"), ("timeout", "시간 초과")]
fig, ax = plt.subplots(figsize=(11.5, 3.8)); w = 0.27
for j, (name, ds, col) in enumerate(COND):
    v = np.array([[sum(st[t][k] for t in T) for k, _ in K] for st in (stages(d) for d in ds)])
    m = v.mean(0); x = np.arange(len(K)) + (j - 1) * w
    ax.bar(x, m, w * 0.92, color=col, label=f"{name} · 실패 {v.sum(1).mean():.1f}", zorder=2)
    for xi, mi in zip(x, m):
        ax.text(xi, mi + 1.5, f"{mi:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xticks(range(len(K))); ax.set_xticklabels([l for _, l in K]); ax.set_ylabel("실패 수 (500회 중, 3회 평균)")
ax.set_title("실패가 난 단계 — 10개 task 합", fontsize=11); ax.legend(fontsize=9, frameon=False); ax.grid(axis="y", alpha=0.3, zorder=0)
ax.set_ylim(0, 165)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(a.fig / "results_stages.png", dpi=130); plt.close(fig)

# 4. 잔차 RL
def chk(d, tag):
    return json.load(open(a.runs / d / f"{tag}_summary.json"))["successes"]


rows = {
    "T3": [("기준만", chk("check_R_resid_T3", "check_base"), GRAY), ("고정 xy 보정", chk("check_R_resid_T3", "check_scripted_xy"), GREEN),
           ("RL v2", chk("check_R_resid_T3", "check_resid"), BLUE), ("RL v3 BC 시작점", chk("check_R_resid_T3_v3bc", "check_resid"), BLUE),
           ("RL v3", chk("check_R_resid_T3_v3", "check_resid"), BLUE)],
    "T10": [("기준만", chk("check_R_resid_T10", "check_base"), GRAY), ("고정 xy 보정", chk("check_R_resid_T10", "check_scripted_xy"), GREEN),
            ("RL v2", chk("check_R_resid_T10_actor", "check_resid"), BLUE)],
}


def curve(d, bin_=5000):
    segs = []
    for line in (a.runs / d / "train_episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        segs += [(r["window_steps"], s["on"], s["lifted"]) for s in r["segments"]]
    out = []
    for lo in range(0, max(s[0] for s in segs), bin_):
        b = [s for s in segs if lo <= s[0] < lo + bin_ and s[1]]
        if len(b) >= 20:
            out.append((lo + bin_ / 2, 100 * sum(s[2] for s in b) / len(b)))
    return out


fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
ax = axes[0]; x0 = 0; ticks = []
for task, items in rows.items():
    for lab, v, col in items:
        ax.bar(x0, v, 0.75, color=col, hatch="//" if "BC" in lab else None, edgecolor="white", zorder=2)
        ax.text(x0, v + 0.8, str(v), ha="center", fontsize=9, color=INK); ticks.append((x0, f"{task}\n{lab}")); x0 += 1
    x0 += 0.6
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], fontsize=7.5)
ax.set_ylabel("성공 수 (학습 seed 5000~5049, 50회)"); ax.set_ylim(0, 52)
ax.set_title("진행 판단 check — 기준만 +10 이상이어야 진행", fontsize=10.5); ax.grid(axis="y", alpha=0.3, zorder=0)
ax = axes[1]
for name, d, style in (("T3 RL v2", "rl_R_resid_T3", "o--"), ("T3 RL v3", "rl_R_resid_T3_v3", "s-"), ("T10 RL v2", "rl_R_resid_T10", "^-")):
    c = curve(d)
    ax.plot([p[0] for p in c], [p[1] for p in c], style, color=BLUE if "T3" in name else GREEN, lw=2, ms=6, label=name)
    ax.text(c[-1][0] + 800, c[-1][1], f"{name} {c[-1][1]:.0f}%", fontsize=8.5, va="center", color=INK)
ax.set_xlabel("창 안 step (학습량)"); ax.set_ylabel("RL 이 켜진 창에서 들어 올린 비율 (%)"); ax.set_ylim(0, 100); ax.set_xlim(0, 72000)
ax.set_title("학습 중 들어 올림 비율 (탐색 잡음 포함, 5,000 step 구간)", fontsize=10.5); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, frameon=False, loc="upper left")
for axx in axes:
    for s in ("top", "right"): axx.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(a.fig / "results_rl.png", dpi=130); plt.close(fig)
print("saved 4 figures")
