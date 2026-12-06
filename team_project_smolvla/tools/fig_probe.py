#!/usr/bin/env python3
"""탐침 그림 2장 (진단용, 성공률 보고용이 아니다). 파랑·녹색·회색만 쓴다.

  python tools/fig_probe.py --root /data1/team12_smolvla/vla_lab_runs --json docs/run_logs/probe_report.json --fig reports/assets

- probe_success.png : task별 성공 수 (20회 중), 회색 띠 = 같은 설정을 두 번 돌렸을 때의 범위
- probe_drawer.png  : 서랍이 열린 거리 (T4 최종값, T7 최대값) 의 에피소드별 점
"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
BLUE, GRAY, GREEN = "#2f6fb5", "#8c8c8c", "#2e8b57"
SET = [("baseline", "기준\n(본 평가)", GRAY), ("reeval", "기준\n(다시)", GRAY), ("nas25", "재관측\n25 step", BLUE), ("nas10", "재관측\n10 step", BLUE),
       ("ckpt010000", "학습\n10,000", GREEN), ("ckpt020000", "학습\n20,000", GREEN)]
TASKS = [("T3", "T3 케첩 담기"), ("T10", "T10 캔 두 개 담기"), ("T4", "T4 서랍 열기"), ("T7", "T7 서랍 열고 그릇 넣기")]
DRAWER = "StorageFurniture136_Drawer001_joint"

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--json", required=True); ap.add_argument("--fig", required=True)
a = ap.parse_args(); rep = json.load(open(a.json))

fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.7), sharey=True)
for ax, (t, title) in zip(axes, TASKS):
    v = [rep[n][t]["ok"] for n, _, _ in SET]
    lo, hi = sorted(v[:2])
    ax.axhspan(lo - 0.15, hi + 0.15, color="#dddddd", zorder=0)
    ax.bar(range(6), v, 0.7, color=[c for _, _, c in SET], zorder=2)
    for i, x in enumerate(v):
        ax.text(i, x + 0.3, str(x), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(6)); ax.set_xticklabels([l for _, l, _ in SET], fontsize=7.5)
    ax.set_title(title, fontsize=10); ax.set_ylim(0, 14); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("성공 수 (20회 중)")
fig.suptitle("탐침: 설정별 성공 수 — 회색 띠는 같은 설정을 두 번 돌렸을 때의 범위", fontsize=11)
fig.tight_layout(); fig.savefig(f"{a.fig}/probe_success.png", dpi=130); plt.close(fig)


def series(name, task, fn):
    folder = os.path.join(a.root, "eval_smolvla_t1_t10" if name == "baseline" else f"probe_{name}", task)
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "episode_seed*.npz")), key=lambda p: int(re.search(r"seed(\d+)", p).group(1)))[:20]:
        z = np.load(f, allow_pickle=True)
        q = np.array([json.loads(x)[DRAWER] for x in z["trace"]]) * 1000
        out.append((fn(q), bool(z["success"])))
    return out


fig, axes = plt.subplots(1, 2, figsize=(13, 4))
rng = np.random.default_rng(0)
for ax, task, fn, need, lab, extra in ((axes[0], "T4", lambda q: q[-1], 114.8, "T4 서랍 최종값 (mm)", [(129.0, "시범 최종값 129")]),
                                       (axes[1], "T7", lambda q: q.max(), 68.9, "T7 서랍 최대값 (mm)", [(192.8, "시범 최종값 193")])):
    for i, (n, l, c) in enumerate(SET):
        d = series(n, task, fn)
        x = i + rng.uniform(-0.22, 0.22, len(d))
        ax.scatter([x[j] for j in range(len(d)) if d[j][1]], [v for v, ok in d if ok], s=26, color=c, zorder=3)
        ax.scatter([x[j] for j in range(len(d)) if not d[j][1]], [v for v, ok in d if not ok], s=26, facecolors="none", edgecolors=c, zorder=3)
    ax.axhline(need, color="#444444", lw=1.2, ls="--"); ax.text(-0.55, need, f"성공 기준 {need:g}", va="bottom", ha="left", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
    for y, s in extra:
        ax.axhline(y, color=GREEN, lw=1, ls=":"); ax.text(-0.55, y, s, va="bottom", ha="left", fontsize=8.5, color=GREEN, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
    ax.set_xticks(range(6)); ax.set_xticklabels([l for _, l, _ in SET], fontsize=8); ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.3)
    ax.set_title(lab.split(" (")[0] + " — 채운 점은 성공, 빈 점은 실패 (설정마다 20회)", fontsize=10)
axes[0].set_ylim(28, 145)
for ax in axes:
    ax.set_xlim(-0.6, 5.5)
fig.tight_layout(); fig.savefig(f"{a.fig}/probe_drawer.png", dpi=130); plt.close(fig)
print("wrote probe_success.png, probe_drawer.png")
