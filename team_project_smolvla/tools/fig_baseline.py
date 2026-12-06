#!/usr/bin/env python3
"""베이스라인 그림 2장: task별 성공률(우리 vs 조교, 95% 구간)과 실패 단계 수. 파랑·녹색·회색만 쓴다.
  python tools/fig_baseline.py --json docs/run_logs/baseline_vs_ta.json --fig reports/assets
"""
import argparse, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
BLUE, GRAY, GREEN = "#2f6fb5", "#8c8c8c", "#2e8b57"
T = [f"T{i}" for i in range(1, 11)]


def wil(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h) * 100, (c + h) * 100


ap = argparse.ArgumentParser(); ap.add_argument("--json", required=True); ap.add_argument("--fig", required=True)
a = ap.parse_args(); d = json.load(open(a.json))
fig, ax = plt.subplots(figsize=(11, 4.2)); w = 0.38
for j, (key, col, lab) in enumerate((("ours", BLUE, "우리 (Spark 3대)"), ("ta", GRAY, "조교 (조교 PC)"))):
    k = [d["success"][t][key] for t in T]; x = [i + (j - 0.5) * w for i in range(10)]
    lo = [k[i] * 2 - wil(k[i], 50)[0] for i in range(10)]; hi = [wil(k[i], 50)[1] - k[i] * 2 for i in range(10)]
    ax.bar(x, [v * 2 for v in k], w, color=col, label=f"{lab} · 합계 {sum(k)}/500", yerr=[lo, hi], ecolor="#444444", capsize=2, error_kw=dict(lw=0.8))
    for xi, v, h in zip(x, k, hi):
        ax.text(xi, v * 2 + h + 1.5, str(v), ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(10)); ax.set_xticklabels(T); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("성공률 (%)")
ax.set_title("task별 성공률 — 막대 위 숫자는 50회 중 성공 수, 선은 95% 구간"); ax.legend(loc="upper right", fontsize=9, ncol=2); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(f"{a.fig}/baseline_success.png", dpi=130); plt.close(fig)

K = [("grasp", "파지", BLUE), ("place", "배치·조작", GREEN), ("transport", "운반", GRAY), ("approach", "접근", "#b9cfe8"), ("timeout", "시간 초과", "#cfcfcf")]
fig, ax = plt.subplots(figsize=(11, 4)); bottom = [0] * 10
for key, lab, col in K:
    v = [d["stages"][t][key]["ours"] for t in T]
    ax.bar(range(10), v, 0.6, bottom=bottom, color=col, label=f"{lab} {sum(v)}")
    for i, x in enumerate(v):
        if x >= 3: ax.text(i, bottom[i] + x / 2, str(x), ha="center", va="center", fontsize=8, color="white" if col in (BLUE, GREEN, GRAY) else "black")
    bottom = [b + x for b, x in zip(bottom, v)]
for i, b in enumerate(bottom): ax.text(i, b + 0.6, str(b), ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(10)); ax.set_xticklabels(T); ax.set_ylabel("실패 수 (50회 중)"); ax.set_ylim(0, 50)
ax.set_title("실패가 난 단계 (우리 평가 500회, 실패 224회)"); ax.legend(fontsize=9, ncol=5, loc="upper center"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(f"{a.fig}/baseline_stages.png", dpi=130); plt.close(fig)
print("saved")
