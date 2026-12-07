#!/usr/bin/env python3
"""잔차 RL 학습 기록(train_episodes.jsonl)을 구간별로 요약한다. 그림은 --fig 를 주면 그린다 (파랑·회색만).

  python tools/rl_progress.py --runs T3=/data1/team12_smolvla/vla_lab_runs/rl_R_resid_T3 T10=... [--bin 5000] [--fig reports/assets/rl_progress.png]

구간마다: 창(손끝이 물체 10cm 안) 수, 그중 잔차가 켜진 창과 꺼진 창(기준만)의 들어 올림 비율.
학습 seed 의 기록이며 성공률 보고용이 아니다.
"""
import argparse
import json
from pathlib import Path


def load(folder):
    rows = [json.loads(x) for x in (Path(folder) / "train_episodes.jsonl").read_text().splitlines()]
    out = []
    for r in rows:
        for s in r["segments"]:
            out.append(dict(ws=r["window_steps"], on=s["on"], lifted=s["lifted"], end=s["end"], k=s["k"]))
    return rows, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="이름=폴더")
    ap.add_argument("--bin", type=int, default=5000)
    ap.add_argument("--fig")
    a = ap.parse_args()
    curves = {}
    for spec in a.runs:
        name, folder = spec.split("=", 1)
        rows, segs = load(folder)
        print(f"## {name}: 에피소드 {len(rows)}, 창 {len(segs)}, 창 안 step {rows[-1]['window_steps'] if rows else 0}, "
              f"경과 {rows[-1]['elapsed_min'] if rows else 0}분")
        print("| 창 안 step | 잔차 켬: 들어 올림 / 창 | 기준만: 들어 올림 / 창 |")
        print("| --- | --- | --- |")
        cur = []
        top = max((s["ws"] for s in segs), default=0)
        for lo in range(0, top + 1, a.bin):
            b = [s for s in segs if lo <= s["ws"] < lo + a.bin]
            on = [s["lifted"] for s in b if s["on"]]
            off = [s["lifted"] for s in b if not s["on"]]
            f = lambda v: f"{sum(v)}/{len(v)} ({100 * sum(v) / len(v):.0f}%)" if v else "-"
            print(f"| {lo:,}–{lo + a.bin:,} | {f(on)} | {f(off)} |")
            cur.append((lo + a.bin / 2, sum(on) / len(on) if on else None, sum(off) / len(off) if off else None))
        curves[name] = cur
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for fnt in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"):
            if any(fnt in x.name for x in font_manager.fontManager.ttflist):
                plt.rcParams["font.family"] = fnt
                break
        fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 3.6), squeeze=False)
        for ax, (name, cur) in zip(axes[0], curves.items()):
            for idx, lab, col in ((1, "잔차 켬", "#2f6fb5"), (2, "기준만", "#8c8c8c")):
                pts = [(c[0], c[idx] * 100) for c in cur if c[idx] is not None]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, label=lab)
                    for x, y in pts:
                        ax.text(x, y + 2, f"{y:.0f}", ha="center", fontsize=8, color=col)
            ax.set_title(f"{name}: 창 안에서 물체를 들어 올린 비율", fontsize=10)
            ax.set_xlabel("창 안 step (학습량)"); ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(a.fig, dpi=130)
        print("wrote", a.fig)


if __name__ == "__main__":
    main()
