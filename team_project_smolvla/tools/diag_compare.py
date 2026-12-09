#!/usr/bin/env python3
"""조건별 진단 지표를 나란히 놓는다 (tools/diag_baseline.py 의 --json 출력을 읽는다).

  python tools/diag_compare.py docs/run_logs/diag_<평가 폴더 이름>.json ...

지표: 물체별 첫 닫힘 순간의 손끝-물체 수평 거리 중앙값(cm), 첫 시도에서 들어 올린 비율, 첫 실패 뒤 다시 시도한 비율.
"""
import json, sys
import numpy as np

KEYS = ["T2:bowl", "T3:ketchup", "T10:alphabet_soup", "T10:tomato_sauce", "T7:bowl", "T9:bowl"]
print("| 평가 | " + " | ".join(f"{k} 닫힘 거리 cm / 첫 시도 들림" for k in KEYS) + " |")
print("| --- |" + " --- |" * len(KEYS))
for f in sys.argv[1:]:
    d = json.load(open(f)); cells = []
    for k in KEYS:
        rows = [r for r in d["B"].get(k, {}).get("rows", []) if r.get("dxy") is not None]
        if not rows:
            cells.append("-"); continue
        med = np.median([r["dxy"] for r in rows]) * 100
        lift = sum(bool(r["first_lifted"]) for r in rows)
        cells.append(f"{med:.1f} / {lift}/{len(rows)}")
    print(f"| {d['tag']} | " + " | ".join(cells) + " |")
