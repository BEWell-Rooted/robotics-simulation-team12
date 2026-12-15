"""원본 failure_analysis.py 의 classify() 로 지정한 실패 에피소드만 단계 판정한다 (결과 폴더에 아무것도 쓰지 않음).

    python stage_wrap.py <failure_analysis.py 경로> '<[[eval 폴더, task, seed], ...] JSON>'   (또는 - 로 stdin)
stdout: [[task, seed, stage, why], ...]
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("fa", sys.argv[1])
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)
out = []
for d, task, seed in json.loads(sys.stdin.read() if sys.argv[2] == "-" else sys.argv[2]):
    p = Path(d).expanduser() / task / f"episode_seed{seed}.npz"
    if not p.exists():
        out.append([task, seed, None, f"missing {p}"])
        continue
    z = np.load(p)
    tr = [json.loads(x) for x in z["trace"]]
    marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
    stage, why = fa.classify(task, tr, marks) if tr else ("approach", "no steps")
    out.append([task, seed, stage, why])
print(json.dumps(out))
