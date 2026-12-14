"""놓친 뒤 회복 지표. 사용: python3 tools/diag_grasp_recover.py <45|reopen> 이름=평가폴더,... — 45 는 사전 등록 정의(닫고 45 step 안에 3cm 들림 = 잡음, 돌아옴 = 열 C: 닫고 30 step 뒤 손이 물체 5cm 안), reopen 은 다시 열 때까지 3cm 들림 = 잡음."""
import json, glob, sys, numpy as np
OBJ = {"T1": ["bowl"], "T2": ["bowl"], "T3": ["ketchup"], "T7": ["bowl"], "T8": ["middle_bowl"], "T9": ["bowl"],
       "T10": ["alphabet_soup", "tomato_sauce"]}
def stats(runs, W):
    S = dict(n=0, miss=0, retA=0, retB=0, retC=0, succ=0, rg=0)
    for run in runs:
        for t, objs in OBJ.items():
            eps = {e["seed"]: e for e in json.load(open(f"{run}/{t}/episodes.json"))}
            for f in sorted(glob.glob(f"{run}/{t}/episode_seed*.npz")):
                seed = int(f.split("seed")[-1].split(".")[0])
                d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]
                for ob in objs:
                    P = np.array([s[ob] for s in tr]); best = None
                    for side in ("left", "right"):
                        tcp = np.array([s[f"tcp_{side}"] for s in tr]); op = np.array([s[f"open_{side}"] for s in tr])
                        dist = np.linalg.norm(tcp - P, axis=1)
                        if best is None or dist.min() < best[0]: best = (dist.min(), tcp, op, dist)
                    _, tcp, op, dist = best
                    cl = [i for i in range(1, len(op)) if op[i] < 0.9 <= op[i-1] and dist[i] < 0.15]
                    if not cl or cl[0] + 45 >= len(op): continue
                    c = cl[0]
                    if W == "reopen":
                        ro = [i for i in range(c+1, len(op)) if op[i] > 0.9]; e = ro[0] if ro else len(op)
                        lifted = (P[c:e, 2].max() - P[c, 2]) > 0.03
                    else:
                        lifted = (P[c:c+W, 2].max() - P[c, 2]) > 0.03
                    S["n"] += 1
                    if lifted: continue
                    S["miss"] += 1
                    ro = [i for i in range(c+1, len(op)) if op[i] > 0.9]
                    if ro and dist[ro[0]:].min() < 0.05: S["retA"] += 1          # 다시 연 뒤 5cm 안
                    far = [i for i in range(c+1, len(op)) if dist[i] > 0.10]
                    if far and dist[far[0]:].min() < 0.05: S["retB"] += 1      # 10cm 멀어졌다가 5cm 안
                    if dist[c+30:].min() < 0.05: S["retC"] += 1                 # 닫고 30 step 뒤 5cm 안
                    if len(cl) > 1: S["rg"] += 1
                    if eps[seed]["success"]: S["succ"] += 1
    return S
W = sys.argv[1]; W = W if W == "reopen" else int(W)
for name in sys.argv[2:]:
    label, runs = name.split("=")
    S = stats(runs.split(","), W); m = S["miss"]
    print(f"[{W}] {label}: 닫힘 {S['n']} 놓침 {m} ({100*m/S['n']:.0f}%) | 돌아옴 A {100*S['retA']/m:.0f}% B {100*S['retB']/m:.0f}% ({S['retB']}) C {100*S['retC']/m:.0f}% | 다시 닫음 {100*S["rg"]/m:.0f}% | 결국 성공 {S['succ']} ({100*S['succ']/m:.0f}%)")
