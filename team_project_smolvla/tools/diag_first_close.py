"""첫 닫힘 손-물체 거리 중앙값 (조건별·task별). 사용: python3 tools/diag_first_close.py 이름=평가폴더,평가폴더 ..."""
import json, glob, sys, numpy as np
OBJ = {"T1": ["bowl"], "T2": ["bowl"], "T3": ["ketchup"], "T7": ["bowl"], "T8": ["middle_bowl"], "T9": ["bowl"], "T10": ["alphabet_soup", "tomato_sauce"]}
for name in sys.argv[1:]:
    label, runs = name.split("="); D=[]; Dt={}
    for run in runs.split(","):
        for t, objs in OBJ.items():
            for f in sorted(glob.glob(f"{run}/{t}/episode_seed*.npz")):
                tr = [json.loads(s) for s in np.load(f, allow_pickle=True)["trace"]]
                for ob in objs:
                    P = np.array([s[ob] for s in tr]); best=None
                    for side in ("left","right"):
                        tcp=np.array([s[f"tcp_{side}"] for s in tr]); op=np.array([s[f"open_{side}"] for s in tr]); dist=np.linalg.norm(tcp-P,axis=1)
                        if best is None or dist.min()<best[0]: best=(dist.min(),op,dist)
                    _,op,dist=best
                    cl=[i for i in range(1,len(op)) if op[i]<0.9<=op[i-1] and dist[i]<0.15]
                    if cl: D.append(dist[cl[0]]); Dt.setdefault(t,[]).append(dist[cl[0]])
    print(label, f"첫 닫힘 손-물체 중앙값 {100*np.median(D):.1f}cm |", " ".join(f"{t}:{100*np.median(v):.1f}" for t,v in Dt.items()))
