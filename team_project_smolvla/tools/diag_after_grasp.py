"""첫 닫기에서 잡은 경우와 놓친 경우의 이후 행동 (잡고도 놓았다가 다시 닫음, 닫을 때 손-물체 거리). 사용: python3 tools/diag_after_grasp.py 이름=평가폴더,..."""
"""첫 닫힘에서 잡은 경우(다시 열 때까지 3cm 들림)와 놓친 경우의 이후 행동."""
import json, glob, sys, numpy as np
OBJ = {"T1": ["bowl"], "T2": ["bowl"], "T3": ["ketchup"], "T7": ["bowl"], "T8": ["middle_bowl"], "T9": ["bowl"], "T10": ["alphabet_soup", "tomato_sauce"]}
for name in sys.argv[1:]:
    label, runs = name.split("="); H=dict(n=0, early=0, regrip=0, gap=[], lift=[]); M=dict(n=0, d=[]); HD=[]
    for run in runs.split(","):
        for t, objs in OBJ.items():
            for f in sorted(glob.glob(f"{run}/{t}/episode_seed*.npz")):
                tr = [json.loads(s) for s in np.load(f, allow_pickle=True)["trace"]]
                for ob in objs:
                    P = np.array([s[ob] for s in tr]); best=None
                    for side in ("left","right"):
                        tcp=np.array([s[f"tcp_{side}"] for s in tr]); op=np.array([s[f"open_{side}"] for s in tr]); dist=np.linalg.norm(tcp-P,axis=1)
                        if best is None or dist.min()<best[0]: best=(dist.min(),tcp,op,dist)
                    _,tcp,op,dist=best
                    cl=[i for i in range(1,len(op)) if op[i]<0.9<=op[i-1] and dist[i]<0.15]
                    if not cl or cl[0]+45>=len(op): continue
                    c=cl[0]; ro=[i for i in range(c+1,len(op)) if op[i]>0.9]; e=ro[0] if ro else len(op)
                    rise=P[c:e,2].max()-P[c,2]
                    if rise>0.03:
                        H["n"]+=1; HD.append(dist[c]); H["gap"].append(e-c); H["lift"].append(rise)
                        # 들어 올린 물체를 놓은 뒤 물체 15cm 안에서 다시 닫음 = 잡았다가 놓고 다시 잡기
                        if len(cl)>1 and ro and cl[1]>e: H["regrip"]+=1
                        if e-c<60 and rise<0.08: H["early"]+=1
                    else:
                        M["n"]+=1; M["d"].append(dist[c])
    print(f"{label}: 잡음 {H['n']} | 잡은 뒤 다시 엶까지 step 중앙값 {np.median(H['gap']):.0f} | 잡고 8cm 못 들고 60 step 안에 놓음 {H['early']} ({100*H['early']/H['n']:.0f}%) | 잡았다가 놓고 다시 닫음 {H['regrip']} ({100*H['regrip']/H['n']:.0f}%) | 닫을 때 손-물체: 잡음 {100*np.median(HD):.1f}cm, 놓침 {100*np.median(M['d']):.1f}cm, 놓침 중 4.5~8cm 비율 {100*np.mean([(0.045<=x<=0.08) for x in M['d']]):.0f}%")
