import sys, json, itertools; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from multiprocessing import Pool
import cpu_horizon_train as H
H.STEPS = 250
def run(a):
    r = H.train(a); return (a, None if r["snaps"] is None else np.mean(r["snaps"][250]["test"][:16]))
if __name__ == "__main__":
    lrs={"adam":[1e-2,3e-2,1e-1,3e-1],"muon":[3e-2,1e-1,3e-1,1.0]}
    jobs=[(o,k,lr,c,s) for o in ["adam","muon"] for k in ["sum","one","invk2"] for lr in lrs[o] for c in [1.0,2.5] for s in range(5)]
    with Pool(4) as p: res=p.map(run,jobs)
    out={}
    for o,k,c in itertools.product(["adam","muon"],["sum","one","invk2"],[1.0,2.5]):
        row={}
        for lr in lrs[o]:
            v=[x for a,x in res if a[:4]==(o,k,lr,c)]
            row[lr]= None if any(x is None or not np.isfinite(x) for x in v) else (float(np.mean(v)), float(np.std(v,ddof=1)/np.sqrt(5)))
        out[f"c={c} {o}+{k}"]=row
        print(f"c={c} {o}+{k:6s}", "  ".join(f"lr={lr:g}: "+("DIVERGED" if r is None else f"{r[0]:.4f}±{r[1]:.4f}") for lr,r in row.items()))
    json.dump({k:{str(l):v for l,v in r.items()} for k,r in out.items()}, open(str(Path(__file__).resolve().parent.parent / 'results' / 'cpu_horizon_speed250.json'),'w'), indent=1)
