import sys, json, itertools; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from multiprocessing import Pool
import cpu_horizon_train as H
H.STEPS = 250
def run(a):
    r = H.train(a); v=None if r["snaps"] is None else np.mean(r["snaps"][250]["test"][:16])
    return (a, v, r.get("wnorm",[None])[-1] if r["snaps"] is not None else None)
if __name__ == "__main__":
    lrs={"adam":[1e-2,3e-2,1e-1,3e-1],"muon":[3e-2,1e-1,3e-1,1.0]}
    jobs=[(o,k,lr,1.0,s,ret) for o in ["adam","muon"] for k in ["sum","invk2"] for lr in lrs[o] for s in range(3) for ret in [False,True]]
    with Pool(4) as p: res=p.map(run,jobs)
    out={}
    for o,k,ret in itertools.product(["adam","muon"],["sum","invk2"],[False,True]):
        row={}
        for lr in lrs[o]:
            v=[(x,wn) for a,x,wn in res if a[:3]==(o,k,lr) and a[5]==ret]
            ok=all(x is not None and np.isfinite(x) for x,_ in v)
            row[str(lr)]=dict(mean=float(np.mean([x for x,_ in v])) if ok else None, final_wnorm=float(np.mean([wn for _,wn in v])) if ok else None)
        out[f"{o}+{k} retract={ret}"]=row
        print(f"{o}+{k:5s} retract={ret!s:5s}","  ".join(f"lr={l}: "+("DIV" if r['mean'] is None else f"{r['mean']:.4f} (|W|={r['final_wnorm']:.1f})") for l,r in row.items()))
    json.dump(out, open(str(Path(__file__).resolve().parent.parent / 'results' / 'cpu_horizon_retract.json'),'w'), indent=1)
