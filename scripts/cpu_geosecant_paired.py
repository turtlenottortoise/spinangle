"""Paired 10-seed confirmation: geodesic-secant (geo3, no LR) vs the free weight-norm run (Muon lr=0.3,
no retraction) and the best retracted constant angle (oracle-picked per cell at step 2000).
Same seeds => identical teachers, data streams and test sets, so per-seed differences are paired."""
import json, sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from cpu_geosecant import run

ROOT = Path(__file__).resolve().parent.parent
NS = 10
if __name__ == "__main__":
    cfgs = [("free", dict(lr=0.3)), ("geo3", dict())] + [("const", dict(lr=l)) for l in [0.003, 0.01]]
    jobs = [(k, c, s, m, p) for k, c in itertools.product(["sum", "invk2"], [1.0, 2.5]) for s in range(NS) for m, p in cfgs]
    with Pool(4) as pool:
        res = pool.map(run, jobs)
    out = {}
    for k, c in itertools.product(["sum", "invk2"], [1.0, 2.5]):
        get = lambda m, p: np.array([[r["snaps"][t] for t in (100, 250, 500, 2000)] for r in res
                                     if r["args"][0] == k and r["args"][1] == c and r["args"][3] == m and r["args"][4] == p])
        geo, free = get("geo3", {}), get("free", dict(lr=0.3))
        consts = {l: get("const", dict(lr=l)) for l in [0.003, 0.01]}
        lbest = min(consts, key=lambda l: consts[l][:, 3].mean()); cb = consts[lbest]
        row = {}
        for name, ref in [("free", free), (f"const{lbest}", cb)]:
            d = geo - ref
            row[name] = {f"@{t}": dict(mean_diff=float(d[:, i].mean()), se=float(d[:, i].std(ddof=1) / np.sqrt(NS)),
                                       geo_wins=int((d[:, i] < 0).sum()))
                         for i, t in enumerate((100, 250, 500, 2000))}
        row["means"] = {n: a.mean(0).round(5).tolist() for n, a in [("geo3", geo), ("free", free), (f"const{lbest}", cb)]}
        out[f"c={c} {k}"] = row
        print(f"c={c} {k}: means @100/250/500/2000  geo3={row['means']['geo3']} free={row['means']['free']} const{lbest}={row['means'][f'const{lbest}']}")
        for name in ["free", f"const{lbest}"]:
            print("   geo3 - " + name + ": " + "  ".join(f"{t} {v['mean_diff']:+.5f}±{v['se']:.5f} wins {v['geo_wins']}/{NS}" for t, v in row[name].items()))
    json.dump(out, open(ROOT / "results" / "cpu_geosecant_paired.json", "w"), indent=1)
