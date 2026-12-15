"""Critical baseline: is geo3's gain just 'anneal harder'? Compare (paired, 10 seeds) against a tuned
linear-decay-to-zero angle schedule (retracted, Nesterov Muon; peak picked per cell at step 2000 = oracle,
and it knows the horizon T=2000), and against free-run Muon with lr linearly decayed to zero."""
import json, sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from cpu_geosecant import run

ROOT = Path(__file__).resolve().parent.parent
NS = 10
if __name__ == "__main__":
    peaks = [0.01, 0.03, 0.1]
    cfgs = [("geo3", dict())] + [("ldz", dict(lr=l)) for l in peaks]
    jobs = [(k, c, s, m, p) for k, c in itertools.product(["sum", "invk2"], [1.0, 2.5]) for s in range(NS) for m, p in cfgs]
    with Pool(4) as pool:
        res = pool.map(run, jobs)
    out = {}
    for k, c in itertools.product(["sum", "invk2"], [1.0, 2.5]):
        get = lambda m, p: np.array([[r["snaps"][t] for t in (250, 500, 2000)] for r in res
                                     if r["args"][0] == k and r["args"][1] == c and r["args"][3] == m and r["args"][4] == p])
        geo = get("geo3", {})
        lz = {l: get("ldz", dict(lr=l)) for l in peaks}
        best = min(lz, key=lambda l: lz[l][:, 2].mean())
        d = geo[:, 2] - lz[best][:, 2]
        out[f"c={c} {k}"] = dict(geo3=geo.mean(0).tolist(), **{f"ldz{l}": lz[l].mean(0).tolist() for l in peaks},
                                 best_ldz=best, diff2000=float(d.mean()), se2000=float(d.std(ddof=1) / np.sqrt(NS)),
                                 geo_wins2000=int((d < 0).sum()))
        print(f"c={c} {k}: geo3 @250/500/2000={np.round(geo.mean(0),5)}  " +
              "  ".join(f"ldz{l}={np.round(lz[l].mean(0),5)}" for l in peaks) +
              f"\n   geo3 - best ldz({best}) @2000: {d.mean():+.5f}±{d.std(ddof=1)/np.sqrt(NS):.5f}, geo wins {(d<0).sum()}/{NS}")
    json.dump(out, open(ROOT / "results" / "cpu_geosecant_ldz.json", "w"), indent=1)
