"""Why does geo fail on the 3-layer MLP? Test (a) step multiplier kappa (greedy short-horizon bias) and
(b) smaller curvature probe (finite-difference overestimate). Same paired seeds as cpu_lrfree_bench."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from cpu_lrfree_bench import run, ROOT

CFG = [dict(probe=p, mult=k) for p in (1e-2, 1e-3) for k in (1.0, 4.0, 16.0)]
if len(sys.argv) > 1 and sys.argv[1] == "beta":  # momentum test: greedy secant x momentum direction
    CFG = [dict(beta=b) for b in (0.0, 0.5, 0.9)]
if __name__ == "__main__":
    jobs = [(m, c, s, "geo", kw) for m in ("mlp", "single") for c in (1.0, 2.5) for s in range(4) for kw in CFG]
    with Pool(4) as pool:
        res = pool.map(run, jobs, chunksize=1)
    json.dump(res, open(ROOT / "results" / f"cpu_geo_diag_{sys.argv[1] if len(sys.argv) > 1 else 'mult'}_raw.json", "w"))
    from collections import defaultdict
    agg = defaultdict(list)
    for r in res:
        m, c, s, o, kw = r["job"]
        agg[(m, c) + tuple(sorted(kw.items()))].append([r["snaps"][k] for k in sorted(r["snaps"], key=int)])
    print("model c config | geo-mean loss at 100/250/500/1000/2000")
    for k, v in sorted(agg.items()):
        print(k, " ".join(f"{x:.2e}" for x in np.exp(np.nanmean(np.log(np.array(v)), 0))))
