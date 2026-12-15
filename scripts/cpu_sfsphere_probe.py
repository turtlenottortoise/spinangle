"""Probe of an empty optimizer-map cell: Schedule-Free averaging on the sphere (SphereSF), on the same paired
seeds / models / checkpoints as cpu_lrfree_bench.py, so results merge with that benchmark."""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).parent))
from cpu_lrfree_bench import run, ROOT

CONFIGS = [("sf_sphere", dict(lr=l)) for l in (0.003, 0.01, 0.03, 0.1)]

if __name__ == "__main__":
    NS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(m, c, s, o, kw) for m in ("single", "mlp") for c in (1.0, 2.5) for s in range(NS) for o, kw in CONFIGS]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(run, jobs, chunksize=1)
    print(f"{len(jobs)} runs in {time.time()-t0:.0f}s")
    json.dump(res, open(ROOT / "results" / "cpu_sfsphere_probe_raw.json", "w"))
