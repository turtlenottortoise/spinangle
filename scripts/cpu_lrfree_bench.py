"""Benchmark: geodesic-secant (LR-free) vs Prodigy (LR-free), Schedule-Free AdamW/Muon (tuned gamma),
retracted Muon + linear decay to zero (tuned peak, knows T), free Muon, Adam (tuned lr).
Models: single-matrix and 3-layer normalized MLP world models (weight-tied rollout), regimes c=1, 2.5.
Paired seeds (identical teachers, data streams, test sets across methods).
Anytime score = mean over checkpoints {100,250,500,1000,2000} of log(test loss)."""
import json, sys, time, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from opt_bench_lib import *

ROOT = Path(__file__).resolve().parent.parent
D, H, B, T = 16, 48, 64, 2000
CK = (100, 250, 500, 1000, 2000)
GRAD_EVALS = {}  # counted per run


def run(job):
    mname, c, seed, oname, kw = job
    K = 16 if mname == "single" else 8
    model = Single(D) if mname == "single" else MLP(D, H)
    rng = np.random.default_rng(1000 + seed)
    A, cc = make_teacher(D, c, 0.3, rng)
    P = model.init(rng)
    Ytest = normalize(rng.standard_normal((1024, D))); Ytest_s = teacher_rollout(A, cc, Ytest, K)
    if oname in ("geo", "muon_ldz"):  # retracted methods start on the sphere of their init radius (no-op)
        pass
    opt = OPTS[oname](P, T, **kw)
    data_rng = np.random.default_rng(5000 + seed)
    snaps = {}; nge = [0.0]
    for t in range(T + 1):
        if t in CK:
            L, _ = rollout_loss_grad(model, opt.eval_params(P), Ytest, Ytest_s, K, need_grad=False)
            snaps[t] = float(L.mean()) if np.all(np.isfinite(L)) else float("nan")
        if t == T:
            break
        Y0 = normalize(data_rng.standard_normal((B, D))); Ys = teacher_rollout(A, cc, Y0, K)

        def gfun(PP, half):
            sl = slice(None) if half is None else (slice(0, B // 2) if half == "A" else slice(B // 2, None))
            nge[0] += 1.0 if half is None else 0.5
            _, G = rollout_loss_grad(model, PP, Y0[sl], Ys[:, sl], K)
            return G
        P = opt.step(P, gfun, t)
        if not all(np.all(np.isfinite(W)) for W in P):
            snaps.update({tt: float("nan") for tt in CK if tt > t}); break
    return dict(job=[mname, c, seed, oname, kw], snaps=snaps, grad_evals_per_step=nge[0] / T)


CONFIGS = ([("geo", {})] + [("prodigy", {}), ("prodigy", dict(decay=True))]
           + [("sf", dict(base="adam", lr=l)) for l in (1e-3, 3e-3, 1e-2, 3e-2)]
           + [("sf", dict(base="muon", lr=l)) for l in (0.003, 0.01, 0.03, 0.1)]
           + [("muon_ldz", dict(lr=l)) for l in (0.01, 0.03, 0.1)]
           + [("muon_free", dict(lr=l)) for l in (0.1, 0.3)]
           + [("adam", dict(lr=l)) for l in (1e-3, 3e-3, 1e-2)])


def family(o, kw):
    if o == "sf":
        return "sf_" + kw["base"]
    if o == "prodigy":
        return "prodigy_ldz" if kw.get("decay") else "prodigy"
    return o


if __name__ == "__main__":
    NS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = [(m, c, s, o, kw) for m in ("single", "mlp") for c in (1.0, 2.5) for s in range(NS) for o, kw in CONFIGS]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(run, jobs, chunksize=1)
    print(f"{len(jobs)} runs in {time.time()-t0:.0f}s")
    json.dump(res, open(ROOT / "results" / "cpu_lrfree_bench_raw.json", "w"))
