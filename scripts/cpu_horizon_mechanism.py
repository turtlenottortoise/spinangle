"""Mechanism check for the horizon results.
(1) per-horizon gradient norm ||G_k|| and directional curvature of L_k vs k (expect ~k and ~k^2);
(2) how much of the summed gradient's top singular direction comes from long horizons, vs its
    share of the Muon (polar) step: does spectral flattening equalise horizons?
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from horizon_lib import *

ROOT = Path(__file__).resolve().parent.parent
D, K = 16, 16
out = {}
for c in [1.0, 2.5]:
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(1000 + seed)
        A, c_ = make_teacher(D, c, 0.3, rng)
        W = np.eye(D) + 0.3 * rng.standard_normal((D, D)) / np.sqrt(D)
        Y0 = normalize(rng.standard_normal((2048, D))); Ys = teacher_rollout(A, c_, Y0, K)
        Hs, Ns = student_forward(W, Y0, K)
        G = per_horizon_grads(W, Hs, Ns, Ys)
        nG = np.linalg.norm(G.reshape(K, -1), axis=1)
        # directional curvature of L_k along the normalised summed gradient (finite differences)
        Gs = G.sum(0); E = Gs / np.linalg.norm(Gs); e = 1e-3
        def Lk(Wx):
            H, _ = student_forward(Wx, Y0, K); return losses(H, Ys)
        curv = (Lk(W + e * E) - 2 * Lk(W) + Lk(W - e * E)) / e ** 2
        # share of each horizon's descent delivered by SGD vs Muon step (normalised steps)
        for name, U in [("sgd", Gs / np.linalg.norm(Gs)), ("muon", polar(Gs) / np.sqrt(D))]:
            desc = np.einsum("kij,ij->k", G, U)
            rows.append(dict(c=c, seed=seed, method=name, rel_desc=(desc / nG).tolist()))
        rows.append(dict(c=c, seed=seed, method="stats", gnorm=nG.tolist(), curv=curv.tolist()))
    st = [r for r in rows if r["method"] == "stats"]
    gn = np.mean([r["gnorm"] for r in st], 0); cv = np.mean([r["curv"] for r in st], 0)
    ks = np.arange(1, K + 1)
    slope_g = np.polyfit(np.log(ks[1:]), np.log(gn[1:]), 1)[0]
    slope_c = np.polyfit(np.log(ks[1:]), np.log(np.abs(cv[1:]) + 1e-12), 1)[0]
    rd = {m: np.mean([r["rel_desc"] for r in rows if r["method"] == m], 0) for m in ["sgd", "muon"]}
    out[f"c={c}"] = dict(gnorm_by_k=gn.tolist(), curv_by_k=cv.tolist(), loglog_slope_gnorm=slope_g,
                         loglog_slope_curv=slope_c,
                         relative_descent_ratio_k16_over_k1={m: float(rd[m][-1] / rd[m][0]) for m in rd},
                         relative_descent_by_k={m: rd[m].tolist() for m in rd})
    print(f"c={c}: ||G_k|| ~ k^{slope_g:.2f}, curvature ~ k^{slope_c:.2f}; "
          f"relative descent cos(G_k,U) k=16 / k=1: SGD {rd['sgd'][-1]/rd['sgd'][0]:.2f}, "
          f"Muon {rd['muon'][-1]/rd['muon'][0]:.2f}")
    print("   gnorm k=1,2,4,8,16:", np.round(gn[[0, 1, 3, 7, 15]], 4), " curv:", np.round(cv[[0, 1, 3, 7, 15]], 3))
json.dump(out, open(ROOT / "results" / "cpu_horizon_mechanism.json", "w"), indent=1)
