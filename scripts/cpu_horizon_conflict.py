"""H1: do per-horizon gradients conflict in weight-tied spherical rollouts?

Train student normalize(W h) on teacher normalize(tanh(c A h)) with Adam on the uniform
K-horizon loss. At checkpoints compute exact large-batch per-horizon gradients G_k and, for
the step direction U of SGD (sum), Muon (polar of sum) and the live Adam step, record
  frac_ascend : fraction of horizons with <G_k, U> < 0 (U is subtracted, so these go uphill)
  worst_cos   : min_k cos(G_k, U)
Kill criterion (pre-registered): ascending horizons in < 5% of (checkpoint, horizon) pairs.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from horizon_lib import *

ROOT = Path(__file__).resolve().parent.parent


def run(c, seed, d=16, K=16, steps=3000, lr=3e-3, B=64, eps_teacher=0.3):
    rng = np.random.default_rng(seed)
    A, c = make_teacher(d, c, eps_teacher, rng)
    W = np.eye(d) + 0.3 * rng.standard_normal((d, d)) / np.sqrt(d)
    Yev0 = normalize(rng.standard_normal((2048, d))); Yev = teacher_rollout(A, c, Yev0, K)
    m = np.zeros_like(W); v = np.zeros_like(W); b1, b2 = 0.9, 0.999
    w = np.ones(K)
    recs = []
    for t in range(steps + 1):
        if t in (0, 30, 100, 300, 1000, 3000):
            Hs, Ns = student_forward(W, Yev0, K)
            G = per_horizon_grads(W, Hs, Ns, Yev)
            L = losses(Hs, Yev)
            Gs = G.sum(0)
            adam = (m / (1 - b1 ** max(t, 1))) / (np.sqrt(v / (1 - b2 ** max(t, 1))) + 1e-8) if t > 0 else Gs
            rec = dict(step=t, loss_k1=float(L[0]), loss_k4=float(L[3]), loss_kK=float(L[-1]))
            nG = np.linalg.norm(G.reshape(K, -1), axis=1)
            for name, U in [("sgd", Gs), ("muon", polar(Gs)), ("adam", adam)]:
                desc = np.einsum("kij,ij->k", G, U)
                cos = desc / (nG * np.linalg.norm(U) + 1e-300)
                rec[name] = dict(frac_ascend=float(np.mean(desc < 0)), worst_cos=float(cos.min()),
                                 ascending=[int(k + 1) for k in np.where(desc < 0)[0]])
            C = np.einsum("kij,lij->kl", G, G) / np.outer(nG, nG)
            rec["min_pair_cos"] = float(C.min()); rec["cos_k1_kK"] = float(C[0, -1])
            recs.append(rec)
        if t == steps:
            break
        Y0 = normalize(rng.standard_normal((B, d))); Ys = teacher_rollout(A, c, Y0, K)
        Hs, Ns = student_forward(W, Y0, K)
        g = total_grad(W, Hs, Ns, Ys, w)
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        W -= lr * (m / (1 - b1 ** (t + 1))) / (np.sqrt(v / (1 - b2 ** (t + 1))) + 1e-8)
    return recs


if __name__ == "__main__":
    out = {}
    for c in [0.3, 1.0, 2.5]:
        for seed in range(3):
            out[f"c={c} seed={seed}"] = run(c, seed)
            r = out[f"c={c} seed={seed}"]
            print(f"c={c} s={seed} | " + " | ".join(
                f"t{x['step']}: L1={x['loss_k1']:.4f} LK={x['loss_kK']:.3f} asc sgd/muon/adam="
                f"{x['sgd']['frac_ascend']:.2f}/{x['muon']['frac_ascend']:.2f}/{x['adam']['frac_ascend']:.2f}"
                f" cos1K={x['cos_k1_kK']:+.2f}" for x in r), flush=True)
    # pre-registered aggregate (exclude t=0)
    agg = {}
    for meth in ["sgd", "muon", "adam"]:
        fr = [x[meth]["frac_ascend"] for k, r in out.items() for x in r if x["step"] > 0]
        agg[meth] = float(np.mean(fr))
    out["aggregate_frac_ascend_excluding_init"] = agg
    print("aggregate", agg)
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "cpu_horizon_conflict.json", "w"), indent=1)
