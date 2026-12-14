"""H3: does horizon-balancing the update improve rollout error in a weight-tied spherical world model?

Gradient constructions (fed to Adam or Muon-with-momentum):
  sum   : sum_k G_k                (uniform K-step loss; the default)
  one   : G_1                      (1-step / teacher-forced loss)
  disc  : sum_k 0.8^(k-1) G_k      (discounted)
  hnorm : sum_k G_k / ||G_k||      (every horizon gets equal weight in angle: "equal-angle over horizons")
  maxmin: min-norm point of conv{G_k/||G_k||} (max-min relative descent over horizons, MGDA-style)
LR picked per (method, regime) on a validation set by mean rollout loss k=1..K; reported on a
separate test set at k = 1, 4, 16 and at k = 32 (beyond the training horizon), 3 seeds.
"""
import json, sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from horizon_lib import *

ROOT = Path(__file__).resolve().parent.parent
D, K, B, STEPS, KEVAL = 16, 16, 64, 2000, 32


def minnorm_hull(Gn, iters=100):
    """Frank-Wolfe for min ||sum a_k g_k|| over the simplex (g_k rows of Gn)."""
    M = Gn @ Gn.T
    a = np.ones(len(Gn)) / len(Gn)
    for t in range(iters):
        grad = M @ a
        i = int(np.argmin(grad))
        dvec = -a.copy(); dvec[i] += 1
        denom = dvec @ M @ dvec
        if denom <= 1e-18:
            break
        step = np.clip(-(a @ M @ dvec) / denom, 0, 1)
        a = a + step * dvec
    return a @ Gn


def make_dir(kind, W, Hs, Ns, Ys):
    if kind == "sum":
        return total_grad(W, Hs, Ns, Ys, np.ones(K))
    if kind == "one":
        return total_grad(W, Hs, Ns, Ys, np.eye(K)[0])
    if kind == "disc":
        return total_grad(W, Hs, Ns, Ys, 0.8 ** np.arange(K))
    if kind == "invk":
        return total_grad(W, Hs, Ns, Ys, 1.0 / np.arange(1, K + 1))
    if kind == "invk2":
        return total_grad(W, Hs, Ns, Ys, 1.0 / np.arange(1, K + 1) ** 2)
    G = per_horizon_grads(W, Hs, Ns, Ys).reshape(K, -1)
    Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
    if kind == "hnorm":
        return Gn.sum(0).reshape(W.shape)
    if kind == "maxmin":
        u = minnorm_hull(Gn)
        return (u / (np.linalg.norm(u) + 1e-12) * np.linalg.norm(Gn.sum(0))).reshape(W.shape)
    raise ValueError(kind)


def evaluate(W, A, c, Y0):
    Ys = teacher_rollout(A, c, Y0, KEVAL)
    Hs, _ = student_forward(W, Y0, KEVAL)
    return losses(Hs, Ys)


RETRACT = False  # if True, W <- W * sqrt(D)/||W||_F after every step (removes weight-norm self-tuning)


def train(args):
    opt, kind, lr, c, seed = args[:5]
    retract = args[5] if len(args) > 5 else RETRACT
    wnorm = []
    rng = np.random.default_rng(1000 + seed)
    A, c = make_teacher(D, c, 0.3, rng)
    W = np.eye(D) + 0.3 * rng.standard_normal((D, D)) / np.sqrt(D)
    Yval = normalize(rng.standard_normal((1024, D))); Ytest = normalize(rng.standard_normal((1024, D)))
    m = np.zeros_like(W); v = np.zeros_like(W)
    snaps = {}
    for t in range(STEPS + 1):
        if t in (250, STEPS):
            snaps[t] = dict(val=evaluate(W, A, c, Yval).tolist(), test=evaluate(W, A, c, Ytest).tolist())
        if t == STEPS:
            break
        Y0 = normalize(rng.standard_normal((B, D))); Ys = teacher_rollout(A, c, Y0, K)
        Hs, Ns = student_forward(W, Y0, K)
        g = make_dir(kind, W, Hs, Ns, Ys)
        if not np.all(np.isfinite(g)):
            return dict(args=args, snaps=None)
        if opt == "adam":
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            W = W - lr * (m / (1 - 0.9 ** (t + 1))) / (np.sqrt(v / (1 - 0.999 ** (t + 1))) + 1e-8)
        else:  # muon with Nesterov momentum, RMS-matched scale
            m = 0.95 * m + g
            W = W - lr * polar(g + 0.95 * m)
        if retract:
            W = W * np.sqrt(D) / np.linalg.norm(W)
        if t % 50 == 0:
            wnorm.append(float(np.linalg.norm(W)))
    return dict(args=args, snaps=snaps, wnorm=wnorm)


if __name__ == "__main__":
    # experiment 1 (H3): horizon-balanced updates;  experiment 2: curvature-equalising weights
    exp = sys.argv[1] if len(sys.argv) > 1 else "balance"
    if exp == "balance":
        kinds = ["sum", "one", "disc", "hnorm", "maxmin"]; NS = 3
        lrs = {"adam": [1e-3, 3e-3, 1e-2], "muon": [3e-3, 1e-2, 3e-2]}
    else:
        kinds = ["sum", "one", "invk", "invk2"]; NS = 5
        lrs = {"adam": [1e-3, 3e-3, 1e-2, 3e-2], "muon": [3e-3, 1e-2, 3e-2, 1e-1]}
    jobs = [(o, k, lr, c, s) for o in ["adam", "muon"] for k in kinds for lr in lrs[o]
            for c in [1.0, 2.5] for s in range(NS)]
    with Pool(4) as p:
        res = p.map(train, jobs)
    raw = [dict(args=list(r["args"]), snaps=r["snaps"]) for r in res]
    # select lr on val (mean over k=1..K at end), report test
    table = {}
    for o, k, c in itertools.product(["adam", "muon"], kinds, [1.0, 2.5]):
        best = None
        for lr in lrs[o]:
            rs = [r for r in raw if r["args"][:4] == [o, k, lr, c] and r["snaps"] is not None]
            if len(rs) < NS:
                continue
            val = np.mean([np.mean(r["snaps"][STEPS]["val"][:K]) for r in rs])
            if best is None or val < best[0]:
                best = (val, lr, rs)
        if best is None:
            continue
        _, lr, rs = best
        te = np.array([r["snaps"][STEPS]["test"] for r in rs])  # (seeds, KEVAL)
        te250 = np.array([r["snaps"][250]["test"] for r in rs])
        table[f"c={c} {o}+{k}"] = dict(lr=lr, k1=te[:, 0].mean(), k4=te[:, 3].mean(), k16=te[:, 15].mean(),
                                       k32=te[:, 31].mean(), mean1_16=te[:, :16].mean(),
                                       mean1_16_at250=te250[:, :16].mean(),
                                       se_mean1_16=te[:, :16].mean(1).std(ddof=1) / np.sqrt(len(rs)),
                                       se_k32=te[:, 31].std(ddof=1) / np.sqrt(len(rs)),
                                       per_seed_mean1_16=te[:, :16].mean(1).tolist())
    for key, r in table.items():
        print(f"{key:22s} lr={r['lr']:.0e}  k1={r['k1']:.4f} k4={r['k4']:.4f} k16={r['k16']:.4f} "
              f"k32={r['k32']:.4f}±{r['se_k32']:.4f} mean={r['mean1_16']:.4f}±{r['se_mean1_16']:.4f} "
              f"mean@250={r['mean1_16_at250']:.4f}")
    # also: best achievable mean@250 over lrs (speed), regardless of final-val selection
    speed = {}
    for o, k, c in itertools.product(["adam", "muon"], kinds, [1.0, 2.5]):
        vals = []
        for lr in lrs[o]:
            rs = [r for r in raw if r["args"][:4] == [o, k, lr, c] and r["snaps"] is not None]
            if len(rs) == NS:
                vals.append((np.mean([np.mean(r["snaps"][250]["test"][:K]) for r in rs]), lr))
        if vals:
            speed[f"c={c} {o}+{k}"] = dict(best_mean1_16_at250=min(vals)[0], lr=min(vals)[1])
    for key, r in speed.items():
        print(f"SPEED {key:22s} best mean@250={r['best_mean1_16_at250']:.4f} (lr={r['lr']:.0e})")
    json.dump(dict(table=table, speed=speed, raw=raw),
              open(ROOT / "results" / f"cpu_horizon_train_{exp}.json", "w"))
