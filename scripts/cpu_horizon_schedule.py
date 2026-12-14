"""Mechanism replication: does nGPT-style retraction + the *implicit* weight-norm angular schedule
recover the un-retracted model?  (Salimans & Kingma 2016: for a scale-invariant layer the
effective angular step is ||dW||/||W||, which shrinks as ||W|| grows.)

For Muon on the spherical student, ||dW||_F = lr*sqrt(D). We log the implied angular step
a_t = lr*sqrt(D)/||W_t|| from an un-retracted run, then train a retracted run (||W||_F = sqrt(D))
with per-step lr_t = a_t, i.e. the same angular steps, applied explicitly. Also a closed-form
fit a_t = a0/(1+t/tau). Report test rollout loss (mean k=1..16) at steps 250 and 2000.
"""
import json, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from horizon_lib import *
from cpu_horizon_train import make_dir, evaluate, D, K, B

ROOT = Path(__file__).resolve().parent.parent
STEPS = 2000


def run(args):
    kind, c, seed, mode, lr, sched = args
    rng = np.random.default_rng(1000 + seed)
    A, c = make_teacher(D, c, 0.3, rng)
    W = np.eye(D) + 0.3 * rng.standard_normal((D, D)) / np.sqrt(D)
    rng.standard_normal((1024, D)); Ytest = normalize(rng.standard_normal((1024, D)))  # same split as train()
    if mode != "free":
        W = W * np.sqrt(D) / np.linalg.norm(W)
    m = np.zeros_like(W); ang = []; snaps = {}
    for t in range(STEPS + 1):
        if t in (250, STEPS):
            snaps[t] = float(np.mean(evaluate(W, A, c, Ytest)[:K]))
        if t == STEPS:
            break
        Y0 = normalize(rng.standard_normal((B, D))); Ys = teacher_rollout(A, c, Y0, K)
        Hs, Ns = student_forward(W, Y0, K)
        g = make_dir(kind, W, Hs, Ns, Ys)
        m = 0.95 * m + g
        step = lr if mode in ("free", "const") else sched[t]
        ang.append(step * np.sqrt(D) / np.linalg.norm(W))
        W = W - step * polar(g + 0.95 * m)
        if mode != "free":
            W = W * np.sqrt(D) / np.linalg.norm(W)
    return dict(args=[kind, c, seed, mode, lr], snaps=snaps, ang=ang)


if __name__ == "__main__":
    res = {}
    with Pool(4) as p:
        base = p.map(run, [(k, c, s, "free", 0.3, None) for k in ["sum", "invk2"] for c in [1.0, 2.5] for s in range(3)])
        jobs = []
        for r in base:
            k, c, s, _, _ = r["args"]
            a = np.array(r["ang"])
            # closed-form fit a_t ~ a0/(1+t/tau) by least squares on 1/a
            tt = np.arange(len(a)); coef = np.polyfit(tt, 1 / a, 1)
            fit = 1 / np.polyval(coef, tt)
            jobs.append((k, c, s, "transplant", None, a))
            jobs.append((k, c, s, "fit", None, fit))
            for lr in [0.003, 0.01, 0.03]:
                jobs.append((k, c, s, "const", lr, None))
        others = p.map(run, jobs)
    allr = base + others
    table = {}
    for k in ["sum", "invk2"]:
        for c in [1.0, 2.5]:
            for mode, lr in [("free", 0.3), ("transplant", None), ("fit", None), ("const", 0.003), ("const", 0.01), ("const", 0.03)]:
                rs = [r for r in allr if r["args"][0] == k and r["args"][1] == c and r["args"][3] == mode and r["args"][4] == lr]
                v250 = np.array([r["snaps"][250] for r in rs]); v2k = np.array([r["snaps"][STEPS] for r in rs])
                name = f"c={c} muon+{k} {mode}" + (f" lr={lr}" if mode == "const" else "")
                table[name] = dict(at250=float(v250.mean()), at2000=float(v2k.mean()), se2000=float(v2k.std(ddof=1) / np.sqrt(len(v2k))))
                print(f"{name:34s} @250={v250.mean():.4f}  @2000={v2k.mean():.4f}±{table[name]['se2000']:.4f}")
    fits = [np.polyfit(np.arange(len(r['ang'])), 1 / np.array(r['ang']), 1).tolist() for r in base]
    a_hat = [dict(a0=1 / f[1], tau=f[1] / f[0]) for f in fits]
    print("implicit schedule fits a_t = a0/(1+t/tau):", [(round(x['a0'], 3), round(x['tau'], 1)) for x in a_hat])
    json.dump(dict(table=table, schedule_fits=a_hat), open(ROOT / "results" / "cpu_horizon_schedule.json", "w"), indent=1)
