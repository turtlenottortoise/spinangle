"""Geodesic-secant angular step for retracted (nGPT-style) weights.

Derivation (see GEOSECANT_NOTES.md):
  W lives on the Frobenius sphere of radius R. Step: W <- R * normalize(W - theta R u_hat), u_hat = polar(m_{t-1})/||.||_F
  (lagged momentum => current gradient g_t independent of u_hat => unbiased slope).
  pre-step slope   S_t  = <g_t,     u_hat_t>        (per unit angle, times R)
  post-step slope  S'_t = <g_{t+1}, u_hat_t>        (fresh batch at the new point)
  secant curvature C_t = (S_t - S'_t) / theta_t
  theta_{t+1} = EMA(S) / EMA(C), multiplicative change clipped to [1/2, 2]; if EMA(C) <= 0 -> 2*theta.
No learning rate. Optional kappa multiplies theta* (short-horizon-bias correction, kappa=1 is greedy).
"""
import json, sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from horizon_lib import *
from cpu_horizon_train import make_dir, evaluate, D, K, B

ROOT = Path(__file__).resolve().parent.parent


def run(args):
    kind, c, seed, mode, p = args   # p: dict of method params
    steps = p.get("steps", 2000)
    rng = np.random.default_rng(1000 + seed)
    A, c = make_teacher(D, c, 0.3, rng)
    W = np.eye(D) + 0.3 * rng.standard_normal((D, D)) / np.sqrt(D)
    rng.standard_normal((1024, D)); Ytest = normalize(rng.standard_normal((1024, D)))
    R = np.sqrt(D)
    if mode != "free":
        W = W * R / np.linalg.norm(W)
    m = np.zeros_like(W); snaps = {}; thetas = []
    theta = p.get("theta0", 1e-3); eS = eC = None; bs = p.get("beta_s", 0.9); kappa = p.get("kappa", 1.0)
    u_prev = None; S_prev = None
    for t in range(steps + 1):
        if t in (100, 250, 500, 1000, steps):
            snaps[t] = float(np.mean(evaluate(W, A, c, Ytest)[:K]))
        if t == steps:
            break
        Y0 = normalize(rng.standard_normal((B, D))); Ys = teacher_rollout(A, c, Y0, K)
        Hs, Ns = student_forward(W, Y0, K)
        g = make_dir(kind, W, Hs, Ns, Ys)
        if mode == "free":
            m = 0.95 * m + g; W = W - p["lr"] * polar(g + 0.95 * m); continue
        if mode == "ldz":  # retracted Nesterov Muon, angle peak*(1 - t/steps): linear decay to zero (needs T)
            m = 0.95 * m + g; W = W - p["lr"] * (1 - t / steps) * polar(g + 0.95 * m); W = W * R / np.linalg.norm(W); continue
        if mode == "const":
            m = 0.95 * m + g; W = W - p["lr"] * polar(g + 0.95 * m); W = W * R / np.linalg.norm(W); continue
        if mode == "constlag":  # same lagged heavy-ball direction as geo, constant angle
            u = polar(m if np.any(m) else g); u = u / np.linalg.norm(u)
            W = W - p["lr"] * R * u; W = W * R / np.linalg.norm(W); m = 0.95 * m + g; continue
        if mode == "geo3":
            # direction: Nesterov polar from half-batch A + momentum; slope & CRN curvature on half-batch B
            h = B // 2
            HA, NA = student_forward(W, Y0[:h], K); gA = make_dir(kind, W, HA, NA, Ys[:, :h])
            HB, NB = student_forward(W, Y0[h:], K); gB = make_dir(kind, W, HB, NB, Ys[:, h:])
            u = polar(gA + 0.95 * (0.95 * m + gA)); u = u / np.linalg.norm(u)
            S = R * np.sum(gB * u)
            eS = S if eS is None else bs * eS + (1 - bs) * S
            if t % p.get("every", 5) == 0:
                eps = p.get("probe", 1e-2)
                Wp = W - eps * R * u; Wp = Wp * R / np.linalg.norm(Wp)
                Hp, Np_ = student_forward(Wp, Y0[h:], K)
                gp = make_dir(kind, Wp, Hp, Np_, Ys[:, h:])
                Cm = (S - R * np.sum(gp * u)) / eps
                eC = Cm if eC is None else 0.9 * eC + 0.1 * Cm
            up = p.get("grow", 1.25)
            target = up * theta if (eC is None or eC <= 0) else kappa * max(eS, 0) / eC
            theta = float(np.clip(np.clip(target, theta / 2, theta * up), 1e-5, p.get("tmax", 0.3)))
            W = W - theta * R * u; W = W * R / np.linalg.norm(W)
            m = 0.95 * m + g; thetas.append(theta); continue
        if mode == "geo2":
            # slope: unbiased S = R<g_t,u_t> (u from lagged momentum), EMA'd
            # curvature: common-random-numbers finite difference along u on the SAME batch, every `every` steps
            u = polar(m if np.any(m) else g); u = u / np.linalg.norm(u)
            S = R * np.sum(g * u)
            eS = S if eS is None else bs * eS + (1 - bs) * S
            if t % p.get("every", 5) == 0:
                eps = p.get("probe", 1e-2)
                Wp = W - eps * R * u; Wp = Wp * R / np.linalg.norm(Wp)
                Hp, Np_ = student_forward(Wp, Y0, K)
                gp = make_dir(kind, Wp, Hp, Np_, Ys)
                Cm = (S - R * np.sum(gp * u)) / eps
                eC = Cm if eC is None else 0.9 * eC + 0.1 * Cm
            target = 1.5 * theta if (eC is None or eC <= 0) else kappa * max(eS, 0) / eC
            theta = float(np.clip(np.clip(target, theta / 2, theta * 2), 1e-5, 0.5))
            W = W - theta * R * u; W = W * R / np.linalg.norm(W)
            m = 0.95 * m + g; thetas.append(theta); continue
        # ---- geodesic secant ----
        if u_prev is not None:
            Sp = R * np.sum(g * u_prev)                       # post-step slope of last step
            Ct = (S_prev - Sp) / theta_used
            eS = S_prev if eS is None else bs * eS + (1 - bs) * S_prev
            eC = Ct if eC is None else bs * eC + (1 - bs) * Ct
            target = 2 * theta if eC <= 0 else kappa * max(eS, 0) / eC
            theta = float(np.clip(target, theta / 2, theta * 2))
            theta = float(np.clip(theta, 1e-5, 0.5))
        u = polar(m if np.any(m) else g); u = u / np.linalg.norm(u)
        S_prev = R * np.sum(g * u)                            # unbiased: u independent of g (lagged momentum)
        theta_used = theta
        W = W - theta * R * u
        W = W * R / np.linalg.norm(W)
        u_prev = u
        m = 0.95 * m + g
        thetas.append(theta)
    return dict(args=[kind, c, seed, mode, {k: v for k, v in p.items()}], snaps=snaps,
                thetas=thetas[::10])


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("v2", "v3"):
    V = sys.argv[1]
    jobs = []
    for kind, c, s in itertools.product(["sum", "invk2"], [1.0, 2.5], range(5)):
        if V == "v2":
            jobs.append((kind, c, s, "free", dict(lr=0.3)))
            for lr in [0.003, 0.01, 0.03]:
                jobs.append((kind, c, s, "const", dict(lr=lr)))
                jobs.append((kind, c, s, "constlag", dict(lr=lr)))
            jobs.append((kind, c, s, "geo2", dict()))
            jobs.append((kind, c, s, "geo2", dict(theta0=0.1)))
            jobs.append((kind, c, s, "geo2", dict(beta_s=0.98)))
            jobs.append((kind, c, s, "geo2", dict(kappa=0.5)))
        else:
            jobs.append((kind, c, s, "geo3", dict()))
            jobs.append((kind, c, s, "geo3", dict(beta_s=0.98)))
            jobs.append((kind, c, s, "geo3", dict(theta0=0.1)))
            jobs.append((kind, c, s, "geo3", dict(kappa=0.5)))
            jobs.append((kind, c, s, "geo3", dict(grow=1.1)))
    with Pool(4) as pool:
        res = pool.map(run, jobs)
    groups = {}
    for r in res:
        k, c, s_, mode, pp = r["args"]
        tag = mode + ("" if not pp else " " + ",".join(f"{a}={b}" for a, b in sorted(pp.items())))
        groups.setdefault((k, c, tag), []).append(r)
    table = {}
    for (k, c, tag), rs in sorted(groups.items()):
        arr = {t: np.array([r["snaps"][t] for r in rs]) for t in rs[0]["snaps"]}
        table[f"c={c} {k} {tag}"] = {str(t): [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))] for t, v in arr.items()}
        print(f"c={c} {k:5s} {tag:26s} " + "  ".join(f"@{t}={v.mean():.4f}±{v.std(ddof=1)/np.sqrt(len(v)):.4f}" for t, v in arr.items()))
    th = {f"c={c} {k} {tag}": np.mean([r["thetas"] for r in rs], 0)[::20].round(4).tolist()
          for (k, c, tag), rs in groups.items() if tag.startswith("geo")}
    for kk, v in th.items():
        print("theta", kk, v)
    json.dump(dict(table=table, theta_traj=th), open(ROOT / "results" / f"cpu_geosecant_{V}.json", "w"), indent=1)
    sys.exit(0)

if __name__ == "__main__":
    jobs = []
    for kind, c, s in itertools.product(["sum", "invk2"], [1.0, 2.5], range(5)):
        jobs.append((kind, c, s, "free", dict(lr=0.3)))
        for lr in [0.003, 0.01, 0.03]:
            jobs.append((kind, c, s, "const", dict(lr=lr)))
        jobs.append((kind, c, s, "geo", dict()))
        for th0 in [1e-4, 0.1]:
            jobs.append((kind, c, s, "geo", dict(theta0=th0)))
        jobs.append((kind, c, s, "geo", dict(beta_s=0.98)))
        jobs.append((kind, c, s, "geo", dict(kappa=2.0)))
    with Pool(4) as p:
        res = p.map(run, jobs)
    def key(r):
        k, c, s, mode, p = r["args"]
        tag = mode + ("" if not p else " " + ",".join(f"{a}={b}" for a, b in sorted(p.items())))
        return k, c, tag
    groups = {}
    for r in res:
        groups.setdefault(key(r), []).append(r)
    table = {}
    for (k, c, tag), rs in sorted(groups.items()):
        arr = {t: np.array([r["snaps"][t] for r in rs]) for t in rs[0]["snaps"]}
        table[f"c={c} {k} {tag}"] = {str(t): [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))] for t, v in arr.items()}
        print(f"c={c} {k:5s} {tag:28s} " + "  ".join(f"@{t}={v.mean():.4f}±{v.std(ddof=1)/np.sqrt(len(v)):.4f}" for t, v in arr.items()))
    th = {f"c={c} {k} {tag}": np.mean([r["thetas"] for r in rs], 0)[::20].round(4).tolist()
          for (k, c, tag), rs in groups.items() if tag == "geo"}
    for kk, v in th.items():
        print("theta trajectory", kk, v)
    json.dump(dict(table=table, theta_traj=th), open(ROOT / "results" / "cpu_geosecant.json", "w"), indent=1)
