"""YHO (arXiv:2612.12284) x nGPT tangent/angular constraints: derivations, checked on CPU.

Tests (see YHO_NGPT_THEORY.md for statements and proofs):
  T1  2D counterexample from the handoff note, reproduced exactly.
  T2  Projected-Lyapunov theorem: tangent-YHO optimum = P_W(YG)/||P_W(YG)|| whenever
      the projected Lyapunov equation L_W(Y)=T has a PSD solution; SDP agreement + how
      often Y is PSD by shape.
  T3  Coupling number kappa = ||G W^T|| / sigma_min(G): projected Muon keeps
      relative floor >= 1 - kappa*min(1,kappa); kappa vs shape; failures vs kappa.
  T4  Hadamard criterion: row-rescaled step U = Diag(s) G has response congruent to
      R o cosh((log s_i - log s_j)/2) (R = gradient-row correlation). Equal-angle
      failures vs (row-norm spread, correlation).
  T5  Strict (all-axis, YHO Def. 1) vs restricted (identifiable-axis) floor: the strict
      floor is discontinuous in U for tall/rank-deficient G.
  T6  Equal-speed vs capped tangent YHO: penalty convex-concave procedure lower-bounds
      the nonconvex equal-speed optimum; compare to the convex cap optimum by shape/rank.
  T7  Operator-norm view: equal-angle step = steepest descent in ||.||_{2->inf};
      Muon = ||.||_{2->2}; floor of each geometry's steepest step.
  T8  YHO's own anisotropic template (Sigma != I, delta > 0): floor kept by each method
      as a fraction of the unconstrained YHO floor.
  T9  Cheap equal-angle steps (row-normalised projected Muon / projected Lyapunov) as a
      fraction of the cap optimum.
  T10 How often the cap optimum is automatically equal-speed (all caps tight), by size.
  T11 Same, at fixed 32x32 width, as the gradient rank varies (rank, not width, drives it).
Writes results/cpu_yho_tangent.json.
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import cvxpy as cp

sys.path.insert(0, str(Path(__file__).parent))
from yho_tangent_lib import (sym, normalize_rows, P_W, psd_sqrt, template, polar, floor,
                             yho_sdp, solve_template_matching, range_basis)

warnings.filterwarnings("ignore")
OUT = {}
ROOT = Path(__file__).resolve().parent.parent


def inst(m, n, rng, rank=None, decay=0.1):
    W = normalize_rows(rng.standard_normal((m, n)))
    if rank is None:
        Graw = rng.standard_normal((m, n))
    else:
        Graw = rng.standard_normal((m, rank)) @ rng.standard_normal((rank, n))
    Graw = Graw * np.geomspace(1, decay, n)
    return W, P_W(Graw, W)


def kappa_of(G, W):
    s = np.linalg.svd(G, compute_uv=False)
    r = int(np.sum(s > 1e-10 * s[0]))
    return np.linalg.norm(G @ W.T, 2) / s[r - 1]


def coupling_stress(G, W, detail=False):
    """eps = lambda_max(S^-1/2 E S^-1/2) on range(G): projected Muon's relative floor is 1-eps.

    With G = U Sig V^T (thin), B = W V and d = diag(U B^T) (the radial part of each Muon row),
    S^-1/2 E S^-1/2 = sym(Sig^-1/2 N Sig^1/2) with N = U^T Diag(d) B.  eps_iso = lambda_max(sym N)
    is the value for a flat spectrum, and |eps_iso| <= c := ||d||_inf ||W||_2."""
    Uu, sg, Vt = np.linalg.svd(G, full_matrices=False)
    r = int(np.sum(sg > 1e-10 * sg[0])); Uu, sg, V = Uu[:, :r], sg[:r], Vt[:r].T
    B = W @ V
    d = np.sum(Uu * B, axis=1)
    N = Uu.T @ (d[:, None] * B)
    eps = np.linalg.eigvalsh(sym((N * np.sqrt(sg)[None, :]) / np.sqrt(sg)[:, None])).max()
    if not detail:
        return eps
    eps_iso = np.linalg.eigvalsh(sym(N)).max()
    c = np.abs(d).max() * np.linalg.norm(W, 2)
    return eps, eps_iso, c, sg[0] / sg[-1]


# ---------------------------------------------------------------- T1
def t1():
    W = np.array([[0, 1], [-.6, .8]]); G = np.array([[1., 0], [8, 6]])
    T = template(G)
    O = polar(G)
    Up = P_W(O, W)
    z_sdp, U = yho_sdp(G, W, T)
    r = U[0, 0] / G[0, 0] / (U[1, 0] / G[1, 0])
    Ue = normalize_rows(G)
    res = dict(
        muon_floor=floor(O / np.linalg.norm(O), G, T),
        projected_muon_min_eig=float(np.linalg.eigvalsh(sym(Up @ G.T)).min()),
        equal_speed_det=float(np.linalg.det(sym(Ue @ G.T))),
        tangent_sgd_floor=floor(G / np.linalg.norm(G), G, T),
        tangent_yho_sdp_floor=z_sdp, tangent_yho_r=r,
        kappa=kappa_of(G, W),
    )
    # Hadamard criterion for 2 rows: |c| < 2 sqrt(ab)/(a+b)
    a, b = np.linalg.norm(G, axis=1); c = G[0] @ G[1] / (a * b)
    res["two_row_criterion"] = dict(abs_c=abs(c), bound=2 * np.sqrt(a * b) / (a + b))
    return res


# ---------------------------------------------------------------- T2
def t2(rng, N=30):
    out = {}
    for (m, n) in [(4, 16), (8, 16), (8, 12), (8, 9), (8, 8), (12, 12), (8, 6), (12, 4)]:
        npsd = 0; gaps = []; zr = []; ks = []; psd_flags = []
        for _ in range(N):
            W, G = inst(m, n, rng)
            T = template(G)
            restrict = m > n
            z, U = yho_sdp(G, W, T, restrict=restrict)
            z0 = 1 / np.sqrt(np.linalg.matrix_rank(G))  # unconstrained (Muon) floor
            Y, res, _ = solve_template_matching(G, W, T)
            ev = np.linalg.eigvalsh(Y)
            isp = bool(ev.min() > -1e-9 * abs(ev).max() and res < 1e-8)
            npsd += isp; psd_flags.append(isp)
            if isp:
                gaps.append(abs(z - 1 / np.linalg.norm(P_W(Y @ G, W))) / z)
            zr.append(z / z0); ks.append(kappa_of(G, W))
        out[f"{m}x{n}"] = dict(
            floor="restricted" if m > n else "all-axis",
            frac_Y_psd=npsd / N,
            max_rel_gap_closed_form_vs_sdp=float(max(gaps)) if gaps else None,
            median_opt_floor_retained=float(np.median(zr)),
            min_opt_floor_retained=float(np.min(zr)),
            median_kappa=float(np.median(ks)),
            median_kappa_psd=float(np.median([k for k, f in zip(ks, psd_flags) if f])) if any(psd_flags) else None,
            median_kappa_nonpsd=float(np.median([k for k, f in zip(ks, psd_flags) if not f])) if not all(psd_flags) else None,
        )
    return out


# ---------------------------------------------------------------- T3
def t3(rng, N=200):
    out = {}; viol = 0; tot = 0
    pairs = []
    for (m, n) in [(16, 64), (32, 64), (32, 32), (64, 32), (64, 16), (16, 256), (64, 64), (128, 512)]:
        ks = []; eps = []; cs = []; isos = []; conds = []; fails_strict = 0; fails_restr = 0
        for _ in range(N if m * n < 20000 else 40):
            W, G = inst(m, n, rng)
            k = kappa_of(G, W)
            e, ei, c, cond = coupling_stress(G, W, detail=True)
            # sanity: closed-form eps equals the direct computation
            if len(eps) == 0:
                O = polar(G); d = np.sum(O * W, 1); E = sym(np.diag(d) @ (G @ W.T).T)
                Q = range_basis(G); S = Q.T @ psd_sqrt(G @ G.T) @ Q; lam, Vv = np.linalg.eigh(S)
                Sih = (Vv / np.sqrt(lam)) @ Vv.T
                assert abs(np.linalg.eigvalsh(Sih @ Q.T @ E @ Q @ Sih).max() - e) < 1e-8 * max(1, abs(e))
            ks.append(k); eps.append(e); cs.append(c); isos.append(ei); conds.append(cond)
            pairs.append((c, e, cond))
            tot += 1; viol += (e > k * min(1, k) + 1e-9) or (ei > c + 1e-9) or (e > c * np.sqrt(cond) + 1e-9)
            T = template(G)
            Up = P_W(polar(G), W)
            fails_strict += floor(Up, G, T) <= 0
            fails_restr += floor(Up, G, T, restrict=True) <= 0
        nn = len(ks)
        out[f"{m}x{n}"] = dict(median_kappa=float(np.median(ks)), median_eps=float(np.median(eps)),
                               median_c=float(np.median(cs)), median_eps_iso=float(np.median(isos)),
                               median_sigma_ratio=float(np.median(conds)),
                               frac_strict_fail=fails_strict / nn, frac_restricted_fail=fails_restr / nn,
                               median_restricted_floor_retained=float(np.median(1 - np.array(eps))))
    pairs = np.array(pairs)
    # failures vs kappa bins (restricted floor fails iff eps >= 1)
    tab = []
    pred = pairs[:, 0] * np.sqrt(pairs[:, 2])  # c * sqrt(sigma_max/sigma_min)
    for lo, hi in [(0, .1), (.1, .3), (.3, 1), (1, 3), (3, 10), (10, np.inf)]:
        sel = (pred >= lo) & (pred < hi)
        if sel.sum():
            tab.append(dict(c_sqrt_cond=f"[{lo},{hi})", n=int(sel.sum()), frac_fail=float(np.mean(pairs[sel, 1] >= 1)),
                            median_eps=float(np.median(pairs[sel, 1]))))
    spear = float(np.corrcoef(np.argsort(np.argsort(pred)), np.argsort(np.argsort(pairs[:, 1])))[0, 1])
    return dict(by_shape=out, bound_violations=f"{viol}/{tot}", failure_vs_c_sqrt_cond=tab,
                spearman_pred_vs_eps=spear)


# ---------------------------------------------------------------- T4
def t4(rng, N=400):
    # congruence check
    W, G = inst(6, 20, rng)
    s = np.exp(rng.standard_normal(6))
    A = sym(np.diag(s) @ G @ G.T)
    d = np.linalg.norm(G, axis=1); R = (G @ G.T) / np.outer(d, d)
    L = np.log(s)
    M = R * np.cosh((L[:, None] - L[None, :]) / 2)
    Dm = np.diag(d * np.sqrt(s))
    cong_err = np.linalg.norm(Dm @ M @ Dm - A) / np.linalg.norm(A)
    # equal-angle failure vs (spread, correlation). Gradient rows share a low-rank
    # component (correlation) and have log-normal norms (spread).
    tab = []
    m, n = 16, 64
    for rho in [0.0, 0.3, 0.6, 0.9]:
        for sig in [0.0, 0.5, 1.0, 2.0]:
            fails = 0; suff = 0
            for _ in range(N // 8):
                W = normalize_rows(rng.standard_normal((m, n)))
                common = rng.standard_normal(n)
                Graw = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal((m, n))
                G = P_W(Graw, W)
                G = G / np.linalg.norm(G, axis=1, keepdims=True) * np.exp(sig * rng.standard_normal((m, 1)))
                Ue = normalize_rows(G)
                fails += np.linalg.eigvalsh(sym(Ue @ G.T)).min() < 0
                d = np.linalg.norm(G, axis=1); R = (G @ G.T) / np.outer(d, d)
                Lg = -np.log(d)  # s_i = 1/d_i
                C = np.cosh((Lg[:, None] - Lg[None, :]) / 2) - 1
                suff += np.linalg.eigvalsh(R).min() > np.linalg.norm(C, 2)
            tab.append(dict(row_corr=rho, log_norm_sd=sig, frac_equal_angle_fail=fails / (N // 8),
                            frac_sufficient_cert=suff / (N // 8)))
    return dict(congruence_rel_err=float(cong_err), equal_angle_table=tab)


# ---------------------------------------------------------------- T5
def t5(rng):
    m, n = 12, 6
    W, G = inst(m, n, rng)
    T = template(G)
    H = G @ G.T
    # exact (unconstrained) YHO optimum: Y solves sym(YH)=T on range, Yh=0 on kernel
    Q = range_basis(G)
    U0 = polar(G); U0 /= np.linalg.norm(U0)
    b = np.linalg.svd(np.eye(m) - Q @ Q.T)[0][:, 0]  # a kernel direction of G^T
    rows = []
    for eps in [0, 1e-9, 1e-6, 1e-3, 1e-1]:
        U = U0 + eps * np.outer(b, rng.standard_normal(n))
        U /= np.linalg.norm(U)
        rows.append(dict(leak=eps, strict=floor(U, G, T), restricted=floor(U, G, T, restrict=True)))
    return rows


# ---------------------------------------------------------------- T6
def equal_speed_ccp(G, W, T, restrict, U0, iters=40, rho0=1.0):
    m, n = G.shape
    theta = 1 / np.sqrt(m)
    Uk = U0.copy()
    rho = rho0
    best = (-np.inf, None)
    Q = range_basis(G)
    for it in range(iters):
        V = Uk / np.maximum(np.linalg.norm(Uk, axis=1, keepdims=True), 1e-12)
        U = cp.Variable((m, n)); z = cp.Variable(); s = cp.Variable(m, nonneg=True)
        A = U @ G.T; As = 0.5 * (A + A.T)
        if restrict:
            M = Q.T @ As @ Q - z * (Q.T @ T @ Q)
        else:
            M = As - z * T
        cons = [0.5 * (M + M.T) >> 0, cp.sum(cp.multiply(U, W), axis=1) == 0,
                cp.norm(U, 2, axis=1) <= theta, cp.sum(cp.multiply(U, V), axis=1) >= theta - s]
        prob = cp.Problem(cp.Maximize(z - rho * cp.sum(s)), cons)
        try:
            prob.solve(solver="CLARABEL")
        except cp.error.SolverError:
            try:
                prob.solve(solver="SCS", eps=1e-7, max_iters=20000)
            except cp.error.SolverError:
                break
        if U.value is None:
            break
        Uk = U.value
        rn = np.linalg.norm(Uk, axis=1)
        if rn.min() > theta * (1 - 1e-6):
            zz = floor(Uk, G, T, restrict=restrict) if restrict else floor(Uk, G, T)
            best = max(best, (zz, Uk.copy()), key=lambda t: t[0])
        rho = min(rho * 1.5, 1e4)
    # also: exact equal-speed rescale of the current iterate (always feasible)
    return best[0]


def t6(rng, N=12):
    out = {}
    cases = [("2x2", 2, 2, None), ("4x4", 4, 4, None), ("8x8", 8, 8, None), ("16x16", 16, 16, None),
             ("8x6 tall", 8, 6, None), ("8x9 ker1", 8, 9, None), ("8x8 rank3", 8, 8, 3), ("8x16 wide", 8, 16, None)]
    for name, m, n, rank in cases:
        rc = []; re_ = []; rt = []; neg = 0
        for _ in range(N):
            W, G = inst(m, n, rng, rank=rank)
            T = template(G)
            restrict = (m > n) or (rank is not None)
            theta = 1 / np.sqrt(m)
            zc, Uc = yho_sdp(G, W, T, budget="caps", caps=theta * np.ones(m), restrict=restrict)
            z0 = 1 / np.sqrt(np.linalg.matrix_rank(G))
            ze = equal_speed_ccp(G, W, T, restrict, Uc)
            Ut = normalize_rows(G) * theta
            zt = floor(Ut, G, T, restrict=restrict) if restrict else floor(Ut, G, T)
            rc.append(zc / z0); re_.append(max(ze, 0) / z0); rt.append(max(zt, 0) / z0); neg += ze <= 0
        out[name] = dict(cap_opt_over_muon=float(np.median(rc)), equal_ccp_over_muon=float(np.median(re_)),
                         equal_over_cap=float(np.median(np.array(re_) / np.array(rc))),
                         equal_angle_tsgd_over_muon=float(np.median(rt)),
                         frac_equal_no_positive_floor_found=neg / N,
                         floor="restricted" if ((m > n) or rank) else "all-axis")
    return out


# ---------------------------------------------------------------- T7
def t7(rng, N=40):
    out = {}
    for (m, n) in [(8, 32), (16, 16), (32, 8)]:
        r = dict(muon=[], tsgd=[], cap=[], fro=[])
        for _ in range(N):
            W, G = inst(m, n, rng)
            T = template(G); restrict = m > n
            z0 = 1 / np.sqrt(np.linalg.matrix_rank(G))
            f = lambda U: max(floor(U / np.linalg.norm(U), G, T, restrict=restrict), 0) / z0
            r["muon"].append(f(P_W(polar(G), W)))
            r["tsgd"].append(f(normalize_rows(G)))
            r["fro"].append(yho_sdp(G, W, T, restrict=restrict)[0] / z0)
            # cap problem's optimum, then Frobenius-normalised for comparability
            _, Uc = yho_sdp(G, W, T, budget="caps", caps=np.ones(m), restrict=restrict)
            r["cap"].append(f(Uc))
        out[f"{m}x{n}"] = {k: float(np.median(v)) for k, v in r.items()}
    # steepest-descent identities
    W, G = inst(6, 10, rng)
    U = cp.Variable((6, 10))
    cp.Problem(cp.Maximize(cp.sum(cp.multiply(U, G))), [cp.norm(U, 2, axis=1) <= 1,
               cp.sum(cp.multiply(U, W), axis=1) == 0]).solve()
    err_inf = np.linalg.norm(U.value - normalize_rows(G))
    U2 = cp.Variable((6, 10))
    cp.Problem(cp.Maximize(cp.sum(cp.multiply(U2, G))), [cp.sigma_max(U2) <= 1]).solve()
    err_2 = np.linalg.norm(U2.value - polar(G))
    out["steepest_2toinf_equals_equal_angle_err"] = float(err_inf)
    out["steepest_2to2_equals_muon_err"] = float(err_2)
    return out


def aniso_T(G, n):
    Sig = np.diag(np.geomspace(1, 0.01, n))
    C = G @ np.linalg.solve(Sig, G.T)
    return template(G, Sigma=Sig, delta=0.3 * np.sqrt(np.linalg.eigvalsh(C).max()))


def t8(rng, N=10):
    out = {}
    for (m, n) in [(8, 16), (12, 12), (16, 16), (24, 12)]:
        rows = []
        for _ in range(N):
            W, G = inst(m, n, rng); T = aniso_T(G, n); restrict = m > n
            z0, _ = yho_sdp(G, W, T, tangent=False, restrict=restrict)
            zt, _ = yho_sdp(G, W, T, restrict=restrict)
            th = 1 / np.sqrt(m)
            zc, Uc = yho_sdp(G, W, T, budget="caps", caps=th * np.ones(m), restrict=restrict)
            ze = equal_speed_ccp(G, W, T, restrict, Uc)
            f = lambda U: max(floor(U / np.linalg.norm(U), G, T, restrict=restrict), 0)
            rows.append((zt / z0, zc / z0, max(ze, 0) / z0, f(P_W(polar(G), W)) / z0, f(normalize_rows(G)) / z0))
        r = np.median(np.array(rows), 0)
        out[f"{m}x{n}"] = dict(tangent_fro_opt=r[0], tangent_cap_opt=r[1], equal_speed=r[2],
                               projected_muon=r[3], equal_angle_tsgd=r[4])
    return out


def t9(rng, N=10):
    out = {}
    for aniso in [False, True]:
        for (m, n) in [(8, 16), (16, 16), (24, 12), (32, 64)]:
            rows = []
            for _ in range(N):
                W, G = inst(m, n, rng); restrict = m > n
                T = aniso_T(G, n) if aniso else template(G)
                th = 1 / np.sqrt(m)
                zc, _ = yho_sdp(G, W, T, budget="caps", caps=th * np.ones(m), restrict=restrict)
                f = lambda U: max(floor(U, G, T, restrict=restrict), 0) / zc
                Y, _, _ = solve_template_matching(G, W, T)
                lam, V = np.linalg.eigh(Y); Yp = (V * np.clip(lam, 0, None)) @ V.T
                rows.append((f(normalize_rows(P_W(polar(G), W)) * th), f(normalize_rows(P_W(Yp @ G, W)) * th),
                             f(normalize_rows(G) * th)))
            a = np.array(rows)
            out[("aniso " if aniso else "iso ") + f"{m}x{n}"] = dict(
                rownorm_projected_muon=np.median(a[:, 0]), rownorm_projected_lyapunov=np.median(a[:, 1]),
                rownorm_projected_lyapunov_min=a[:, 1].min(), equal_angle_tsgd=np.median(a[:, 2]))
    return out


def t10(rng, N=20):
    out = {}
    for (m, n, rank) in [(2, 2, None), (3, 3, None), (6, 2, None), (6, 6, None), (8, 8, 2), (16, 16, None),
                         (32, 32, None), (64, 16, None)]:
        res = []
        for _ in range(N):
            W, G = inst(m, n, rng, rank=rank); T = template(G); restrict = (m > n) or rank is not None
            th = 1 / np.sqrt(m)
            zc, U = yho_sdp(G, W, T, budget="caps", caps=th * np.ones(m), restrict=restrict)
            ze = equal_speed_ccp(G, W, T, restrict, U) if m * n <= 256 else zc
            res.append((np.linalg.norm(U, axis=1).min() / th, ze / zc))
        a = np.array(res)
        out[f"{m}x{n}" + (f" rank{rank}" if rank else "")] = dict(
            frac_all_caps_tight=float(np.mean(a[:, 0] > 1 - 1e-4)), median_min_row_over_cap=float(np.median(a[:, 0])),
            frac_equal_below_99pct_of_cap=float(np.mean(a[:, 1] < .99)), worst_equal_over_cap=float(a[:, 1].min()))
    return out


def t11(rng, N=12):
    out = {}
    for rank in [2, 4, 8, 16]:
        t = []
        for _ in range(N):
            W, G = inst(32, 32, rng, rank=rank); T = template(G); th = 1 / np.sqrt(32)
            _, U = yho_sdp(G, W, T, budget="caps", caps=th * np.ones(32), restrict=True)
            rn = np.linalg.norm(U, axis=1) / th
            t.append((np.mean(rn < 1 - 1e-4), rn.min()))
        a = np.array(t)
        out[f"32x32 rank{rank}"] = dict(frac_instances_all_caps_tight=float(np.mean(a[:, 0] == 0)),
                                        mean_frac_slack_rows=float(a[:, 0].mean()),
                                        median_min_row_over_cap=float(np.median(a[:, 1])))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    only = sys.argv[1:] or None
    for name, fn in [("T1", lambda: t1()), ("T2", lambda: t2(rng)), ("T3", lambda: t3(rng)),
                     ("T4", lambda: t4(rng)), ("T5", lambda: t5(rng)), ("T6", lambda: t6(rng)),
                     ("T7", lambda: t7(rng)), ("T8", lambda: t8(rng)), ("T9", lambda: t9(rng)),
                     ("T10", lambda: t10(rng)), ("T11", lambda: t11(rng))]:
        if only and name not in only:
            continue
        t0 = time.time()
        OUT[name] = fn()
        print(f"== {name} ({time.time()-t0:.1f}s)")
        print(json.dumps(OUT[name], indent=1, default=float))
        sys.stdout.flush()
    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / "results" / "cpu_yho_tangent.json"
    prev = json.load(open(path)) if path.exists() else {}
    prev.update(OUT)
    json.dump(prev, open(path, "w"), indent=1, default=float)
