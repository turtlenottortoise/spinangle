"""Shared math for the YHO x nGPT (tangent / angular) analysis.

Conventions: W (m x n) has unit rows; U is the direction subtracted from W;
G is the tangent gradient; A_G(U) = sym(U G^T) is the first-order response.
"""
import numpy as np
import cvxpy as cp


def sym(X):
    return 0.5 * (X + X.T)


def normalize_rows(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def P_W(B, W):
    """Project each row of B onto the tangent space of the matching unit row of W."""
    return B - np.sum(B * W, axis=1, keepdims=True) * W


def psd_sqrt(C, tol=1e-12):
    lam, V = np.linalg.eigh(sym(C))
    lam = np.where(lam > tol * max(lam.max(), 1e-300), lam, 0.0)
    return (V * np.sqrt(lam)) @ V.T


def psd_pinv_sqrt(C, tol=1e-10):
    lam, V = np.linalg.eigh(sym(C))
    inv = np.where(lam > tol * lam.max(), 1 / np.sqrt(np.clip(lam, tol, None)), 0.0)
    return (V * inv) @ V.T


def template(G, Sigma=None, delta=0.0):
    C = G @ G.T if Sigma is None else G @ np.linalg.solve(Sigma, G.T)
    if delta == 0.0:
        return psd_sqrt(C)
    lam, V = np.linalg.eigh(sym(C))
    lam = np.where(lam > 1e-12 * max(lam.max(), 1e-300), lam, 0.0)
    return (V * (lam / np.sqrt(lam + delta**2))) @ V.T


def polar(G):
    Uu, s, Vt = np.linalg.svd(G, full_matrices=False)
    r = int(np.sum(s > 1e-10 * s[0]))
    return Uu[:, :r] @ Vt[:r]


def floor(U, G, T, restrict=False, tol=1e-12):
    """Worst relative response min_h h^T A h / h^T T h (YHO floor, signed).

    restrict=False: over all h with h^T T h > 0 (all-axis, YHO as stated);
       if A has any negative curvature off range(T) the value is -inf.
    restrict=True: only h in range(T) (identifiable output directions).
    """
    A = sym(U @ G.T)
    lam, V = np.linalg.eigh(sym(T))
    keep = lam > 1e-9 * max(lam.max(), 1e-300)
    Vr, lr = V[:, keep], lam[keep]
    S = Vr / np.sqrt(lr)  # whitening on range(T)
    zr = np.linalg.eigvalsh(sym(S.T @ A @ S)).min()
    if restrict or keep.all():
        return zr
    # off-range block: A must vanish on ker(T) and on the cross block
    Vn = V[:, ~keep]
    off = np.linalg.norm(A @ Vn) / max(np.linalg.norm(A), 1e-300)
    return zr if off < 1e-9 else -np.inf


def yho_sdp(G, W, T, budget="fro", caps=None, tangent=True, restrict=False, solver="CLARABEL"):
    """max z s.t. sym(U G^T) >= z T, tangency, budget. Returns (z, U).

    restrict=True imposes the inequality only on range(T)."""
    m, n = G.shape
    U = cp.Variable((m, n))
    z = cp.Variable()
    A = U @ G.T
    As = 0.5 * (A + A.T)
    if restrict:
        lam, V = np.linalg.eigh(sym(T))
        keep = lam > 1e-10 * lam.max()
        Vr = V[:, keep]
        Tr = np.diag(lam[keep])
        M = Vr.T @ As @ Vr - z * Tr
    else:
        M = As - z * T
    M = 0.5 * (M + M.T)
    cons = [M >> 0]
    if tangent:
        cons.append(cp.sum(cp.multiply(U, W), axis=1) == 0)
    if budget == "fro":
        cons.append(cp.norm(U, "fro") <= 1)
    elif budget == "caps":
        cons.append(cp.norm(U, 2, axis=1) <= caps)
    elif budget == "both":
        cons += [cp.norm(U, "fro") <= 1, cp.norm(U, 2, axis=1) <= caps]
    prob = cp.Problem(cp.Maximize(z), cons)
    try:
        prob.solve(solver=solver)
    except cp.error.SolverError:
        prob.solve(solver="SCS", eps=1e-8, max_iters=50000)
    return float(z.value), U.value


def projected_lyapunov_op(Y, G, W):
    """L_W(Y) = sym(P_W(Y G) G^T): the response of the tangent-projected generator."""
    return sym(P_W(Y @ G, W) @ G.T)


def range_basis(G, tol=1e-10):
    Uu, s, _ = np.linalg.svd(G, full_matrices=False)
    return Uu[:, s > tol * s[0]]


def solve_template_matching(G, W, T, restrict=None):
    """Solve the projected Lyapunov equation  Q^T L_W(Q Z Q^T) Q = Q^T T Q
    over symmetric Z, with Q an orthonormal basis of range(G) (Y = Q Z Q^T,
    so Y h = 0 on ker G^T exactly as in YHO's Theorem 1)."""
    Q = range_basis(G)
    m = Q.shape[1]
    iu = np.triu_indices(m)
    nvar = len(iu[0])
    cols = []
    for k in range(nvar):
        E = np.zeros((m, m))
        E[iu[0][k], iu[1][k]] = 1
        E = E + E.T - np.diag(np.diag(E))
        cols.append((Q.T @ projected_lyapunov_op(Q @ E @ Q.T, G, W) @ Q)[iu])
    Lmat = np.stack(cols, 1)
    Tq = Q.T @ T @ Q
    y, *_ = np.linalg.lstsq(Lmat, Tq[iu], rcond=None)
    Z = np.zeros((m, m))
    Z[iu] = y
    Z = Z + Z.T - np.diag(np.diag(Z))
    Y = Q @ Z @ Q.T
    resid = np.linalg.norm(Q.T @ projected_lyapunov_op(Y, G, W) @ Q - Tq) / np.linalg.norm(Tq)
    cond = np.linalg.cond(Lmat)
    return Y, resid, cond
