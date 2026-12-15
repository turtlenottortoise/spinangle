"""Models + optimizers for the LR-free optimizer benchmark (numpy, manual backprop).

Models (all weight matrices scale-invariant, so retraction to a fixed Frobenius radius is lossless):
  single: h' = normalize(W h)                                   (1 matrix, D x D)
  mlp   : h' = normalize(W3 tanh(rms(W2 tanh(rms(W1 h)))))      (3 matrices: H x D, H x H, D x H)
Teacher: y' = normalize(tanh(c A y)). Loss: uniform sum over K rollout horizons of 1/2||h_k - y_k||^2.

Optimizers: geo (geodesic secant, LR-free), prodigy (LR-free; optional linear decay), sf_adam / sf_muon
(Schedule-Free, Defazio et al. 2024; need gamma), muon_ldz (retracted Muon, linear decay to 0; needs
peak and T), muon_free (no retraction; weight-norm implicit schedule), adam (constant lr).
"""
import numpy as np
from horizon_lib import normalize, make_teacher, teacher_rollout


def polar(G):
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt


def unit(X):
    return X / (np.linalg.norm(X) + 1e-30)


# ------------------------------------------------------------------ models
class Single:
    def __init__(self, D):
        self.D = D

    def init(self, rng):
        return [np.eye(self.D) + 0.3 * rng.standard_normal((self.D, self.D)) / np.sqrt(self.D)]

    def step(self, P, h):
        a = h @ P[0].T; n = np.linalg.norm(a, axis=-1, keepdims=True)
        return a / n, (h, a, n)

    def back(self, P, cache, dout, G):
        h, a, n = cache; y = a / n
        da = (dout - y * np.sum(y * dout, -1, keepdims=True)) / n
        G[0] += da.T @ h
        return da @ P[0]


class MLP:
    def __init__(self, D, H):
        self.D, self.H = D, H

    def init(self, rng):
        D, H = self.D, self.H
        return [rng.standard_normal((H, D)) / np.sqrt(D), rng.standard_normal((H, H)) / np.sqrt(H),
                rng.standard_normal((D, H)) / np.sqrt(H)]

    def step(self, P, h):
        W1, W2, W3 = P; sH = np.sqrt(self.H)
        a1 = h @ W1.T; n1 = np.linalg.norm(a1, axis=-1, keepdims=True); u1 = np.tanh(sH * a1 / n1)
        a2 = u1 @ W2.T; n2 = np.linalg.norm(a2, axis=-1, keepdims=True); u2 = np.tanh(sH * a2 / n2)
        a3 = u2 @ W3.T; n3 = np.linalg.norm(a3, axis=-1, keepdims=True)
        return a3 / n3, (h, a1, n1, u1, a2, n2, u2, a3, n3)

    def back(self, P, cache, dout, G):
        W1, W2, W3 = P; sH = np.sqrt(self.H)
        h, a1, n1, u1, a2, n2, u2, a3, n3 = cache
        y = a3 / n3
        da3 = (dout - y * np.sum(y * dout, -1, keepdims=True)) / n3
        G[2] += da3.T @ u2; du2 = da3 @ W3
        dz2 = du2 * (1 - u2 ** 2); e2 = a2 / n2
        da2 = sH * (dz2 - e2 * np.sum(e2 * dz2, -1, keepdims=True)) / n2
        G[1] += da2.T @ u1; du1 = da2 @ W2
        dz1 = du1 * (1 - u1 ** 2); e1 = a1 / n1
        da1 = sH * (dz1 - e1 * np.sum(e1 * dz1, -1, keepdims=True)) / n1
        G[0] += da1.T @ h
        return da1 @ W1


def rollout_loss_grad(model, P, Y0, Ys, K, need_grad=True):
    hs = [Y0]; caches = []
    for _ in range(K):
        h, c = model.step(P, hs[-1]); hs.append(h); caches.append(c)
    Bn = Y0.shape[0]
    Lk = 0.5 * np.mean(np.sum((np.stack(hs[1:]) - Ys[1:K + 1]) ** 2, -1), -1)
    if not need_grad:
        return Lk, None
    G = [np.zeros_like(W) for W in P]
    dh = np.zeros_like(Y0)
    for j in range(K - 1, -1, -1):
        dh = dh + (hs[j + 1] - Ys[j + 1]) / Bn
        dh = model.back(P, caches[j], dh, G)
    return Lk, G


# ------------------------------------------------------------------ optimizers
class Opt:
    retract = False

    def __init__(self, P, T, **kw):
        self.T = T; self.kw = kw
        self.R = [np.linalg.norm(W) for W in P]

    def eval_params(self, P):
        return P

    def _retract(self, P):
        return [W * R / np.linalg.norm(W) for W, R in zip(P, self.R)] if self.retract else P


class Geo(Opt):
    """Geodesic secant: theta_l = EMA(S_l)/EMA(C_l); S from held-out half B, C by CRN probe on B."""
    retract = True

    def __init__(self, P, T, beta=0.95, bs=0.9, every=5, probe=1e-2, grow=1.25, theta0=1e-3, tmax=0.3, mult=1.0):
        super().__init__(P, T)
        self.m = [np.zeros_like(W) for W in P]; self.th = [theta0] * len(P)
        self.eS = [None] * len(P); self.eC = [None] * len(P)
        self.c = dict(beta=beta, bs=bs, every=every, probe=probe, grow=grow, tmax=tmax, mult=mult)

    def step(self, P, gfun, t):
        c = self.c; b = c["beta"]
        gA = gfun(P, "A"); gB = gfun(P, "B")
        us = [unit(polar(ga + b * (b * m + ga))) for ga, m in zip(gA, self.m)]
        S = [R * np.sum(gb * u) for R, gb, u in zip(self.R, gB, us)]
        self.eS = [s if e is None else c["bs"] * e + (1 - c["bs"]) * s for s, e in zip(S, self.eS)]
        if t % c["every"] == 0:
            Pp = [W - c["probe"] * R * u for W, R, u in zip(P, self.R, us)]
            Pp = [W * R / np.linalg.norm(W) for W, R in zip(Pp, self.R)]
            gp = gfun(Pp, "B")
            Cm = [(s - R * np.sum(g * u)) / c["probe"] for s, R, g, u in zip(S, self.R, gp, us)]
            self.eC = [x if e is None else 0.9 * e + 0.1 * x for x, e in zip(Cm, self.eC)]
        out = []
        for i, (W, R, u) in enumerate(zip(P, self.R, us)):
            th = self.th[i]; eC = self.eC[i]
            tgt = c["grow"] * th if (eC is None or eC <= 0) else max(self.eS[i], 0) / eC
            th = float(np.clip(np.clip(tgt, th / 2, th * c["grow"]), 1e-6, c["tmax"]))
            self.th[i] = th
            out.append(W - c["mult"] * th * R * u)  # mult>1: counter greedy short-horizon bias
        g = [(a + bb) / 2 for a, bb in zip(gA, gB)]
        self.m = [b * m + gg for m, gg in zip(self.m, g)]
        return self._retract(out)


class MuonLDZ(Opt):
    retract = True

    def __init__(self, P, T, lr=0.03, decay=True, beta=0.95):
        super().__init__(P, T); self.lr = lr; self.decay = decay; self.b = beta
        self.m = [np.zeros_like(W) for W in P]

    def step(self, P, gfun, t):
        g = gfun(P, None); b = self.b
        a = self.lr * ((1 - t / self.T) if self.decay else 1.0)
        out = []
        for i, (W, gg) in enumerate(zip(P, g)):
            self.m[i] = b * self.m[i] + gg
            out.append(W - a * self.R[i] * unit(polar(gg + b * self.m[i])))
        return self._retract(out)


class MuonFree(MuonLDZ):
    retract = False

    def __init__(self, P, T, lr=0.3):
        super().__init__(P, T, lr=lr, decay=False)


class Adam(Opt):
    def __init__(self, P, T, lr=3e-3):
        super().__init__(P, T); self.lr = lr
        self.m = [np.zeros_like(W) for W in P]; self.v = [np.zeros_like(W) for W in P]

    def step(self, P, gfun, t):
        g = gfun(P, None); out = []
        for i, (W, gg) in enumerate(zip(P, g)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * gg; self.v[i] = 0.999 * self.v[i] + 0.001 * gg * gg
            out.append(W - self.lr * (self.m[i] / (1 - 0.9 ** (t + 1))) / (np.sqrt(self.v[i] / (1 - 0.999 ** (t + 1))) + 1e-8))
        return out


class Prodigy(Opt):
    """Prodigy (Mishchenko & Defazio 2023), Adam form, single global d, gamma=1, optional linear decay."""

    def __init__(self, P, T, decay=False, b1=0.9, b2=0.999, d0=1e-6, eps=1e-8):
        super().__init__(P, T); self.decay = decay
        self.x0 = [W.copy() for W in P]; self.m = [np.zeros_like(W) for W in P]; self.v = [np.zeros_like(W) for W in P]
        self.s = [np.zeros_like(W) for W in P]; self.r = 0.0; self.d = d0; self.b1, self.b2, self.eps = b1, b2, eps

    def step(self, P, gfun, t):
        g = gfun(P, None); b1, b2, d = self.b1, self.b2, self.d
        gam = (1 - t / self.T) if self.decay else 1.0
        sb2 = np.sqrt(b2)
        self.r = sb2 * self.r + (1 - sb2) * gam * d * d * sum(np.sum(gg * (x0 - W)) for gg, x0, W in zip(g, self.x0, P))
        for i, gg in enumerate(g):
            self.m[i] = b1 * self.m[i] + (1 - b1) * d * gg
            self.v[i] = b2 * self.v[i] + (1 - b2) * d * d * gg * gg
            self.s[i] = sb2 * self.s[i] + (1 - sb2) * gam * d * d * gg
        ssum = sum(np.abs(s).sum() for s in self.s)
        dhat = self.r / ssum if ssum > 0 else 0.0
        out = [W - gam * d * m / (np.sqrt(v) + d * self.eps) for W, m, v in zip(P, self.m, self.v)]
        self.d = max(d, dhat)
        return out


class ScheduleFree(Opt):
    """Schedule-Free (Defazio et al. 2024). base='adam' (SF-AdamW, no wd) or 'muon' (z-step = gamma*R*unit(polar(g))).
    Gradients are taken at y = (1-beta) z + beta x; evaluation at x. Linear warmup over 5% of T."""

    def __init__(self, P, T, lr=1e-2, base="adam", beta=0.9):
        super().__init__(P, T); self.lr = lr; self.base = base; self.beta = beta
        self.z = [W.copy() for W in P]; self.x = [W.copy() for W in P]
        self.v = [np.zeros_like(W) for W in P]; self.wsum = 0.0

    def eval_params(self, P):
        return self.x

    def step(self, P, gfun, t):
        y = [(1 - self.beta) * z + self.beta * x for z, x in zip(self.z, self.x)]
        g = gfun(y, None)
        warm = min(1.0, (t + 1) / max(1, int(0.05 * self.T)))
        lr = self.lr * warm
        for i, gg in enumerate(g):
            if self.base == "adam":
                self.v[i] = 0.999 * self.v[i] + 0.001 * gg * gg
                self.z[i] = self.z[i] - lr * gg / (np.sqrt(self.v[i] / (1 - 0.999 ** (t + 1))) + 1e-8)
            else:
                self.z[i] = self.z[i] - lr * self.R[i] * unit(polar(gg))
        w = lr ** 2; self.wsum += w; ck = w / self.wsum
        self.x = [(1 - ck) * x + ck * z for x, z in zip(self.x, self.z)]
        return [(1 - self.beta) * z + self.beta * x for z, x in zip(self.z, self.x)]


class SphereSF(Opt):
    """Schedule-Free on the sphere (empty map cell): retracted Muon z-steps of angle gamma, iterate average
    x taken extrinsically and projected back (cheap Karcher-mean surrogate), y = proj((1-beta) z + beta x).
    Gradient at y, evaluation at x. Uniform averaging weights (constant gamma after 5% warmup)."""
    retract = True

    def __init__(self, P, T, lr=0.03, beta=0.9):
        super().__init__(P, T); self.lr = lr; self.beta = beta
        self.z = [W.copy() for W in P]; self.x = [W.copy() for W in P]; self.wsum = 0.0

    def _proj(self, Ws):
        return [W * R / np.linalg.norm(W) for W, R in zip(Ws, self.R)]

    def eval_params(self, P):
        return self.x

    def step(self, P, gfun, t):
        b = self.beta
        y = self._proj([(1 - b) * z + b * x for z, x in zip(self.z, self.x)])
        g = gfun(y, None)
        warm = min(1.0, (t + 1) / max(1, int(0.05 * self.T))); lr = self.lr * warm
        self.z = self._proj([z - lr * R * unit(polar(gg)) for z, R, gg in zip(self.z, self.R, g)])
        w = lr ** 2; self.wsum += w; ck = w / self.wsum
        self.x = self._proj([(1 - ck) * x + ck * z for x, z in zip(self.x, self.z)])
        return self._proj([(1 - b) * z + b * x for z, x in zip(self.z, self.x)])


OPTS = dict(geo=Geo, muon_ldz=MuonLDZ, muon_free=MuonFree, adam=Adam, prodigy=Prodigy, sf=ScheduleFree, sf_sphere=SphereSF)
