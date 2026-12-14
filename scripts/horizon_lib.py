"""Weight-tied spherical rollout toy for per-horizon gradient analysis (numpy, manual backprop).

Teacher:  y_{k+1} = normalize(tanh(c * A y_k))     (A = random orthogonal + eps*Gaussian)
Student:  h_{k+1} = normalize(W h_k),  h_0 = y_0
Per-horizon loss L_k = mean_b 1/2 ||h_k - y_k||^2  (= 1 - cos on the sphere), k = 1..K.
G_k = dL_k/dW (rows = outputs). Total loss sum_k w_k L_k.
"""
import numpy as np


def normalize(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def make_teacher(d, c, eps, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    A = Q + eps * rng.standard_normal((d, d)) / np.sqrt(d)
    return A, c


def teacher_rollout(A, c, Y0, K):
    Ys = [Y0]
    for _ in range(K):
        Ys.append(normalize(np.tanh(c * Ys[-1] @ A.T)))
    return np.stack(Ys)  # (K+1, B, d)


def student_forward(W, Y0, K):
    Hs = [Y0]; Ns = []
    for _ in range(K):
        Z = Hs[-1] @ W.T
        n = np.linalg.norm(Z, axis=-1, keepdims=True)
        Ns.append(n); Hs.append(Z / n)
    return np.stack(Hs), Ns


def losses(Hs, Ys):
    return 0.5 * np.mean(np.sum((Hs[1:] - Ys[1:]) ** 2, -1), -1)  # (K,)


def per_horizon_grads(W, Hs, Ns, Ys):
    """Return G (K, d, d): G[k-1] = dL_k/dW."""
    K = len(Ns); B = Ys.shape[1]
    G = np.zeros((K,) + W.shape)
    for k in range(1, K + 1):
        dh = (Hs[k] - Ys[k]) / B
        g = np.zeros_like(W)
        for j in range(k - 1, -1, -1):
            h1 = Hs[j + 1]
            dz = (dh - h1 * np.sum(h1 * dh, -1, keepdims=True)) / Ns[j]
            g += dz.T @ Hs[j]
            dh = dz @ W
        G[k - 1] = g
    return G


def total_grad(W, Hs, Ns, Ys, w):
    """Single backward pass for sum_k w_k L_k."""
    K = len(Ns); B = Ys.shape[1]
    g = np.zeros_like(W)
    dh = np.zeros_like(Hs[0])
    for j in range(K - 1, -1, -1):
        dh = dh + w[j] * (Hs[j + 1] - Ys[j + 1]) / B
        h1 = Hs[j + 1]
        dz = (dh - h1 * np.sum(h1 * dh, -1, keepdims=True)) / Ns[j]
        g += dz.T @ Hs[j]
        dh = dz @ W
    return g


def polar(G):
    U, s, Vt = np.linalg.svd(G)
    return U @ Vt
