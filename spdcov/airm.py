"""Affine-invariant Riemannian geometry on SPD(n), batched over leading axes.

Metric: g_S(U, V) = tr(S^-1 U S^-1 V). Every function accepts arrays of shape
(..., n, n) and broadcasts over the leading axes. All formulas are closed form
(Pennec, "Manifold-valued image processing with SPD matrices").
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "sym", "funm", "sqrtm", "invsqrtm", "logm", "expm", "dist", "exp", "log", "geodesic",
    "transport", "norm", "frechet_mean", "pairwise_dist", "log_euclid_dist", "vech", "unvech",
]


def sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def funm(s: np.ndarray, f) -> np.ndarray:
    """Apply f to the eigenvalues of a symmetric matrix."""
    w, q = np.linalg.eigh(s)
    return (q * f(w)[..., None, :]) @ np.swapaxes(q, -1, -2)


def sqrtm(s):
    return funm(s, np.sqrt)


def invsqrtm(s):
    return funm(s, lambda w: 1.0 / np.sqrt(w))


def logm(s):
    return funm(s, np.log)


def expm(v):
    return funm(v, np.exp)


def _roots(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S^(1/2) and S^(-1/2) from one eigendecomposition."""
    w, q = np.linalg.eigh(s)
    qt = np.swapaxes(q, -1, -2)
    r = np.sqrt(w)[..., None, :]
    return (q * r) @ qt, (q / r) @ qt


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Geodesic distance: sqrt(sum_i log^2 lambda_i(A^-1 B))."""
    _, ia = _roots(a)
    w = np.linalg.eigvalsh(sym(ia @ b @ ia))
    return np.sqrt((np.log(w) ** 2).sum(-1))


def exp(s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exp_S(V) = S^(1/2) expm(S^(-1/2) V S^(-1/2)) S^(1/2)."""
    r, ir = _roots(s)
    return sym(r @ expm(sym(ir @ v @ ir)) @ r)


def log(s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Log_S(T) = S^(1/2) logm(S^(-1/2) T S^(-1/2)) S^(1/2)."""
    r, ir = _roots(s)
    return sym(r @ logm(sym(ir @ t @ ir)) @ r)


def geodesic(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Point at time t on the geodesic from A (t=0) to B (t=1)."""
    r, ir = _roots(a)
    return sym(r @ funm(sym(ir @ b @ ir), lambda w: w ** t) @ r)


def transport(a: np.ndarray, b: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Parallel transport of V in T_A to T_B along the geodesic from A to B.

    Gamma(V) = E V E^T with E = (B A^-1)^(1/2) = A^(1/2) (A^(-1/2) B A^(-1/2))^(1/2) A^(-1/2).
    """
    r, ir = _roots(a)
    e = r @ sqrtm(sym(ir @ b @ ir)) @ ir
    return sym(e @ v @ np.swapaxes(e, -1, -2))


def norm(s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Length of the tangent vector V at S."""
    _, ir = _roots(s)
    w = sym(ir @ v @ ir)
    return np.sqrt((w * w).sum((-1, -2)))


def frechet_mean(x: np.ndarray, weights: np.ndarray | None = None, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Weighted Frechet mean of x (N, n, n) by the iteration M <- Exp_M(s mean_i Log_M(x_i)).

    The step s starts at 1 (the usual fixed-point iteration) and is halved whenever the gradient norm fails to
    decrease, which happens for a few matrices that are far apart. The limit does not depend on s. In a badly
    conditioned basis rounding keeps the gradient norm above `tol`; the iteration then stops when the norm has not
    improved for 20 steps and is below 1e-6 (a displacement of that size is far below anything measured here)."""
    w = np.full(len(x), 1.0 / len(x)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    m = expm(np.einsum("i,ijk->jk", w, logm(x)))  # log-Euclidean mean as the starting point
    step, best, stall = 1.0, np.inf, 0
    for _ in range(max_iter):
        r, ir = _roots(m)
        g = np.einsum("i,ijk->jk", w, logm(sym(ir @ x @ ir)))  # mean log, in whitened coordinates
        norm = np.sqrt((g * g).sum())
        if norm < tol:
            return m
        if norm < best:
            best, stall = norm, 0
        else:
            stall += 1
            step = max(step * 0.5, 1.0 / 64)
            if stall >= 20 and best < 1e-6:
                return m
        m = sym(r @ expm(step * g) @ r)
    raise RuntimeError("Frechet mean did not converge")


def _dist_rows(w: np.ndarray, y: np.ndarray) -> np.ndarray:
    lam = np.linalg.eigvalsh(sym(w[:, None] @ y[None] @ w[:, None]))
    return np.sqrt((np.log(lam) ** 2).sum(-1))


def pairwise_dist(x: np.ndarray, y: np.ndarray | None = None, block: int = 16, n_jobs: int = 1) -> np.ndarray:
    """Matrix of geodesic distances between x (N, n, n) and y (M, n, n); y defaults to x.

    With n_jobs != 1 the row blocks run in separate processes (set OMP_NUM_THREADS=1).
    """
    y = x if y is None else y
    _, ix = _roots(x)
    starts = range(0, len(x), block)
    if n_jobs == 1:
        rows = [_dist_rows(ix[i:i + block], y) for i in starts]
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs)(delayed(_dist_rows)(ix[i:i + block], y) for i in starts)
    return np.concatenate(rows)


def log_euclid_dist(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """Matrix of log-Euclidean distances ||logm(x_i) - logm(y_j)||_F."""
    lx = logm(x).reshape(len(x), -1)
    ly = lx if y is None else logm(y).reshape(len(y), -1)
    d2 = (lx ** 2).sum(1)[:, None] + (ly ** 2).sum(1)[None] - 2 * lx @ ly.T
    if y is None:
        np.fill_diagonal(d2, 0.0)
    return np.sqrt(np.maximum(d2, 0.0))


def vech(v: np.ndarray) -> np.ndarray:
    """Symmetric (..., n, n) -> (..., n(n+1)/2), off-diagonals scaled by sqrt(2) so the
    Euclidean norm of the vector equals the Frobenius norm of the matrix."""
    n = v.shape[-1]
    i, j = np.triu_indices(n)
    return v[..., i, j] * np.where(i == j, 1.0, np.sqrt(2.0))


def unvech(x: np.ndarray) -> np.ndarray:
    """Inverse of vech."""
    n = int((np.sqrt(8 * x.shape[-1] + 1) - 1) / 2)
    i, j = np.triu_indices(n)
    out = np.zeros(x.shape[:-1] + (n, n))
    vals = x / np.where(i == j, 1.0, np.sqrt(2.0))
    out[..., i, j] = vals
    out[..., j, i] = vals
    return out
