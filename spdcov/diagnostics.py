"""Descriptive geometry of a set of covariance matrices on SPD(n) with the affine-invariant metric.

Everything here describes data; nothing is fitted for forecasting. Sections:

    level and shape      d^2 = (1/n) (log det A - log det B)^2 + d^2 of the unit-determinant parts
    measurement noise    Wishart null, split-half covariances, block bootstrap by day
    flat charts          tangent-space distances, curvature defects, parallel-transport rotations
    tangent PCA / PGA    at the Frechet mean
    analysis of variance Frechet variance within and between labels
    step series          tangent steps in a common frame and their autocorrelation
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma

from spdcov import airm
from spdcov.rcov import shrink_to_diagonal, to_corr

# ------------------------------------------------------------------ level and shape


def logdet(x: np.ndarray) -> np.ndarray:
    return np.linalg.slogdet(x)[1]


def unit_det(x: np.ndarray) -> np.ndarray:
    """x / det(x)^(1/n)."""
    n = x.shape[-1]
    return x * np.exp(-logdet(x) / n)[..., None, None]


def level_shape_d2(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(level^2, shape^2), both computed directly: (log det A - log det B)^2 / n and the squared
    distance between the unit-determinant parts. Their sum is d^2(A, B)."""
    n = a.shape[-1]
    return (logdet(a) - logdet(b)) ** 2 / n, airm.dist(unit_det(a), unit_det(b)) ** 2


def d2_parts(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Squared distance and its level and shape parts (shape as the remainder, which the identity
    tested in tests/test_diagnostics.py justifies)."""
    n = a.shape[-1]
    d2 = airm.dist(a, b) ** 2
    lev = (logdet(a) - logdet(b)) ** 2 / n
    return {"airm": d2, "level": lev, "shape": np.maximum(d2 - lev, 0.0)}


def vol_corr_parts(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Squared distances that isolate volatilities and correlations. With A = D_A^(1/2) R_A D_A^(1/2):

    corr            d^2(R_A, R_B), which equals d^2(A, D_A^(1/2) R_B D_A^(1/2)): only the correlation changes
    diag            d^2(D_A, D_B) = sum_i log^2(var_B,i / var_A,i)
    diag_level      (sum_i log ratio)^2 / n: the common factor of the variances
    diag_relative   diag - diag_level: relative volatilities
    vol_given_corr  d^2(A, D_B^(1/2) R_A D_B^(1/2)): only the variances change, correlation of A kept

    corr + diag is not d^2(A, B): the split is not orthogonal under the affine-invariant metric.
    """
    n = a.shape[-1]
    va = np.diagonal(a, axis1=-2, axis2=-1)
    vb = np.diagonal(b, axis1=-2, axis2=-1)
    lr = np.log(vb / va)
    s = np.sqrt(vb / va)
    a_newvol = a * s[..., :, None] * s[..., None, :]
    diag = (lr ** 2).sum(-1)
    diag_level = lr.sum(-1) ** 2 / n
    return {"corr": airm.dist(to_corr(a), to_corr(b)) ** 2, "diag": diag, "diag_level": diag_level,
            "diag_relative": diag - diag_level, "vol_given_corr": airm.dist(a, a_newvol) ** 2}


def le_d2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared log-Euclidean distance."""
    return ((airm.logm(a) - airm.logm(b)) ** 2).sum((-1, -2))


def euclid_rel_d2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared relative Euclidean distance ||A - B||_F^2 / (||A||_F ||B||_F) (free of the overall scale)."""
    na = np.sqrt((a * a).sum((-1, -2)))
    nb = np.sqrt((b * b).sum((-1, -2)))
    return ((a - b) ** 2).sum((-1, -2)) / (na * nb)


def spd_mask(x: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    w = np.linalg.eigvalsh(x)
    return w[..., 0] > tol * w[..., -1]


# ------------------------------------------------------------------ measurement noise


def wishart_log_bias(n: int, m: float) -> float:
    """c(n, m) = (E log det W - log det Sigma) / n for W = (1/m) sum_t x_t x_t', x_t ~ N(0, Sigma), m >= n.

    E log det W = log det Sigma + sum_{i=1..n} psi((m - i + 1) / 2) + n log(2 / m). For Sigma = I, E log W = c I,
    and by affine equivariance the Frechet mean of the law of W is exp(c) Sigma for every Sigma.
    """
    i = np.arange(1, n + 1)
    return float(digamma((m - i + 1) / 2).sum() / n + np.log(2.0 / m))


def first_order_noise_d2(n: int, m: float) -> float:
    """E d^2(W1, W2) to first order in 1/m for two independent sample covariances of the same Sigma."""
    return 2.0 * n * (n + 1) / m


def sample_cov(m: int, size: int, rng: np.random.Generator, sigma: np.ndarray | None = None, n: int | None = None,
               shrink: float = 0.0, df: float | None = None, chunk: int = 500) -> np.ndarray:
    """`size` independent matrices (1/m) sum_t x_t x_t' with x_t ~ N(0, sigma) (identity of size n when sigma
    is None), or multivariate Student t with `df` degrees of freedom scaled to covariance sigma."""
    chol = np.eye(n) if sigma is None else np.linalg.cholesky(sigma)
    out = []
    for start in range(0, size, chunk):
        b = min(chunk, size - start)
        z = rng.standard_normal((b, m, chol.shape[0]))
        if df is not None:
            z *= np.sqrt((df - 2) / rng.chisquare(df, (b, m, 1)))
        x = z @ chol.T
        out.append(np.einsum("bti,btj->bij", x, x) / m)
    c = np.concatenate(out)
    return shrink_to_diagonal(c, shrink) if shrink else c


def gaussian_null(m: int, reps: int, rng: np.random.Generator, sigma: np.ndarray | None = None, n: int | None = None,
                  shrink: float = 0.0, extra: bool = False) -> dict[str, np.ndarray]:
    """Squared distances between `reps` pairs of independent Gaussian sample covariances of the same matrix.

    The affine-invariant distance does not depend on sigma when shrink = 0. The log-Euclidean and relative
    Euclidean distances (extra=True) and anything with shrink > 0 do, so pass the sigma of interest.
    """
    a = sample_cov(m, reps, rng, sigma, n, shrink)
    b = sample_cov(m, reps, rng, sigma, n, shrink)
    out = d2_parts(a, b)
    if extra:
        out["logeuclid"] = le_d2(a, b)
        out["euclid_rel"] = euclid_rel_d2(a, b)
    return out


def null_curve(ms, reps: int, rng: np.random.Generator, sigma: np.ndarray | None = None, n: int | None = None,
               shrink: float = 0.0) -> np.ndarray:
    """Mean squared affine-invariant distance of the Gaussian null at each number of returns in ms."""
    return np.array([gaussian_null(int(m), reps, rng, sigma, n, shrink)["airm"].mean() for m in ms])


def effective_returns(noise_d2: float, ms: np.ndarray, curve: np.ndarray) -> float:
    """Number of Gaussian returns whose null has mean squared distance noise_d2 (log-log interpolation
    of a decreasing curve; values outside the grid are extrapolated from the end segments)."""
    lm, lc = np.log(np.asarray(ms, float)), np.log(curve)
    order = np.argsort(lc)
    lm, lc = lm[order], lc[order]
    x = np.log(noise_d2)
    if x <= lc[0]:
        slope = (lm[1] - lm[0]) / (lc[1] - lc[0])
        return float(np.exp(lm[0] + slope * (x - lc[0])))
    if x >= lc[-1]:
        slope = (lm[-1] - lm[-2]) / (lc[-1] - lc[-2])
        return float(np.exp(lm[-1] + slope * (x - lc[-1])))
    return float(np.exp(np.interp(x, lc, lm)))


def window_returns(ret: np.ndarray, window: int) -> np.ndarray:
    """(days, minutes, n) -> (days, k, window, n), the returns behind realized_cov(ret, window)."""
    days, minutes, n = ret.shape
    k = minutes // window
    return ret[:, : k * window].reshape(days, k, window, n)


def split_half(r: np.ndarray, mode: str = "oddeven", rng: np.random.Generator | None = None, shrink: float = 0.0
               ) -> tuple[np.ndarray, np.ndarray]:
    """Two realized covariances from complementary halves of the returns of each window, each rescaled
    to the full window. r has shape (..., m, n).

    oddeven  alternate returns: the two halves see the same slow volatility path
    random   a random balanced split per window (needs rng)
    blocks   first and second half of the window (not a noise null: the true covariance may move)
    """
    m = r.shape[-2]
    h = m // 2
    if mode == "oddeven":
        ra, rb = r[..., 0:2 * h:2, :], r[..., 1:2 * h:2, :]
    elif mode == "blocks":
        ra, rb = r[..., :h, :], r[..., h:2 * h, :]
    elif mode == "random":
        order = np.argsort(rng.random(r.shape[:-1]), axis=-1)[..., None]
        ra = np.take_along_axis(r, order[..., :h, :], axis=-2)
        rb = np.take_along_axis(r, order[..., h:2 * h, :], axis=-2)
    else:
        raise ValueError(mode)
    scale = m / h
    a = scale * np.einsum("...ti,...tj->...ij", ra, ra)
    b = scale * np.einsum("...ti,...tj->...ij", rb, rb)
    if shrink:
        a, b = shrink_to_diagonal(a, shrink), shrink_to_diagonal(b, shrink)
    return a, b


def split_half_cross(a: np.ndarray, b: np.ndarray, i: np.ndarray, j: np.ndarray, fn=d2_parts) -> dict[str, np.ndarray]:
    """fn between half-sample matrices of different windows i and j, averaged over the four half pairings."""
    parts = [fn(a[i], b[j]), fn(b[i], a[j]), fn(a[i], a[j]), fn(b[i], b[j])]
    return {k: sum(p[k] for p in parts) / 4.0 for k in parts[0]}


def day_block_bootstrap(quantities: dict[str, tuple[np.ndarray, np.ndarray]], n_days: int, stat, block: int = 10,
                        n_boot: int = 2000, seed: int = 0) -> dict:
    """Circular block bootstrap over days for statistics of means.

    quantities  name -> (values, day index of each value)
    stat        maps {name: mean} to {statistic: float}
    Returns {statistic: {"value", "lo", "hi", "se"}} with a 95% percentile interval.
    """
    sums = {k: np.bincount(d, weights=v, minlength=n_days) for k, (v, d) in quantities.items()}
    cnts = {k: np.bincount(d, minlength=n_days).astype(float) for k, (v, d) in quantities.items()}
    point = stat({k: sums[k].sum() / cnts[k].sum() for k in sums})
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, (n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None]) % n_days).reshape(n_boot, -1)[:, :n_days]
    boots = [stat({k: sums[k][ix].sum() / cnts[k][ix].sum() for k in sums}) for ix in idx]
    out = {}
    for name, value in point.items():
        b = np.array([x[name] for x in boots])
        lo, hi = np.quantile(b, [0.025, 0.975])
        out[name] = {"value": float(value), "lo": float(lo), "hi": float(hi), "se": float(b.std())}
    return out


# ------------------------------------------------------------------ synthetic data with a known answer


def goe(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Symmetric Gaussian matrices whose n(n+1)/2 orthonormal coordinates (airm.vech) are iid N(0, 1)."""
    return airm.unvech(rng.standard_normal((size, n * (n + 1) // 2)))


def random_spd(n: int, rng: np.random.Generator, cond: float = 100.0) -> np.ndarray:
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    w = np.exp(np.linspace(0.0, np.log(cond), n))
    return (q * w) @ q.T


def synthetic_returns(sigmas: np.ndarray, m: int, rng: np.random.Generator, df: float | None = None,
                      vol_of_vol: float = 0.0, persistence: float = 0.95) -> np.ndarray:
    """Returns (T, m, n) whose window t has integrated covariance exactly sigmas[t] in expectation.

    df           multivariate Student t innovations (one mixing variable per minute), None for Gaussian
    vol_of_vol   standard deviation of an AR(1) log-volatility path inside the window, normalised so that
                 the squared multipliers average one in every window
    """
    t_len, n, _ = sigmas.shape
    z = rng.standard_normal((t_len, m, n))
    if df is not None:
        z *= np.sqrt((df - 2) / rng.chisquare(df, (t_len, m, 1)))
    if vol_of_vol:
        e = rng.standard_normal((t_len, m)) * vol_of_vol * np.sqrt(1 - persistence ** 2)
        h = np.empty((t_len, m))
        h[:, 0] = rng.standard_normal(t_len) * vol_of_vol
        for k in range(1, m):
            h[:, k] = persistence * h[:, k - 1] + e[:, k]
        s2 = np.exp(2 * h)
        z *= np.sqrt(s2 / s2.mean(1, keepdims=True))[..., None]
    chol = np.linalg.cholesky(sigmas)
    return np.einsum("tij,tmj->tmi", chol, z) / np.sqrt(m)


# ------------------------------------------------------------------ flat charts and curvature


def whitened_log(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """logm(base^(-1/2) x base^(-1/2)): Log_base(x) in the orthonormal frame of the tangent space at base."""
    ir = airm.invsqrtm(base)
    return airm.logm(airm.sym(ir @ x @ ir))


def tangent_coords(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Orthonormal coordinates (..., n(n+1)/2) of Log_base(x); Euclidean norm = affine-invariant norm."""
    return airm.vech(whitened_log(x, base))


def euclid_pairwise(v: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    w = v if w is None else w
    d2 = (v ** 2).sum(1)[:, None] + (w ** 2).sum(1)[None] - 2 * v @ w.T
    return np.sqrt(np.maximum(d2, 0.0))


def chart_dist(a: np.ndarray, b: np.ndarray, base: np.ndarray) -> np.ndarray:
    """||Log_base(a) - Log_base(b)||_base: the distance read in the tangent space at base."""
    u, v = whitened_log(a, base), whitened_log(b, base)
    return np.sqrt(((u - v) ** 2).sum((-1, -2)))


def commutator_sq(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """||uv - vu||_F^2. For whitened tangent vectors, -sectional curvature * area^2 = commutator_sq / 4, and
    d^2(Exp(u), Exp(v)) = ||u - v||^2 + commutator_sq / 12 + higher order."""
    c = u @ v - v @ u
    return (c * c).sum((-1, -2))


def transport_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Orthogonal O with whiten_b(transport_{a->b} V) = O whiten_a(V) O', where whiten_p(V) = p^(-1/2) V p^(-1/2).

    O = b^(-1/2) (b a^-1)^(1/2) a^(1/2). O = I when a and b commute.
    """
    ra, ira = airm.sqrtm(a), airm.invsqrtm(a)
    e = ra @ airm.sqrtm(airm.sym(ira @ b @ ira)) @ ira
    return airm.invsqrtm(b) @ e @ ra


def holonomy(a: np.ndarray, b: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Parallel transport of v in T_a around the geodesic triangle a -> b -> c -> a."""
    return airm.transport(c, a, airm.transport(b, c, airm.transport(a, b, v)))


# ------------------------------------------------------------------ tangent PCA and PGA


def tangent_pca(x: np.ndarray, mean: np.ndarray | None = None) -> dict:
    """PCA of the whitened logs at the Frechet mean.

    Returns mean, coords (T, d), eigvals (descending; their sum is the Frechet variance), components (d, n, n)
    as whitened symmetric matrices of unit norm, scores (T, d).
    """
    mean = airm.frechet_mean(x) if mean is None else mean
    w = tangent_coords(x, mean)
    cov = w.T @ w / len(w)
    vals, vecs = np.linalg.eigh(cov)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    return {"mean": mean, "coords": w, "eigvals": vals, "vectors": vecs.T, "components": airm.unvech(vecs.T),
            "scores": w @ vecs}


def pga(w: np.ndarray, k: int = 1, fix_directions: bool = False, max_iter: int = 500) -> dict:
    """Principal geodesic analysis in whitened coordinates at the mean.

    Minimises mean_i d^2(Exp_I(sum_j t_ij V_j), Y_i) with Y_i = expm(unvech(w_i)) over the scores t and (unless
    fix_directions) the k directions V, starting from tangent PCA. With fix_directions the result is the
    tangent-PCA subspace scored with exact geodesic projections.

    Returns directions (k, d) orthonormal, scores (T, k), residual (mean squared distance to the geodesic
    subspace), total (mean squared distance to the mean), tangent_residual (tangent-PCA value of the residual).
    """
    import torch

    t_len, d = w.shape
    n = int((np.sqrt(8 * d + 1) - 1) / 2)
    _, s, vt = np.linalg.svd(w, full_matrices=False)
    v0, t0 = vt[:k], w @ vt[:k].T
    total = float((w ** 2).sum(1).mean())
    basis = torch.tensor(airm.unvech(np.eye(d)))
    y = torch.tensor(airm.expm(airm.unvech(w)))
    v = torch.tensor(v0.copy(), requires_grad=not fix_directions)
    t = torch.tensor(t0.copy(), requires_grad=True)
    params = [t] if fix_directions else [v, t]

    def loss_fn():
        s_mat = torch.einsum("tk,kd,dij->tij", t, v, basis)
        e = torch.linalg.matrix_exp(-0.5 * s_mat)
        z = e @ y @ e
        lam = torch.linalg.eigvalsh(0.5 * (z + z.transpose(-1, -2)))
        return (torch.log(lam) ** 2).sum(-1).mean()

    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        residual = float(loss_fn())
    vn, tn = v.detach().numpy(), t.detach().numpy()
    q, r = np.linalg.qr(vn.T)  # orthonormal basis of the span; scores follow
    sign = np.sign(np.diag(r))
    q, r = q * sign, r * sign[:, None]
    return {"directions": q.T, "scores": tn @ r.T, "residual": residual, "total": total,
            "tangent_residual": float(total - (s[:k] ** 2).sum() / t_len)}


# ------------------------------------------------------------------ analysis of variance


def frechet_anova(x: np.ndarray, labels: np.ndarray, mean: np.ndarray | None = None) -> dict:
    """Frechet variance around the grand mean, within labels (around each label's Frechet mean) and between
    (label means around the grand mean, weighted). explained = 1 - within / total. In a flat space
    total = within + between; with non-positive curvature total >= within + between."""
    mean = airm.frechet_mean(x) if mean is None else mean
    total = float((airm.dist(mean, x) ** 2).mean())
    keys = np.unique(labels)
    means, within_by, counts, between = [], [], [], 0.0
    for key in keys:
        xs = x[labels == key]
        ms = airm.frechet_mean(xs)
        means.append(ms)
        within_by.append(float((airm.dist(ms, xs) ** 2).mean()))
        counts.append(len(xs))
        between += len(xs) * float(airm.dist(mean, ms) ** 2)
    counts = np.array(counts)
    within = float((np.array(within_by) * counts).sum() / counts.sum())
    return {"total": total, "within": within, "between": between / counts.sum(), "explained": 1.0 - within / total,
            "labels": keys, "means": np.array(means), "within_by_label": np.array(within_by), "counts": counts,
            "mean": mean}


def within_variance(x: np.ndarray, labels: np.ndarray) -> float:
    """Pooled Frechet variance around the label means (for permutation tests)."""
    tot = 0.0
    for key in np.unique(labels):
        xs = x[labels == key]
        tot += float((airm.dist(airm.frechet_mean(xs), xs) ** 2).sum())
    return tot / len(x)


# ------------------------------------------------------------------ step series


def trace_autocorr(u: np.ndarray, max_lag: int, keep: np.ndarray | None = None) -> np.ndarray:
    """rho(k) = sum_t <u_t, u_{t+k}> / sum_t <u_t, u_t> for a vector series u (T, d), lags 1..max_lag,
    after removing the mean. keep (T,) restricts the numerator to pairs with keep[t] and keep[t+k]."""
    u = u - u.mean(0)
    keep = np.ones(len(u), bool) if keep is None else keep
    den = (u[keep] ** 2).sum() / keep.sum()
    out = []
    for k in range(1, max_lag + 1):
        ok = keep[:-k] & keep[k:]
        out.append((u[:-k][ok] * u[k:][ok]).sum() / ok.sum() / den)
    return np.array(out)


def steps_chart(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Differences of the tangent coordinates at base: the steps as seen in one flat chart. (T-1, d)."""
    w = tangent_coords(x, base)
    return w[1:] - w[:-1]


def steps_transported(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """V_t = Log_{x_t}(x_{t+1}) parallel transported along the geodesic from x_t to base, in orthonormal
    coordinates at base. (T-1, d)."""
    v = airm.log(x[:-1], x[1:])
    tv = airm.transport(x[:-1], base[None], v)
    ir = airm.invsqrtm(base)
    return airm.vech(airm.sym(ir @ tv @ ir))


def whitened_steps(x: np.ndarray) -> np.ndarray:
    """Omega_t = logm(x_t^(-1/2) x_{t+1} x_t^(-1/2)): V_t in the orthonormal frame at x_t. (T-1, n, n)."""
    return whitened_log(x[1:], x[:-1])


def path_transport_autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation of the steps when a past step is carried to the current point by parallel transport
    along the path of the data itself (the construction in the proposal's forecaster):
    rho(k) = sum_t <Gamma_{t -> t+k} V_t, V_{t+k}>_{x_{t+k}} / sum_t ||V_t||^2."""
    om = whitened_steps(x)
    rot = transport_rotation(x[:-1], x[1:])
    den = (om ** 2).sum()
    cur = om.copy()
    out = []
    for k in range(1, max_lag + 1):
        # cur[t] is V_t expressed at x_{t+k-1}; move it to x_{t+k}
        o = rot[k - 1: k - 1 + len(cur) - 1]
        cur = o @ cur[:-1] @ np.swapaxes(o, -1, -2)
        out.append((cur * om[k:]).sum() / den * (len(om) / len(cur)))
    return np.array(out)


# ------------------------------------------------------------------ the rotation of parallel transport against scale
#
# Whitening a tangent vector at A by A^(-1/2) is parallel transport from A to the identity along the geodesic.
# So Q(A, B) = transport_rotation(A, B), by which "transport from A to B, then whiten at B" differs from "whiten
# at A", is the holonomy of the geodesic triangle (I, A, B): Q = I exactly when A and B commute.
# With B = A^(1/2) exp(Omega) A^(1/2), A^(1/2) exp(Omega / 2) = B^(1/2) Q (polar decomposition), and to first
# order in Omega, exactly in A:
#       Q = exp(K),   K_ij = (1/2) tanh((l_i - l_j) / 4) Omega_ij   in the eigenbasis of A, l = log eigenvalues of A.
# Only the off-diagonal part of Omega in the eigenbasis of A (the part that rotates the eigenvectors of A) turns
# the frame; the diagonal part (same eigenvectors, other eigenvalues; it contains the level) does not. For A close
# to the identity K = [log A, Omega] / 8, the small-triangle formula of the curvature R(u, v)w = -[[u, v], w] / 4.


def rotation_angles(q: np.ndarray) -> np.ndarray:
    """Rotation angles (radians, in [0, pi]) of orthogonal matrices q (..., n, n), largest first: the absolute
    arguments of the eigenvalues (each angle of a rotation plane appears twice)."""
    ang = np.abs(np.angle(np.linalg.eigvals(q)))
    return -np.sort(-ang, axis=-1)


def rotation_size(q: np.ndarray) -> np.ndarray:
    """||Q - I||_F / sqrt(2n). Zero for the identity; one when tr Q = 0, the average for a rotation drawn at
    random. For a small rotation exp(K) it is ||K||_F / sqrt(2n)."""
    n = q.shape[-1]
    d = q - np.eye(n)
    return np.sqrt((d * d).sum((-1, -2)) / (2 * n))


def skew_part(q: np.ndarray) -> np.ndarray:
    """(Q - Q') / 2: the generator of a small rotation, to second order."""
    return 0.5 * (q - np.swapaxes(q, -1, -2))


def displacement_parts(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """The displacement from a to b, Omega = logm(a^-1/2 b a^-1/2), split in the eigenbasis of a.

    d2             ||Omega||^2 = d^2(a, b)
    level          (tr Omega)^2 / n                      a common factor on all variances
    commuting      sum_i Omega_ii^2 - level              same eigenvectors as a, other eigenvalues
    rotating       sum_{i != j} Omega_ij^2               the part that turns the eigenvectors of a
    rotating_eff   sum_{i != j} tanh^2((l_i - l_j) / 4) Omega_ij^2   the part of `rotating` that turns the whitening
                                                         frame (nearly equal eigenvalues of a do not count)
    k_norm         ||K||_F of the first-order generator: (1/2) sqrt(rotating_eff)
    k_angle        largest rotation angle of exp(K) (spectral norm of K)
    level + commuting + rotating = d2. Not symmetric in (a, b).
    """
    n = a.shape[-1]
    la, ua = np.linalg.eigh(a)
    half = ua / np.sqrt(la)[..., None, :]                      # a^(-1/2) = half half'
    z = airm.sym(np.swapaxes(half, -1, -2) @ b @ half)         # U' a^(-1/2) b a^(-1/2) U
    lz, uz = np.linalg.eigh(z)
    om = (uz * np.log(lz)[..., None, :]) @ np.swapaxes(uz, -1, -2)   # Omega in the eigenbasis of a
    diag = np.diagonal(om, axis1=-2, axis2=-1)
    total = (om * om).sum((-1, -2))
    level = diag.sum(-1) ** 2 / n
    diag2 = (diag * diag).sum(-1)
    lg = np.log(la)
    w = np.tanh((lg[..., :, None] - lg[..., None, :]) / 4)
    k = 0.5 * w * om
    k2 = (k * k).sum((-1, -2))
    return {"d2": total, "level": level, "commuting": np.maximum(diag2 - level, 0.0), "rotating": np.maximum(total - diag2, 0.0),
            "rotating_eff": 4 * k2, "k_norm": np.sqrt(k2), "k_angle": np.linalg.norm(k, 2, axis=(-2, -1))}


def spectral_parts(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """The squared distance split by what changes, symmetric in a and b and defined for any displacement:

        level      (log det b - log det a)^2 / n
        commuting  sum_i (log lambda_i(b) - log lambda_i(a))^2 - level, eigenvalues in order: the squared distance from
                   a to the matrix with the eigenvectors of a and the eigenvalues of b, less the level
        rotating   the remainder d^2 - sum_i (...)^2 >= 0 (the distance is at least the distance between the ordered
                   log-spectra), zero iff a and b have common eigenvectors with eigenvalues in the same order

    For a small displacement at a base point with distinct eigenvalues these are the parts of displacement_parts.
    Unlike those they do not depend on how eigenvectors are chosen inside nearly equal eigenvalues."""
    n = a.shape[-1]
    la, lb = np.log(np.linalg.eigvalsh(a)), np.log(np.linalg.eigvalsh(b))
    d2 = airm.dist(a, b) ** 2
    spec = ((lb - la) ** 2).sum(-1)
    level = (lb - la).sum(-1) ** 2 / n
    return {"d2": d2, "level": level, "commuting": spec - level, "rotating": np.maximum(d2 - spec, 0.0), "spectrum_excess": spec - d2}


def generic_rotating_eff_share(base: np.ndarray) -> float:
    """Expected rotating_eff / d2 of a displacement drawn uniformly over directions of the tangent space at base:
    sum_{i<j} tanh^2((l_i - l_j) / 4) / (n(n+1)/2). Its ceiling, for well separated eigenvalues, is (n-1)/(n+1)."""
    lg = np.log(np.linalg.eigvalsh(base))
    n = len(lg)
    w = np.tanh((lg[:, None] - lg[None, :]) / 4)
    return float((w[np.triu_indices(n, 1)] ** 2).sum() / (n * (n + 1) / 2))


def generic_rotation_curve(base: np.ndarray, dists: np.ndarray, reps: int, rng: np.random.Generator,
                           shape_only: bool = False) -> dict[str, np.ndarray]:
    """Exact rotation Q(base, B) for B at distance d from base in a direction drawn uniformly (shape_only: without
    the level direction): mean largest angle (radians), rms and mean relative size, for each d in dists."""
    n = base.shape[-1]
    root = airm.sqrtm(base)
    g = goe(n, reps, rng)
    if shape_only:
        g = g - np.trace(g, axis1=-2, axis2=-1)[:, None, None] * np.eye(n) / n
    g /= np.sqrt((g * g).sum((-1, -2)))[:, None, None]
    out = {"dist": np.asarray(dists, float), "angle": [], "angle_median": [], "size_rms": [], "size_mean": [], "share_rotating": [],
           "share_commuting": []}
    for d in out["dist"]:
        b = airm.sym(root @ airm.expm(d * g) @ root)
        q = transport_rotation(np.broadcast_to(base, b.shape), b)
        ang, size = rotation_angles(q)[:, 0], rotation_size(q)
        sp = spectral_parts(np.broadcast_to(base, b.shape), b)
        out["share_rotating"].append(sp["rotating"].mean() / sp["d2"].mean())
        out["share_commuting"].append(sp["commuting"].mean() / sp["d2"].mean())
        out["angle"].append(ang.mean())
        out["angle_median"].append(np.median(ang))
        out["size_rms"].append(np.sqrt((size ** 2).mean()))
        out["size_mean"].append(size.mean())
    return {k: np.asarray(v) for k, v in out.items()}


def holonomy_rotation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Orthogonal H with whiten_a(holonomy(a, b, c, V)) = H whiten_a(V) H': transport around a -> b -> c -> a in
    the whitened frame at a. H = Q(c, a) Q(b, c) Q(a, b)."""
    return transport_rotation(c, a) @ transport_rotation(b, c) @ transport_rotation(a, b)


def holonomy_small_triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Generator of the holonomy of a small triangle from the commutator of its two edge vectors at a:
    H = exp(K) with K = [u, v] / 8, u = whitened Log_a(b), v = whitened Log_a(c) (H as in holonomy_rotation: the
    loop a -> b -> c -> a acting on whitened vectors at a)."""
    u, v = whitened_log(b, a), whitened_log(c, a)
    return (u @ v - v @ u) / 8


def frechet_means_batched(x: np.ndarray, weights: np.ndarray | None = None, tol: float = 1e-9, max_iter: int = 200,
                          chunk: int = 20000, floor: float = 1e-6) -> np.ndarray:
    """Frechet mean of each stack: x (P, L, n, n) -> (P, n, n), weights (P, L) (zero weight = left out; such a
    matrix may be anything positive definite). The fixed-point iteration of airm.frechet_mean with a damped step
    (needed for stacks of a few matrices far apart, where the unit step oscillates). Stops when the
    largest step is below tol, or when it is below floor and no longer shrinking (ill-conditioned matrices: the
    step cannot go below the rounding error of the matrix roots)."""
    p_len, l_len = x.shape[:2]
    w = np.full((p_len, l_len), 1.0 / l_len) if weights is None else weights / weights.sum(1, keepdims=True)
    out = np.empty((p_len,) + x.shape[2:])
    step = max(1, chunk // l_len)
    for s0 in range(0, p_len, step):
        xs, ws = x[s0:s0 + step], w[s0:s0 + step]
        m = airm.expm(np.einsum("pl,plij->pij", ws, airm.logm(xs)))
        prev, prev_each, t = np.inf, np.full(len(xs), np.inf), np.ones(len(xs))
        for _ in range(max_iter):
            r, ir = airm.sqrtm(m), airm.invsqrtm(m)
            g = np.einsum("pl,plij->pij", ws, airm.logm(airm.sym(ir[:, None] @ xs @ ir[:, None])))
            each = np.sqrt((g * g).sum((-1, -2)))
            # a few matrices far apart: the unit step overshoots (the Hessian of the Frechet function exceeds one
            # where the curvature is felt), so the step of a stack is halved whenever its gradient did not shrink
            t = np.where(each > 0.9 * prev_each, 0.5 * t, t)
            m = airm.sym(r @ airm.expm(t[:, None, None] * g) @ r)
            gmax = each.max()
            if gmax < tol or (gmax < floor and gmax > 0.5 * prev):
                break
            prev, prev_each = gmax, each
        else:
            raise RuntimeError(f"Frechet means did not converge (largest step {gmax:.2e})")
        out[s0:s0 + step] = m
    return out


def local_means(x: np.ndarray, length: int, stride: int, ok: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Frechet means of the blocks x[t : t + length] for t = 0, stride, 2 stride, ... -> (starts, means).
    ok (T,) marks the matrices to use (the others are left out of their blocks)."""
    starts = np.arange(0, len(x) - length + 1, stride)
    if length == 1 and ok is None:
        return starts, x[starts]
    idx = starts[:, None] + np.arange(length)[None]
    if ok is None:
        return starts, frechet_means_batched(x[idx])
    xs = np.where(ok[:, None, None], x, np.eye(x.shape[-1]))
    w = ok[idx].astype(float)
    w[w.sum(1) == 0] = 1.0  # a block with nothing to use: its mean is meaningless and must be masked by the caller
    return starts, frechet_means_batched(xs[idx], w)


def chart_defect_parts(a: np.ndarray, b: np.ndarray, base: np.ndarray) -> dict[str, np.ndarray]:
    """Distance between a and b in the flat chart at base against the affine-invariant distance, and what the
    second-order formula attributes the difference to. With u, v the whitened logs of a, b at base, delta = v - u
    and mid = (u + v) / 2 (eigenvalues mu_i):  d^2 - chart^2 = ||[u, v]||^2 / 12 = sum_{i != j} (mu_i - mu_j)^2
    delta_ij^2 / 12 in the eigenbasis of mid. Only the part of delta that turns the eigenvectors of the midpoint
    counts, weighted by the eigenvalue gaps of the midpoint (how far, and how anisotropically, the pair sits from
    the base point of the chart).

    d, chart, rel_defect = 1 - chart^2 / d^2, predicted = ||[u, v]||^2 / (12 d^2),
    rotating = sum_{i != j} delta_ij^2 / ||delta||^2 (share of the chart displacement that turns the eigenvectors
    of the midpoint), level = (tr delta)^2 / (n ||delta||^2), gap2 = the weighted mean of (mu_i - mu_j)^2 over the
    rotating part, so that predicted = rotating * gap2 / 12 * chart^2 / d^2.
    """
    n = a.shape[-1]
    u, v = whitened_log(a, base), whitened_log(b, base)
    delta, mid = v - u, 0.5 * (u + v)
    d2 = airm.dist(a, b) ** 2
    c2 = (delta * delta).sum((-1, -2))
    mu, um = np.linalg.eigh(mid)
    dm = np.swapaxes(um, -1, -2) @ delta @ um
    diag = np.diagonal(dm, axis1=-2, axis2=-1)
    off2 = np.maximum(c2 - (diag * diag).sum(-1), 0.0)
    gaps = (mu[..., :, None] - mu[..., None, :]) ** 2
    comm2 = (gaps * dm * dm).sum((-1, -2))
    return {"d": np.sqrt(d2), "chart": np.sqrt(c2), "rel_defect": 1 - c2 / d2, "predicted": comm2 / (12 * d2),
            "rotating": off2 / c2, "level": np.trace(delta, axis1=-2, axis2=-1) ** 2 / (n * c2),
            "gap2": comm2 / np.maximum(off2, 1e-300)}
