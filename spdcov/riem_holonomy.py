"""Holonomy of closed geodesic polygons of SPD matrices under the affine-invariant metric, and an exponential
smoother whose weight is conditioned on a causal feature (used to test whether holonomy carries information).

In whitened coordinates (W = S^-1/2 V S^-1/2 for V in T_S) parallel transport along the geodesic from A to B is
W -> Q W Q' with the rotation Q = B^-1/2 A^1/2 (A^-1/2 B A^-1/2)^1/2. Transport around a closed polygon
p_0 -> p_1 -> ... -> p_{L-1} -> p_0 is therefore one rotation H = Q(p_{L-1}, p_0) ... Q(p_0, p_1) of the whitened
tangent space at p_0. In any flat chart H is the identity. For a small triangle with sides U, V at p_0 (whitened),
H = exp(K) with K close to [U, V] / 8 up to sign (curvature R(U, V)W = -(1/4)[[U, V], W], area one half), so the
size of H measures how far the changes of covariance are from commuting. A common factor (the level) commutes
with everything and contributes nothing.
"""
from __future__ import annotations

import numpy as np

from spdcov import airm
from spdcov.airm import expm, logm, sym
from spdcov.riem_models import Ctx, Model, _t, roots

__all__ = ["rotation", "loop_rotation", "angle_norm", "skew_part", "triangle_features", "cycle_holonomy",
           "reordered_path", "path_frames", "CondEWMA"]


def rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Q with whiten_b(transport_{a -> b} V) = Q whiten_a(V) Q'."""
    ra, ira = roots(a)
    _, irb = roots(b)
    return irb @ ra @ airm.sqrtm(sym(ira @ b @ ira))


def loop_rotation(p: np.ndarray) -> np.ndarray:
    """p (..., L, n, n): the rotation of the whitened tangent space at p[..., 0] by parallel transport around the
    closed polygon p_0 -> p_1 -> ... -> p_{L-1} -> p_0."""
    L = p.shape[-3]
    h = rotation(p[..., 0, :, :], p[..., 1, :, :])
    for i in range(1, L):
        h = rotation(p[..., i, :, :], p[..., (i + 1) % L, :, :]) @ h
    return h


def angle_norm(h: np.ndarray) -> np.ndarray:
    """sqrt(sum of squared rotation angles) of a rotation (each plane counted once) = ||logm H||_F / sqrt(2)."""
    ang = np.angle(np.linalg.eigvals(h))
    return np.sqrt((ang ** 2).sum(-1) / 2)


def skew_part(h: np.ndarray) -> np.ndarray:
    """(H - H') / 2: the generator of the rotation to second order in the angle."""
    return 0.5 * (h - _t(h))


def triangle_features(cov: np.ndarray) -> dict:
    """Features of the triangle (S_{t-2}, S_{t-1}, S_t), all functions of cov[:t+1]; rows t < 2 are NaN.

    theta   angle norm of the holonomy around the triangle
    comm    ||[U, V]||_F / (8 sqrt(2)) with U, V the whitened logs of S_{t-2} and S_t at S_{t-1}: the value of
            theta for a small triangle (curvature times area; the rotation is exp([U, V] / 8) up to sign)
    ncomm   ||[U, V]||_F / (||U|| ||V||): how far the two steps are from commuting, free of their sizes
    d1, d0  lengths of the steps S_{t-1} -> S_t and S_{t-2} -> S_{t-1};  chord  distance S_{t-2} to S_t
    K       skew part of the holonomy rotation, in the whitened frame at S_t (base point S_t)
    """
    T, n = cov.shape[:2]
    out = {k: np.full(T, np.nan) for k in ("theta", "comm", "ncomm", "d1", "d0", "chord")}
    K = np.zeros((T, n, n))
    if T < 3:
        return {**out, "K": K}
    a, b, c = cov[:-2], cov[1:-1], cov[2:]
    h = loop_rotation(np.stack([c, a, b], axis=1))        # based at S_t: S_t -> S_{t-2} -> S_{t-1} -> S_t
    out["theta"][2:] = angle_norm(h)
    K[2:] = skew_part(h)
    _, irb = roots(b)
    u = logm(sym(irb @ a @ irb))
    v = logm(sym(irb @ c @ irb))
    cm = u @ v - v @ u
    cn = np.sqrt((cm ** 2).sum((-1, -2)))
    nu, nv = np.sqrt((u ** 2).sum((-1, -2))), np.sqrt((v ** 2).sum((-1, -2)))
    out["comm"][2:] = cn / (8 * np.sqrt(2))
    out["ncomm"][2:] = cn / (nu * nv)
    out["d0"][2:], out["d1"][2:] = nu, nv
    out["chord"][2:] = airm.dist(a, c)
    return {**out, "K": K}


def cycle_holonomy(cov: np.ndarray, starts: np.ndarray, L: int) -> np.ndarray:
    """Angle norm of the holonomy around the polygon cov[s], cov[s+1], ..., cov[s+L] (closed by the geodesic from
    the last point back to the first), for every s in `starts` with s + L < len(cov) (NaN otherwise)."""
    out = np.full(len(starts), np.nan)
    ok = starts + L < len(cov)
    p = np.stack([cov[starts[ok] + i] for i in range(L + 1)], axis=1)
    out[ok] = angle_norm(loop_rotation(p))
    return out


def path_frames(p: np.ndarray) -> np.ndarray:
    """Steps of the path p (..., L+1, n, n) carried back to the whitened frame at p_0 by parallel transport along
    the path: W~_i = P_i' W_i P_i with W_i the whitened log step at p_i and P_i = Q_{i-1} ... Q_0."""
    L = p.shape[-3] - 1
    n = p.shape[-1]
    P = np.broadcast_to(np.eye(n), p.shape[:-3] + (n, n)).copy()
    out = []
    for i in range(L):
        a, b = p[..., i, :, :], p[..., i + 1, :, :]
        _, ira = roots(a)
        w = logm(sym(ira @ b @ ira))
        out.append(sym(_t(P) @ w @ P))
        P = rotation(a, b) @ P
    return np.stack(out, axis=-3)


def reordered_path(p0: np.ndarray, steps: np.ndarray, order) -> np.ndarray:
    """The path from p0 (..., n, n) that takes the steps (..., L, n, n) (given in the whitened frame at p0, as
    returned by path_frames) in the given order, each carried along the new path by parallel transport.
    With the original order this reproduces the original path."""
    n = p0.shape[-1]
    P = np.broadcast_to(np.eye(n), p0.shape).copy()
    pts = [p0]
    cur = p0
    for i in order:
        w = sym(P @ steps[..., i, :, :] @ _t(P))
        r, _ = roots(cur)
        nxt = sym(r @ expm(w) @ r)
        P = rotation(cur, nxt) @ P
        pts.append(nxt)
        cur = nxt
    return np.stack(pts, axis=-3)


# ---------------------------------------------------------------------------------------------- conditioned smoother

def _coin(T: int) -> np.ndarray:
    return np.random.default_rng(12345).random(T)


class CondEWMA(Model):
    """Log-Euclidean EWMA whose weight depends on a causal feature x_t (a function of cov[:t+1]):

        L_t = (1 - a_t) L_{t-1} + a_t logm(S_t),  a_t = a_hi if x_t > c else a_lo,   F[t+1] = expm(L_t)

    c is the median of x on the training rows; (a_lo, a_hi) are chosen on the validation block (the grid contains
    a_lo = a_hi, the plain EWMA). feature: "hol" (holonomy angle of the last triangle), "step" (length of the last
    step), "ncomm" (normalised commutator of the last two steps), "coin" (a fixed random sequence: a placebo that
    shows what the larger grid alone buys), "none" (plain EWMA on the same grid of weights).
    """
    own_loss = "logeuclid"
    ALPHAS = (0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5)

    def __init__(self, feature: str, alphas=None, **kw):
        super().__init__(**kw)
        self.feature, self.alphas = feature, tuple(self.ALPHAS if alphas is None else alphas)

    def grid(self, ctx):
        if self.feature == "none":
            return [{"lo": a, "hi": a} for a in self.alphas]
        return [{"lo": a, "hi": b} for a in self.alphas for b in self.alphas]

    def warm(self, ctx):
        return 3

    def x(self, ctx: Ctx) -> np.ndarray:
        if self.feature == "coin":
            return ctx.get("coin", lambda: _coin(ctx.T))
        if self.feature == "none":
            return np.zeros(ctx.T)
        f = ctx.get("triangle", lambda: triangle_features(ctx.cov))
        return {"hol": f["theta"], "step": f["d1"], "ncomm": f["ncomm"]}[self.feature]

    def _levels(self, ctx, thr: float) -> np.ndarray:
        def build():
            g = self.grid(ctx)
            lo = np.array([h["lo"] for h in g])[:, None, None]
            hi = np.array([h["hi"] for h in g])[:, None, None]
            x = np.nan_to_num(self.x(ctx), nan=-np.inf)
            logs = ctx.logs
            out = np.empty((len(g),) + logs.shape)
            m = np.broadcast_to(logs[0], out[:, 0].shape).copy()
            out[:, 0] = m
            for t in range(1, ctx.T):
                a = hi if x[t] > thr else lo
                m = (1 - a) * m + a * logs[t]
                out[:, t] = m
            return out
        return ctx.get(("condewma", self.feature, self.alphas, round(float(thr), 12)), build, fold=True)

    def fit_core(self, ctx, rows, h):
        thr = float(np.median(self.x(ctx)[rows - 1])) if self.feature != "none" else 0.0   # x of the last observed matrix
        return {"ig": self.grid(ctx).index(h), "thr": thr}

    def predict_core(self, ctx, params, idx):
        return expm(self._levels(ctx, params["thr"])[params["ig"], idx - 1])

    def coef(self, params):
        return {"thr": params["thr"]}
