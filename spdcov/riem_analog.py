"""Analog forecasting with transported steps.

For the target index t let G_t be a base point known at t-1: the last matrix S_{t-1} (base "last") or a smoothed
level (base "ewma": the exponential of the EWMA of the matrix logs up to t-1). Every earlier index s has its own
base point G_s and the step it then took, V_s = Log_{G_s}(S_s) (for base "last" this is the step from S_{s-1} to
S_s; for base "ewma" it is the forecast error of the smoother, as a tangent vector at the level).

    1. neighbours: the k earlier indices s <= t-1-gap whose base points are nearest to G_t in the affine-invariant
       distance (candidates preselected by the distance of matrix logs, then exact distances);
    2. each step V_s is brought from T_{G_s} to T_{G_t};
    3. kernel-weighted average A_t (Gaussian in the distance, bandwidth = distance of the k-th neighbour);
    4. forecast Exp_{G_t}(c A_t), with the scalar c fitted by least squares on the training rows.

Step 2 is where the tangent spaces must be identified, and the three modes differ only there:

    "transport"  parallel transport along the geodesic from G_s to G_t (in whitened coordinates the rotation
                 W -> Q W Q', Q = M^-1/2 G_t^-1/2 G_s^1/2 with M = G_t^-1/2 G_s G_t^-1/2);
    "none"       the whitened step G_s^-1/2 V_s G_s^-1/2 is used as it is at G_t;
    "le"         the log-Euclidean chart: logm(S_s) - logm(G_s), added to logm(G_t).

Neighbours and weights are the same in the three modes, so differences between them are differences of step 2.
The pool of an index t is every earlier index (not only the training block), which uses no information from t on.
k (and the weight of the smoother for base "ewma") are chosen on the validation block.
"""
from __future__ import annotations

import numpy as np

from spdcov import airm
from spdcov.airm import expm, logm, sym
from spdcov.riem_models import Ctx, Model, _t, roots

MODES = ("transport", "none", "le")


def analog_features(ctx: Ctx, base: str, alpha: float | None, ks: tuple, gap: int, pre: int | None = None, block: int = 64) -> dict:
    """Base points, steps, and the analog means A[mode][j, t] for k = ks[j]; rows with fewer than max(ks)
    candidates have A = 0 and valid = False. Also the mean size of the rotation between base points."""
    cov, T, n = ctx.cov, ctx.T, ctx.n
    G = np.empty_like(cov)
    G[0] = cov[0]
    G[1:] = cov[:-1] if base == "last" else ctx.levels(alpha, "le")[:-1]
    r, ir = roots(G)
    lg = logm(G)
    W = logm(sym(ir @ cov @ ir))                              # step at s in the whitened frame of G_s (uses cov[s])
    D = ctx.logs - lg
    kmax = max(ks)
    pre = None if pre is None else max(pre, kmax)
    flat = lg.reshape(T, -1)
    sq = (flat ** 2).sum(1)
    A = {m: np.zeros((len(ks), T, n, n)) for m in MODES}
    valid = np.zeros(T, bool)
    rot = np.full(T, np.nan)
    dist_k = np.full((len(ks), T), np.nan)
    first = gap + 1 + kmax                                    # candidates of t are s = 1 .. t-1-gap
    for b0 in range(first, T, block):
        tt = np.arange(b0, min(b0 + block, T))
        ncand = tt - 1 - gap                                  # number of candidates of each target (s = 1..ncand)
        smax = int(ncand.max())
        cand = np.arange(1, smax + 1)
        d2 = sq[tt, None] + sq[None, cand] - 2 * flat[tt] @ flat[cand].T
        d2[cand[None, :] > ncand[:, None]] = np.inf
        m = min(pre or smax, smax)
        if m < smax:
            part = np.argpartition(d2, m - 1, axis=1)[:, :m]
        else:
            part = np.broadcast_to(np.arange(smax), (len(tt), smax))
        s = cand[part]                                        # (B, m)
        ok = np.take_along_axis(d2, part, 1) < np.inf
        M = sym(ir[tt][:, None] @ G[s] @ ir[tt][:, None])     # (B, m, n, n)
        w, U = np.linalg.eigh(M)
        d = np.sqrt((np.log(w) ** 2).sum(-1))
        d[~ok] = np.inf
        order = np.argsort(d, axis=1)[:, :kmax]
        s = np.take_along_axis(s, order, 1)                   # (B, kmax) nearest first
        d = np.take_along_axis(d, order, 1)
        w = np.take_along_axis(w, order[:, :, None], 1)
        U = np.take_along_axis(U, order[:, :, None, None], 1)
        Q = (U / np.sqrt(w)[:, :, None, :]) @ _t(U) @ ir[tt][:, None] @ r[s]
        X = {"transport": sym(Q @ W[s] @ _t(Q)), "none": W[s], "le": D[s]}
        rot[tt] = np.sqrt(((Q - np.eye(n)) ** 2).sum((-1, -2))).mean(1) / np.sqrt(2 * n)
        for j, k in enumerate(ks):
            h = np.maximum(d[:, k - 1], 1e-12)[:, None]
            kw = np.exp(-0.5 * (d[:, :k] / h) ** 2)
            kw /= kw.sum(1, keepdims=True)
            dist_k[j, tt] = d[:, k - 1]
            for mode in MODES:
                A[mode][j, tt] = np.einsum("bk,bkij->bij", kw, X[mode][:, :k])
        valid[tt] = np.isfinite(d[:, kmax - 1])
    for mode in MODES:
        A[mode][:, ~valid] = 0.0
    return {"G": G, "r": r, "ir": ir, "lg": lg, "W": W, "D": D, "A": A, "valid": valid, "rot": rot, "dist_k": dist_k}


class Analog(Model):
    own_loss = "airm"

    def __init__(self, mode: str = "transport", base: str = "ewma", ks: tuple = (10, 30, 100), alphas: tuple = (0.08, 0.18, 0.35),
                 gap_days: float = 5, pre: int | None = 300, **kw):
        super().__init__(**kw)
        assert mode in MODES and base in ("last", "ewma")
        self.mode, self.base, self.ks, self.gap_days, self.pre = mode, base, tuple(ks), gap_days, pre
        self.alphas = tuple(alphas) if base == "ewma" else (None,)

    def gap(self, ctx: Ctx) -> int:
        return int(round(self.gap_days * ctx.per_day))

    def warm(self, ctx):
        return 2

    def grid(self, ctx):
        return [{"alpha": a, "k": k} for a in self.alphas for k in self.ks]

    def feats(self, ctx: Ctx, alpha) -> dict:
        key = ("analog", self.base, alpha, self.ks, self.gap(ctx), self.pre)
        return ctx.get(key, lambda: analog_features(ctx, self.base, alpha, self.ks, self.gap(ctx), self.pre))

    def fit_core(self, ctx, rows, h):
        f = self.feats(ctx, h["alpha"])
        j = self.ks.index(h["k"])
        rows = rows[f["valid"][rows]]
        a = f["A"][self.mode][j, rows]
        y = (f["D"] if self.mode == "le" else f["W"])[rows]
        den = float((a * a).sum())
        c = float((a * y).sum() / den) if den > 0 else 0.0
        return {"c": float(np.clip(c, 0.0, 2.0)), "c_raw": c, "j": j, "n_rows": int(len(rows)),
                "r2": float(1 - ((y - c * a) ** 2).sum() / (y ** 2).sum()) if len(rows) else 0.0}

    def predict_core(self, ctx, params, idx):
        f = self.feats(ctx, params["h"]["alpha"])
        a = params["c"] * f["A"][self.mode][params["j"], idx]
        if self.mode == "le":
            return expm(f["lg"][idx] + a)
        r = f["r"][idx]
        return sym(r @ expm(a) @ r)

    def coef(self, params):
        return {"c": params["c"], "c_raw": params["c_raw"], "r2": params["r2"]}

    def diagnostics(self, ctx, params, idx):
        f = self.feats(ctx, params["h"]["alpha"])
        return {"rot_rel": float(np.nanmean(f["rot"][idx])), "dist_k": float(np.nanmean(f["dist_k"][params["j"], idx])),
                "step_norm": float(np.sqrt((f["W"][idx] ** 2).sum((-1, -2))).mean()),
                "analog_norm": float(np.sqrt((f["A"][self.mode][params["j"], idx] ** 2).sum((-1, -2))).mean())}
