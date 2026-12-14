"""Longer horizons (amendment A11): forecasts of the mean daily realised covariance of the next h trading days.

Setting. A daily series S_0 .. S_{T-1} (one matrix per day). For a horizon h the target at origin t is

    Y_t^h = (S_{t+1} + ... + S_{t+h}) / h,

the realised covariance of the period per day. A forecast F_t^h uses S_0 .. S_t (the close of day t) and quantities
fitted on the training span of its fold. Folds are the project's (200 training days, 20-day test blocks, expanding):
for the fold whose test block starts on day d,

    test origins      the test days t of the fold with t + h <= T - 1
    training origins  u = BURN .. d - 1 - h  (the target of u ends on day u + h <= d - 1, the last training day)
    validation block  the last VAL training origins; a hyperparameter (a half-life) is chosen by mean Stein loss
                      there, with parameters fitted on the training origins whose target ends at or before the
                      first validation origin; then everything is refitted on all training origins.

Arrays of forecasts have shape (T, n, n), indexed by the ORIGIN t (NaN where no forecast is made). This differs
from the one-step files of the project (indexed by the target); see experiments/r3_hor_final.py.

Losses of a forecast F against a target Y (both n x n, D = diagonal of variances, R = correlation matrix):

    stein      tr(F^-1 Y) - log det(F^-1 Y) - n                                        (primary)
    frob       ||F - Y||_F^2
    corr part  stein(D_Y^1/2 R_F D_Y^1/2, Y) = stein(R_F, R_Y): the forecast with its variances replaced by the
               target's; depends on the forecast through R_F only
    var part   stein(D_F^1/2 R_Y D_F^1/2, Y) = sum_ij (R_Y^-1 o R_Y)_ij q_i q_j - sum_i log q_i^2 - n with
               q_i^2 = Y_ii / F_ii: the forecast with its correlation matrix replaced by the target's; depends on
               the forecast through its variances only
    qvar       sum_i (q_i^2 - log q_i^2 - 1): the sum of the univariate QLIKE losses of the variances
The two parts do not add up to the Stein loss (the split is not orthogonal).

Nothing here loads a series by itself except `daily_series`; the experiments decide which names are allowed.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from spdcov import airm
from spdcov import base_models as bm
from spdcov import diagnostics as dg
from spdcov import eigframe as ef
from spdcov import evaluate as ev
from spdcov import robust as rb
from spdcov.data import SIX, CovSeries

HORIZONS = (1, 5, 20)
HL = (1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 20.0, 32.0, 50.0, 80.0, 130.0)   # half-lives in days offered to every smoother
LAGS = (1, 5, 22)                                                      # HAR averaging lengths in days
BURN = 21                                                              # first origin with a 22-day mean
VAL = 60                                                               # validation block: the last 60 training origins
RATES = (1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015)                      # gains of the bank (spdcov.robust)
W_MAX = 1.5                                                            # upper bound of a reversion weight (1 = no reversion)
TINY = 1e-300


def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


# ---------------------------------------------------------------------------------------------- series and targets

def split_six(name: str) -> tuple[str, bool]:
    """`tick_daily@six` -> ("tick_daily", True): the six-asset principal submatrix (spdcov.data.SIX) of a daily series."""
    return (name[:-4], True) if name.endswith("@six") else (name, False)


def sub_assets(x: np.ndarray, roots: list[str], keep: list[str]) -> np.ndarray:
    idx = [list(roots).index(r) for r in keep]
    return x[..., idx, :][..., :, idx]


def daily_series(name: str) -> CovSeries:
    """A daily series by name: any one-window-per-day name of spdcov.data.standard_series, or `<name>@six` for the
    principal submatrix of the six roots of the six-asset panel (BTC 6E CL GC ZC ES; the roots of `tick_six35`)."""
    from spdcov.data import standard_series
    base, six = split_six(name)
    s = standard_series(base)
    if s.per_day != 1:
        raise ValueError(f"{name}: not a daily series ({s.per_day} windows per day)")
    if six:
        s = CovSeries(sub_assets(s.cov, s.roots, SIX), s.day, s.slot, s.dates, list(SIX), s.window, s.step, s.shrink, label=name)
    return s


def targets(cov: np.ndarray, h: int) -> np.ndarray:
    """Y (T, ...): Y[t] = mean of cov[t+1 .. t+h]; NaN where t + h > T - 1."""
    t_n = len(cov)
    y = np.full(cov.shape, np.nan)
    if t_n > h:
        cs = np.concatenate([np.zeros_like(cov[:1]), np.cumsum(cov, 0)])
        y[: t_n - h] = (cs[h + 1: t_n + 1] - cs[1: t_n - h + 1]) / h
    return y


def fold_origins(folds, t_n: int, h: int, burn: int = BURN, val: int = VAL) -> list[dict]:
    """Per fold: d (first test day), train / fit / val / test origins (see the module text)."""
    out = []
    for f in folds:
        d = int(f.test[0])
        tr = np.arange(burn, d - h)
        if len(tr) < 30:
            raise ValueError(f"fold starting on day {d}: {len(tr)} training origins at horizon {h}")
        nv = min(val, len(tr) // 3)
        va = tr[-nv:]
        fit = tr[tr + h <= va[0]]
        if len(fit) < 20:                      # a short training span: validate on the last third without the gap
            fit = tr[tr < va[0]]
        out.append({"d": d, "train": tr, "fit": fit, "val": va, "test": f.test[f.test + h <= t_n - 1]})
    return out


def test_origins(folds, t_n: int, h: int) -> np.ndarray:
    return np.concatenate([f.test[f.test + h <= t_n - 1] for f in folds])


# ---------------------------------------------------------------------------------------------- smoothers (all causal)

def trailing_means(x: np.ndarray, lags=LAGS) -> np.ndarray:
    """(L, T, ...): mean of x[t - lag + 1 .. t] (the day t included); NaN where fewer than lag days exist."""
    t_n = len(x)
    cs = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, 0)])
    out = np.full((len(lags),) + x.shape, np.nan)
    for k, lag in enumerate(lags):
        if lag <= t_n:
            out[k, lag - 1:] = (cs[lag: t_n + 1] - cs[: t_n - lag + 1]) / lag
    return out


def ewm_paths(x: np.ndarray, hls=HL) -> np.ndarray:
    """(G, T, ...): the exponentially weighted mean of x[0 .. t] (day t included) with weights 0.5^(age / hl),
    normalised by their sum (no start-up bias)."""
    lam = 0.5 ** (1.0 / np.asarray(hls, float))
    lam = lam.reshape((-1,) + (1,) * (x.ndim - 1))
    out = np.empty((lam.shape[0],) + x.shape)
    num = np.zeros((lam.shape[0],) + x.shape[1:])
    den = np.zeros_like(lam)
    for t in range(len(x)):
        num = lam * num + x[t]
        den = lam * den + 1.0
        out[:, t] = num / den
    return out


def frechet_stacks(x: np.ndarray, w: np.ndarray, start: np.ndarray, tol: float = 1e-9, max_iter: int = 100) -> np.ndarray:
    """Weighted Frechet mean of each stack: x (P, L, n, n), w (P, L) summing to one per stack, start (P, n, n).
    The fixed-point iteration M <- Exp_M(s mean_i Log_M(x_i)) of spdcov.airm.frechet_mean, the step s halved when the
    gradient norm does not shrink. Every stack is iterated and stopped on its own, so its result does not depend on
    the other stacks of the call (spdcov.diagnostics.frechet_means_batched stops all stacks together)."""
    m = start.copy()
    p_len = len(x)
    step, prev, active = np.ones(p_len), np.full(p_len, np.inf), np.ones(p_len, bool)
    for _ in range(max_iter):
        ia = np.flatnonzero(active)
        if not len(ia):
            break
        r, ir = roots_of(m[ia])
        g = np.einsum("pl,plij->pij", w[ia], airm.logm(airm.sym(ir[:, None] @ x[ia] @ ir[:, None])))
        nrm = np.sqrt((g * g).sum((-1, -2)))
        step[ia] = np.where(nrm > 0.9 * prev[ia], 0.5 * step[ia], step[ia])
        m[ia] = airm.sym(r @ airm.expm(step[ia][:, None, None] * g) @ r)
        prev[ia] = nrm
        active[ia] = nrm >= tol
    return m


def frechet_ewm_paths(cov: np.ndarray, hls=HL, wmin: float = 1e-4, chunk: int = 16) -> np.ndarray:
    """(G, T, n, n): the exponentially weighted Frechet mean (affine-invariant metric) of cov[0 .. t] with the
    weights of `ewm_paths`; weights below wmin are dropped. Exact weighted means (not a recursion), started at the
    log-Euclidean weighted mean."""
    t_n = len(cov)
    logs = airm.logm(cov)
    out = np.empty((len(hls),) + cov.shape)
    for g, hl in enumerate(hls):
        lam = 0.5 ** (1.0 / hl)
        kmax = int(np.ceil(np.log(wmin) / np.log(lam)))
        for t0 in range(0, t_n, chunk):
            ts = np.arange(t0, min(t0 + chunk, t_n))
            length = min(int(ts[-1]) + 1, kmax)
            age = np.arange(length)
            idx = ts[:, None] - age[None]
            w = np.where(idx >= 0, lam ** age[None], 0.0)
            w = w / w.sum(1, keepdims=True)
            idx = np.maximum(idx, 0)
            out[g, ts] = frechet_stacks(cov[idx], w, airm.expm(np.einsum("pl,plij->pij", w, logs[idx])))
    return out


def corr_of(c: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.einsum("...ii->...i", c))
    return c / (d[..., :, None] * d[..., None, :])


def roots_of(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, q = np.linalg.eigh(m)
    return (q * np.sqrt(w)[..., None, :]) @ _t(q), (q / np.sqrt(w)[..., None, :]) @ _t(q)


# ---------------------------------------------------------------------------------------------- losses

def stein(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ev.loss_qlike(f, y)


def loss_parts(f: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """stein, frob, corr, var, qvar of the module text, batched over leading axes."""
    n = f.shape[-1]
    ry = corr_of(y)
    q2 = np.einsum("...ii->...i", y) / np.einsum("...ii->...i", f)
    q = np.sqrt(q2)
    k = np.linalg.inv(ry) * ry
    var = np.einsum("...i,...ij,...j->...", q, k, q) - np.log(q2).sum(-1) - n
    return {"stein": stein(f, y), "frob": ev.loss_frobenius(f, y), "corr": stein(corr_of(f), ry), "var": var,
            "qvar": (q2 - np.log(q2) - 1.0).sum(-1)}


LOSS_KEYS = ("stein", "frob", "corr", "var", "qvar")


def kappa_of(f: np.ndarray, y: np.ndarray) -> float:
    """The scalar c minimising the mean Stein loss of c F: the mean of tr(F^-1 Y) / n."""
    return float(bm.stein_ratio(f, y).mean())


# ---------------------------------------------------------------------------------------------- univariate HAR, pooled

def fit_var_har(phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """b >= 0 minimising the mean QLIKE y / f - log(y / f) - 1 of f = phi @ b; phi (..., J), y (...). Started at the
    non-negative least-squares solution; never worse than the start."""
    p = phi.reshape(-1, phi.shape[-1])
    v = y.reshape(-1)
    b0, _ = optimize.nnls(p, v)
    b0 = np.maximum(b0, 1e-4)

    def fun(b):
        f = p @ b
        if (f <= 0).any():
            return 1e12, np.zeros_like(b)
        r = v / f
        return float((r - np.log(r) - 1.0).mean()), ((1.0 - r) / f) @ p / len(v)

    res = optimize.minimize(fun, b0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * len(b0))
    if not np.isfinite(res.x).all() or not res.fun <= fun(b0)[0]:
        return b0
    return res.x


def var_features(tm: np.ndarray, s: np.ndarray, xs: bool) -> np.ndarray:
    """phi (T, n, J) from the trailing means tm (L, T, n) of positive coordinates and their training means s (n,):
    [1, tm_k / s for each lag, and with xs the cross-sectional mean of tm_k / s for each lag]."""
    x = np.moveaxis(tm / s, 0, -1)                                   # (T, n, L)
    cols = [np.ones(x.shape[:2] + (1,)), x]
    if xs:
        cols.append(np.broadcast_to(x.mean(1, keepdims=True), x.shape))
    return np.concatenate(cols, -1)


# ---------------------------------------------------------------------------------------------- context

class Ctx:
    """Everything the models share for one series: the matrices, the targets of every horizon, the causal smoothers
    and per-fold quantities (fitted on the days before the fold's test block)."""

    def __init__(self, cov: np.ndarray, horizons=HORIZONS, hls=HL):
        self.cov = np.asarray(cov, float)
        self.T, self.n = self.cov.shape[:2]
        self.hls = tuple(hls)
        self.Y = {h: targets(self.cov, h) for h in horizons}
        self.tm = trailing_means(self.cov, LAGS)
        self.memo: dict = {}

    def get(self, key, build):
        if key not in self.memo:
            self.memo[key] = build()
        return self.memo[key]

    # smoothers, computed when first asked for
    @property
    def E(self) -> np.ndarray:
        return self.get("E", lambda: ewm_paths(self.cov, self.hls))

    @property
    def LE(self) -> np.ndarray:
        return self.get("LE", lambda: ewm_paths(airm.logm(self.cov), self.hls))

    @property
    def FR(self) -> np.ndarray:
        return self.get("FR", lambda: frechet_ewm_paths(self.cov, self.hls))

    @property
    def CE(self) -> np.ndarray:
        return self.get("CE", lambda: ewm_paths(corr_of(self.cov), self.hls))

    def fold(self, d: int) -> dict:
        """Quantities of the training days 0 .. d - 1: arithmetic mean, Frechet mean and its roots, mean logarithm,
        Frechet mean of the daily correlation matrices and its roots, the jd frame, a memo."""
        def build():
            c = self.cov[:d]
            mfr = airm.frechet_mean(c)
            r, ir = roots_of(mfr)
            logs = airm.logm(airm.sym(ir @ c @ ir))
            a = np.arange(d - 1)
            v = ef.jd_frame(logs, a, a + 1)
            cfr = airm.frechet_mean(corr_of(c))
            cr, cir = roots_of(cfr)
            return {"d": d, "mbar": c.mean(0), "mfr": mfr, "r": r, "ir": ir, "lbar": airm.logm(c).mean(0), "cfr": cfr, "cr": cr,
                    "cir": cir, "w_jd": ir @ v, "memo": {}}
        return self.get(("fold", d), build)


def _key(rows: np.ndarray) -> tuple:
    return (int(rows[0]), int(rows[-1]), len(rows))


# ---------------------------------------------------------------------------------------------- models
#
# A model is a function m(ctx, fo, h, rows, pred, g) -> (F (len(pred), n, n), info): parameters fitted on the origins
# `rows` (targets ctx.Y[h][rows]), forecasts at the origins `pred`, g the index of the half-life in ctx.hls (None
# for a model without one). `fo` is ctx.fold(d).

def m_lrm(ctx, fo, h, rows, pred, g):
    return np.broadcast_to(fo["mbar"], (len(pred),) + fo["mbar"].shape).copy(), {}


def m_roll(ctx, fo, h, rows, pred, g):
    tm = ctx.get(("roll", h), lambda: trailing_means(ctx.cov, (h,))[0])
    return tm[pred], {}


def m_ewma(ctx, fo, h, rows, pred, g):
    return ctx.E[g, pred], {}


def m_ewma_k(ctx, fo, h, rows, pred, g):
    k = kappa_of(ctx.E[g, rows], ctx.Y[h][rows])
    return k * ctx.E[g, pred], {"kappa": k}


def m_ewma_le(ctx, fo, h, rows, pred, g):
    k = kappa_of(airm.expm(ctx.LE[g, rows]), ctx.Y[h][rows])
    return k * airm.expm(ctx.LE[g, pred]), {"kappa": k}


def m_ewma_fr(ctx, fo, h, rows, pred, g):
    k = kappa_of(ctx.FR[g, rows], ctx.Y[h][rows])
    return k * ctx.FR[g, pred], {"kappa": k}


def m_har(ctx, fo, h, rows, pred, g):
    """Direct matrix HAR for the h-day target: b0 Mbar + b1 S_t + b5 mean(5 days) + b22 mean(22 days), b >= 0 by
    Stein loss (spdcov.base_models._har_ls, _har_qlike: the code of base_har_arith), assets scaled by their
    training-mean volatility in the fit."""
    mean = fo["mbar"]
    s = np.sqrt(np.diag(mean))
    w = 1.0 / np.outer(s, s)
    z = np.concatenate([np.broadcast_to(mean, (1, len(rows)) + mean.shape), ctx.tm[:, rows]]) * w
    y = ctx.Y[h][rows] * w
    nn, _ = bm._har_ls(z, y)
    beta = bm._har_qlike(z, y, nn)
    reg = np.concatenate([np.broadcast_to(mean, (1, len(pred)) + mean.shape), ctx.tm[:, pred]])
    return np.einsum("k,ktij->tij", beta, reg), {"coef": [float(b) for b in beta]}


def _log_feats(tml: np.ndarray, mu: np.ndarray, xs: bool) -> np.ndarray:
    x = np.moveaxis(tml - mu, 0, -1)                                 # (T, n, L)
    cols = [np.ones(x.shape[:2] + (1,)), x]
    if xs:
        cols.append(np.broadcast_to(x.mean(1, keepdims=True), x.shape))
    return np.concatenate(cols, -1)


def _frame_vars(ctx, fo, h, rows, pred, frame: str, xs: bool, logvar: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """(W, forecast variances of the frame's portfolios at pred (len(pred), n), info) from the pooled univariate
    HAR at horizon h fitted on rows. logvar: the HAR is in logarithms (least squares; the logarithm of the h-day
    mean variance on the trailing means of the daily log variances, both less the training mean of the daily log
    variance) and the forecast is the exponential, without a bias correction (the model's scale factor does it)."""
    w = np.eye(ctx.n) if frame == "asset" else fo["w_jd"]
    yd = ctx.get(("yd", frame, fo["d"], h), lambda: np.einsum("ai,tab,bi->ti", w, ctx.Y[h], w))        # (T, n)
    if logvar:
        ld = ctx.get(("ld", frame, fo["d"]), lambda: np.log(np.einsum("ai,tab,bi->ti", w, ctx.cov, w)))
        tml = ctx.get(("tml", frame, fo["d"]), lambda: trailing_means(ld, LAGS))
        mu = ld[: fo["d"]].mean(0)
        key = ("loghar", frame, xs, h, _key(rows))
        if key not in fo["memo"]:
            p = _log_feats(tml[:, rows], mu, xs)
            fo["memo"][key] = np.linalg.lstsq(p.reshape(-1, p.shape[-1]), (np.log(yd[rows]) - mu).reshape(-1), rcond=None)[0]
        b = fo["memo"][key]
        return w, np.exp(_log_feats(tml[:, pred], mu, xs) @ b + mu), {"var_coef": [float(x) for x in b]}
    tm = ctx.get(("tmd", frame, fo["d"]), lambda: np.einsum("ai,ltab,bi->lti", w, ctx.tm, w))          # (L, T, n)
    s = np.einsum("ai,ab,bi->i", w, fo["mbar"], w)

    key = ("varhar", frame, xs, h, _key(rows))
    if key not in fo["memo"]:
        fo["memo"][key] = fit_var_har(var_features(tm[:, rows], s, xs), yd[rows] / s)
    b = fo["memo"][key]
    return w, (var_features(tm[:, pred], s, xs) @ b) * s, {"var_coef": [float(x) for x in b]}


def _recompose(w: np.ndarray, d_hat: np.ndarray, yh: np.ndarray) -> np.ndarray:
    return ef.recompose(np.linalg.inv(w), d_hat, yh)


def _fit_w(loss, hi: float = W_MAX) -> float:
    """The reversion weight in [0, hi] with the lowest loss (bounded scalar search; 1 if it is not worse)."""
    res = optimize.minimize_scalar(loss, bounds=(0.0, hi), method="bounded", options={"xatol": 2e-3})
    w = float(res.x)
    return w if loss(w) < loss(1.0) else 1.0


def _whitened_eig(ctx, fo, g: int, which: str) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition (lam (T, n), P (T, n, n)) with M^1/2 P diag(lam^w) P' M^1/2 the point at fraction w of the
    geodesic from the fold's long-run mean M to the smoothed matrix of every day. which: "E" (M = Frechet mean of
    the training days, smoothed = arithmetic EWMA), "FR" (the same with the Frechet EWMA), "C" (M = Frechet mean
    of the training correlation matrices, smoothed = correlation matrix of the arithmetic EWMA)."""
    key = ("weig", which, g)
    if key not in fo["memo"]:
        if which == "C":
            ir, x = fo["cir"], corr_of(ctx.E[g])
        else:
            ir, x = fo["ir"], (ctx.E[g] if which == "E" else ctx.FR[g])
        lam, p = np.linalg.eigh(airm.sym(ir @ x @ ir))
        fo["memo"][key] = (lam, (fo["cr"] if which == "C" else fo["r"]) @ p)
    return fo["memo"][key]


def _geo_point(lam: np.ndarray, rp: np.ndarray, w: float) -> np.ndarray:
    return airm.sym((rp * (lam ** w)[..., None, :]) @ _t(rp))


def make_frame(frame: str, xs: bool = True, rev: str | None = None, corr_source: str = "E", scale: bool = True, logvar: bool = False):
    """Frame model at horizon h: variances of the frame's portfolios by the pooled HAR (logvar: the HAR in
    logarithms, see _frame_vars); correlations between them from a smoothed matrix H_t; a Stein scale factor from
    the training origins.

    frame        "asset" (W = I) or "jd" (spdcov.eigframe.jd_frame at the Frechet mean of the training days)
    corr_source  "E": H_t = the arithmetic EWMA of the matrices; "CE": the EWMA of the daily correlation matrices
                 (asset frame only: the DCC-type benchmark)
    rev          None; "m": H_t replaced by the point at fraction w on the geodesic from the long-run Frechet mean of
                 the matrices to H_t; "c": the correlation matrix of H_t replaced by the point at fraction w on the
                 geodesic from the Frechet mean of the training correlation matrices to it (asset frame only);
                 w in [0, W_MAX] fitted by Stein loss on the training origins (1 = no reversion, 0 = long-run mean)
    """
    if (rev == "c" or corr_source == "CE") and frame != "asset":
        raise ValueError("correlation-matrix sources need the asset frame")

    def model(ctx, fo, h, rows, pred, g):
        w_fr, d_pred, info = _frame_vars(ctx, fo, h, rows, pred, frame, xs, logvar)
        _, d_rows, _ = _frame_vars(ctx, fo, h, rows, rows, frame, xs, logvar)
        y = ctx.Y[h]

        def smooth(idx, wt):
            if rev is None:
                hmat = ctx.E[g, idx] if corr_source == "E" else ctx.CE[g, idx]
            else:
                lam, rp = _whitened_eig(ctx, fo, g, "E" if rev == "m" else "C")
                hmat = _geo_point(lam[idx], rp[idx], wt)
            return hmat if frame == "asset" else airm.sym(w_fr.T @ hmat @ w_fr)

        wt = 1.0
        if rev is not None:
            wt = _fit_w(lambda x: float(stein(_recompose(w_fr, d_rows, smooth(rows, x)), y[rows]).mean()))
            info["w"] = wt
        k = kappa_of(_recompose(w_fr, d_rows, smooth(rows, wt)), y[rows]) if scale else 1.0
        info["kappa"] = k
        return k * _recompose(w_fr, d_pred, smooth(pred, wt)), info
    return model


def make_rev(chart: str):
    """Reversion of the whole matrix toward its long-run mean in one of three charts, w fitted by Stein loss on the
    training origins (with the scale factor refitted for every w in the two curved charts):

    arith  (1 - w) Mbar + w E_t, w in [0, 1]           Mbar the training mean, E_t the arithmetic EWMA
    le     kappa expm((1 - w) Lbar + w L_t)            Lbar the mean training logarithm, L_t the EWMA of logarithms
    geo    kappa (M #_w G_t)                           M the training Frechet mean, G_t the Frechet EWMA; the point
                                                       at fraction w of the geodesic from M to G_t
    """
    def model(ctx, fo, h, rows, pred, g):
        y = ctx.Y[h]
        if chart == "arith":
            f = lambda idx, w: (1.0 - w) * fo["mbar"] + w * ctx.E[g, idx]
            w = _fit_w(lambda x: float(stein(f(rows, x), y[rows]).mean()), hi=1.0)
            return f(pred, w), {"w": w}
        if chart == "le":
            f = lambda idx, w: airm.expm((1.0 - w) * fo["lbar"] + w * ctx.LE[g, idx])
        else:
            lam, rp = _whitened_eig(ctx, fo, g, "FR")
            f = lambda idx, w: _geo_point(lam[idx], rp[idx], w)

        def loss(x):
            fr = f(rows, x)
            return float(stein(kappa_of(fr, y[rows]) * fr, y[rows]).mean())
        w = _fit_w(loss)
        k = kappa_of(f(rows, w), y[rows])
        return k * f(pred, w), {"w": w, "kappa": k}
    return model


def _bank_feats(z: np.ndarray, identity: bool) -> dict:
    """spdcov.robust.bank_features with the states read at the close of each day: index t + 1 of the features is a
    function of z[: t + 1]; a copy of the last matrix is appended so that the index T exists (it enters nothing
    that is used)."""
    zz = np.concatenate([z, z[-1:]])
    fe = rb.bank_features(zz, RATES, identity=identity, init=np.eye(z.shape[-1]) if identity else None)
    return {"X": fe["X"][:, 1:], "tau": fe["tau"][:, 1:], "R": fe["R"][1:]}


def make_bank(identity: bool):
    """A bank of seven geodesic filters (gains RATES) combined, in the tangent space at the slowest state, with
    weights fitted for the h-day target by least squares in that tangent space (spdcov.robust.fit_combo_ls,
    separate weights for level and shape), times a Stein scale factor. identity=True: the series is whitened by the
    fold's training Frechet mean and that mean enters as an eighth state (reversion to the long-run mean)."""
    def model(ctx, fo, h, rows, pred, g):
        if identity:
            fe = fo["memo"].get("bank")
            if fe is None:
                fe = fo["memo"]["bank"] = _bank_feats(airm.sym(fo["ir"] @ ctx.cov @ fo["ir"]), True)
            yz = lambda idx: airm.sym(fo["ir"] @ ctx.Y[h][idx] @ fo["ir"])
        else:
            fe = ctx.get("bank", lambda: _bank_feats(ctx.cov, False))
            yz = lambda idx: ctx.Y[h][idx]
        i_r = np.linalg.inv(fe["R"][rows])                       # R is the symmetric root of the slowest state
        wt = airm.sym(i_r @ yz(rows) @ i_r)
        fw = rb.fit_combo_ls(fe["X"][:, rows], fe["tau"][:, rows], wt)["w"]
        comb = lambda idx: rb.combine(fw, fe["X"][:, idx], fe["tau"][:, idx], fe["R"][idx])
        k = kappa_of(comb(rows), yz(rows))
        f = k * comb(pred)
        if identity:
            f = airm.sym(fo["r"] @ f @ fo["r"])
        return f, {"weights": [float(x) for x in fw], "kappa": k}
    return model


# name -> (function, has a half-life, where the half-life is chosen: "val" or "train")
MODELS = {
    # trivial references
    "lrm": (m_lrm, False, None),                        # the arithmetic mean of the training days
    "roll": (m_roll, False, None),                      # the mean of the last h days (h = 1: persistence)
    # benchmarks
    "ewma": (m_ewma, True, "val"),                      # exponentially weighted mean, half-life on the validation block
    "ewma_tr": (m_ewma, True, "train"),                 # the same, half-life by the loss on all training origins
    "ewma_le": (m_ewma_le, True, "val"),                # in the log-Euclidean chart, with a scale factor
    "ewma_fr": (m_ewma_fr, True, "val"),                # exponentially weighted Frechet mean, with a scale factor
    "har": (m_har, False, None),                        # direct matrix HAR (base_har_arith's form) for the h-day target
    "drd": (make_frame("asset", xs=False, corr_source="CE", scale=False), True, "val"),   # HAR variances, EWMA correlations
    # candidates: the frame model's form
    "fa": (make_frame("asset"), True, "val"),
    "fj": (make_frame("jd"), True, "val"),
    "fa_revc": (make_frame("asset", rev="c"), True, "val"),
    "fa_revm": (make_frame("asset", rev="m"), True, "val"),
    "fj_revm": (make_frame("jd", rev="m"), True, "val"),
    # candidates: reversion of the whole matrix in three charts
    "rev_ar": (make_rev("arith"), True, "val"),
    "rev_le": (make_rev("le"), True, "val"),
    "rev_geo": (make_rev("geo"), True, "val"),
    # candidates: bank of filter speeds
    "bank": (make_bank(False), False, None),
    "bank_m": (make_bank(True), False, None),
    # added after the first development run (results/r3_horizon/dev/scores_run1), where the half-life chosen on the
    # 60-origin validation block was erratic at 20 days and the logarithmic means led there
    "ewma_k": (m_ewma_k, True, "val"),                  # benchmark: the arithmetic EWMA with the same scale factor as ewma_le
    "ewma_le_tr": (m_ewma_le, True, "train"),           # benchmark: ewma_le, half-life by the loss on all training origins
    "drd_tr": (make_frame("asset", xs=False, corr_source="CE", scale=False), True, "train"),          # benchmark: drd, the same
    "drd_log": (make_frame("asset", xs=False, corr_source="CE", logvar=True), True, "train"),         # benchmark: log-HAR variances
    "rev_le_tr": (make_rev("le"), True, "train"),       # candidate: rev_le, half-life by the loss on all training origins
}
AVERAGES = {"faj": ("fa", "fj"), "faj_rev": ("fa_revm", "fj_revm")}     # arithmetic means of two forecasts
TRIVIAL = ("lrm", "roll")
BENCHMARKS = ("ewma", "ewma_tr", "ewma_le", "ewma_fr", "har", "drd", "ewma_k", "ewma_le_tr", "drd_tr", "drd_log")
CANDIDATES = ("fa", "fj", "faj", "fa_revc", "fa_revm", "fj_revm", "faj_rev", "rev_ar", "rev_le", "rev_geo", "bank", "bank_m", "rev_le_tr")
SECOND = ("ewma_k", "ewma_le_tr", "drd_tr", "drd_log", "rev_le_tr")       # the five added after the first run
ALL = TRIVIAL + BENCHMARKS + CANDIDATES


def run_model(ctx: Ctx, folds, name: str, h: int, done: dict | None = None) -> tuple[np.ndarray, dict]:
    """Forecasts of one model at horizon h on the test origins of every fold: F (T, n, n) by origin, and the record
    (per fold: the half-life chosen, fitted weights). `done`: forecasts already made (for the averages)."""
    f = np.full(ctx.cov.shape, np.nan)
    per_fold = []
    if name in AVERAGES:
        parts = [done[p] if done and p in done else run_model(ctx, folds, p, h)[0] for p in AVERAGES[name]]
        return sum(parts) / len(parts), {"model": name, "horizon": h, "average_of": list(AVERAGES[name])}
    fn, has_hl, where = MODELS[name]
    y = ctx.Y[h]
    for fo_idx in fold_origins(folds, ctx.T, h):
        fo = ctx.fold(fo_idx["d"])
        tr, te = fo_idx["train"], fo_idx["test"]
        g, info = None, {}
        if has_hl:
            if where == "val":
                curve = [float(stein(fn(ctx, fo, h, fo_idx["fit"], fo_idx["val"], j)[0], y[fo_idx["val"]]).mean()) for j in range(len(ctx.hls))]
            else:
                curve = [float(stein(fn(ctx, fo, h, tr, tr, j)[0], y[tr]).mean()) for j in range(len(ctx.hls))]
            g = int(np.argmin(curve))
            info.update({"half_life": ctx.hls[g], "selection_loss": curve})
        if len(te):
            ft, meta = fn(ctx, fo, h, tr, te, g)
            f[te] = airm.sym(ft)
            info.update(meta)
        per_fold.append({"first_test_day": fo_idx["d"], "n_train_origins": int(len(tr)), "n_test_origins": int(len(te)), **info})
    return f, {"model": name, "horizon": h, "half_life_chosen_on": where, "per_fold": per_fold}


def check_forecast(f: np.ndarray, idx: np.ndarray, name: str) -> None:
    ft = f[idx]
    if not np.isfinite(ft).all():
        raise ValueError(f"{name}: missing forecasts on {int((~np.isfinite(ft).all((1, 2))).sum())} test origins")
    if np.linalg.eigvalsh(ft)[:, 0].min() <= 0:
        raise ValueError(f"{name}: a forecast is not positive definite")


# ---------------------------------------------------------------------------------------------- scoring statistics

def block_of(h: int) -> int:
    """Block length of the circular block bootstrap: at least 2h days."""
    return max(2 * h, 10)


def boot_index(t: int, block: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block))
    starts = rng.integers(0, t, (n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(block)[None, None]) % t).reshape(n_boot, -1)[:, :t]


def compare(a: np.ndarray, b: np.ndarray, h: int, bi: np.ndarray, fold_pos: list[np.ndarray]) -> dict:
    """A against B from the losses at the test origins (in time order): rel = mean A / mean B - 1 with the 95%
    interval of the ratio of the bootstrap means (blocks of block_of(h)); Diebold-Mariano with a Bartlett HAC
    variance of lag h - 1 and the Harvey-Leybourne-Newbold correction for horizon h (spdcov.evaluate); folds in
    which A has the lower mean loss; and the same ratio on the origins taken every h days (non-overlapping
    targets) with a plain t test of the differences."""
    ma, mb = a[bi].mean(1), b[bi].mean(1)
    lo, hi = np.quantile(ma / mb - 1.0, [0.025, 0.975])
    dm = ev.diebold_mariano(a, b, lags=h - 1)
    an, bn = a[::h], b[::h]
    dn = an - bn
    tn = float(dn.mean() / (dn.std(ddof=1) / np.sqrt(len(dn)))) if len(dn) > 2 and dn.std() > 0 else float("nan")
    folds = [p for p in fold_pos if len(p)]
    return {"loss_A": float(a.mean()), "loss_B": float(b.mean()), "rel": float(a.mean() / b.mean() - 1.0), "lo": float(lo), "hi": float(hi),
            "dm": float(dm["stat"]), "p": float(dm["p"]), "wins": int(sum(a[p].mean() < b[p].mean() for p in folds)), "folds": len(folds),
            "n": int(len(a)), "rel_nonoverlap": float(an.mean() / bn.mean() - 1.0), "t_nonoverlap": tn, "n_nonoverlap": int(len(an))}


def fold_positions(folds, idx: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(np.isin(idx, f.test)) for f in folds]


def fold_rel(a: np.ndarray, b: np.ndarray, fold_pos: list[np.ndarray]) -> np.ndarray:
    """experiments.r3_rob_common.fold_rel with NaN for a fold that has no origin at this horizon."""
    return np.array([(a[p].mean() - b[p].mean()) / b.mean() if len(p) else np.nan for p in fold_pos])
