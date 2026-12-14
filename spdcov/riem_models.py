"""Forecasting models for a series of SPD matrices that use the affine-invariant geometry, with exactly
parallel Euclidean and log-Euclidean counterparts.

Conventions
-----------
A series is `cov` (T, n, n) with `slot` (T,) (window of the day). `F[t]` is the forecast of `cov[t]`; it may use
`cov[:t]` (including earlier test points), but every fitted quantity (coefficients, means, scale factors, floors,
hyperparameters) comes from the training indices only.

Every model has
    params = model.fit(ctx, train)          # train: indices; hyperparameters chosen on a validation block at the
                                            # end of `train`, then refitted on all of `train`
    F = model.predict(ctx, params, idx)     # (len(idx), n, n), symmetric positive definite
    model.describe(params)                  # JSON-able summary (hyperparameters, coefficients)
where `ctx = Ctx(cov, slot)` holds the series and a cache of features. A cached feature array indexed by t is
causal (row t depends on cov[:t] only) unless it is named a target (row t then also uses cov[t]; targets are read
only on training rows).

Models
------
Persistence                    F[t] = cov[t-1]
DiffAR(geom)                   autoregression on steps: geom = "airm" (the proposal: Log steps, parallel transport,
                               Exp), "euc" (differences), "le" (differences of matrix logs)
EWMA(geom)                     level smoother: geodesic (recursive affine-invariant mean), log-Euclidean, Euclidean
HAR(chart)                     regression on averages over several horizons in a chart: "le" (global log chart),
                               "tm" (tangent space at the training Frechet mean), "euc"
MultiScale(base)               intrinsic HAR: tangent regression at the current point on the directions toward
                               geodesic EWMA levels of several spans and toward the training Frechet mean
Deseason(model, mode)          time-of-day normalisation fitted on the training indices, wrapped around any model

Options shared by all: `val` ("own" = the model's own squared distance, or a key of evaluate.LOSSES) is the
validation loss; `bc=True` multiplies the forecast by a scalar kappa fitted on the training indices so that the
mean of tr(F^-1 S)/n is one (the scalar that minimises the Stein loss; it removes the downward bias of means
taken in log space and is invariant under S -> G S G').
"""
from __future__ import annotations

import numpy as np

from spdcov import airm
from spdcov.airm import expm, logm, sym
from spdcov.evaluate import LOSSES

__all__ = [
    "Ctx", "Model", "Persistence", "DiffAR", "EWMA", "HAR", "MultiScale", "Deseason", "SlotTransform",
    "roots", "project_spd", "ewma_levels", "wishart_log_bias", "forecast_folds",
]


# ---------------------------------------------------------------------------------------------- helpers

def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


def _tr(a: np.ndarray) -> np.ndarray:
    return np.trace(a, axis1=-1, axis2=-2)


def roots(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S^(1/2) and S^(-1/2)."""
    w, q = np.linalg.eigh(s)
    r = np.sqrt(w)[..., None, :]
    return (q * r) @ _t(q), (q / r) @ _t(q)


def project_spd(f: np.ndarray, floor: float) -> np.ndarray:
    """Clip the eigenvalues of a symmetric matrix at `floor`."""
    w, q = np.linalg.eigh(sym(f))
    return sym((q * np.maximum(w, floor)[..., None, :]) @ _t(q))


def _bounded(u: np.ndarray, bound: float = 30.0) -> np.ndarray:
    """A tangent step with its eigenvalues clipped to [-bound, bound] and non-finite steps replaced by zero, so
    that the exponential stays finite. A sensible model never comes near the bound (a factor e^30); it is reached
    only by variants that blow up (the ablations without transport), which then return a finite, bad forecast."""
    u = np.where(np.isfinite(u).all((-1, -2), keepdims=True), u, 0.0)
    if np.abs(u).max(initial=0.0) * u.shape[-1] <= bound:
        return u
    w, q = np.linalg.eigh(sym(u))
    return sym((q * np.clip(w, -bound, bound)[..., None, :]) @ _t(q))


def wishart_log_bias(m: float, n: int) -> float:
    """c such that the Frechet mean of S = W/m, W ~ Wishart_n(m, Sigma), is exp(c) Sigma:
    c = mean_i digamma((m - i + 1) / 2) - log(m / 2), i = 1..n. Negative; about -(n + 1) / (2 m)."""
    from scipy.special import digamma
    return float(np.mean(digamma((m - np.arange(1, n + 1) + 1) / 2)) - np.log(m / 2))


def _rowkey(rows: np.ndarray) -> tuple:
    return int(rows[0]), int(rows[-1]), len(rows)


def _lag(x: np.ndarray) -> np.ndarray:
    """y[t] = x[t-1]; y[0] = x[0] is a placeholder that no model reads."""
    return np.concatenate([x[:1], x[:-1]])


def _frechet(ctx: "Ctx", rows: np.ndarray) -> np.ndarray:
    return ctx.get(("frechet", _rowkey(rows)), lambda: airm.frechet_mean(ctx.cov[rows]), fold=True)


def _take(x: np.ndarray, idx: np.ndarray, p: int | None = None) -> np.ndarray:
    """x[idx, :p] without a copy when idx is a contiguous range."""
    if len(idx) and idx[-1] - idx[0] + 1 == len(idx):
        out = x[idx[0]:idx[-1] + 1]
    else:
        out = x[idx]
    return out if p is None else out[:, :p]


def _solve(g: np.ndarray, b: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Least squares from the normal equations, with a ridge penalty relative to the mean diagonal of g."""
    p = len(b)
    s = np.trace(g) / p
    if not s > 0:
        return np.zeros(p)
    return np.linalg.lstsq(g / s + ridge * np.eye(p), b / s, rcond=None)[0]


def _fit_coef(g, gtr, b, btr, struct: str, ridge: float = 0.0) -> dict:
    """Scalar coefficients ("scalar") or separate ones for the trace part and the trace-free part ("tf").
    The two parts are orthogonal in the Frobenius inner product, so the "tf" fit is two separate regressions."""
    if struct == "tf":
        return {"a_tr": _solve(gtr, btr, ridge), "a_tf": _solve(g - gtr, b - btr, ridge)}
    return {"a": _solve(g, b, ridge)}


def _gram(x: np.ndarray, y: np.ndarray):
    """Sums over rows of the Gram matrix of the regressors x (m, J, n, n) and their products with y (m, n, n),
    in total and for the trace parts."""
    n = x.shape[-1]
    xf = x.reshape(x.shape[0], x.shape[1], -1)
    g = np.einsum("mjd,mkd->jk", xf, xf, optimize=True)
    b = np.einsum("mjd,md->j", xf, y.reshape(len(y), -1), optimize=True)
    tx, ty = _tr(x), _tr(y)
    return g, tx.T @ tx / n, b, tx.T @ ty / n


def _combine(x: np.ndarray, coef: dict) -> np.ndarray:
    """sum_j a_j x_j for x (m, J, n, n); `a` may be (J,) or per row (m, J)."""
    if "a" in coef:
        a = np.asarray(coef["a"])
        return np.einsum("j,mjik->mik" if a.ndim == 1 else "mj,mjik->mik", a, x, optimize=True)
    n = x.shape[-1]
    a_tr, a_tf = np.asarray(coef["a_tr"]), np.asarray(coef["a_tf"])
    u = np.einsum("j,mjik->mik", a_tf, x, optimize=True)
    return u + ((_tr(x) @ (a_tr - a_tf)) / n)[:, None, None] * np.eye(n)


def ewma_levels(cov: np.ndarray, alphas, geom: str) -> np.ndarray:
    """Levels M[a, t] after including cov[t], M[a, 0] = cov[0].

    geom "airm": M_t = geodesic(M_{t-1}, S_t, alpha) (recursive affine-invariant mean);
         "le":   exponential of the EWMA of the matrix logs;  "euc": the usual EWMA."""
    alphas = np.asarray(alphas, float)
    out = np.empty((len(alphas),) + cov.shape)
    if geom == "airm":
        m = np.broadcast_to(cov[0], out[:, 0].shape).copy()
        out[:, 0] = m
        a = alphas[:, None]
        for t in range(1, len(cov)):
            m = airm.geodesic(m, cov[t], a)
            out[:, t] = m
        return out
    z = cov if geom == "euc" else logm(cov)
    a = alphas[:, None, None]
    m = np.broadcast_to(z[0], out[:, 0].shape).copy()
    out[:, 0] = m
    for t in range(1, len(cov)):
        m = (1 - a) * m + a * z[t]
        out[:, t] = m
    return out if geom == "euc" else expm(out)


class Ctx:
    """A series and a cache of features computed from it."""

    def __init__(self, cov: np.ndarray, slot: np.ndarray):
        self.cov = np.asarray(cov, float)
        self.slot = np.asarray(slot)
        self.T, self.n = self.cov.shape[:2]
        self.per_day = int(self.slot.max()) + 1
        self.cache: dict = {}
        self.fold_keys: set = set()

    def get(self, key, fn, fold: bool = False):
        """Cached value; `fold=True` marks a value that belongs to one fold's training set (see clear_fold)."""
        if key not in self.cache:
            self.cache[key] = fn()
            if fold:
                self.fold_keys.add(key)
        return self.cache[key]

    def clear_fold(self):
        """Drop the values that were fitted on one fold's training indices (to bound memory between folds)."""
        for key in self.fold_keys:
            self.cache.pop(key, None)
        self.fold_keys.clear()

    @property
    def roots(self):
        return self.get("roots", lambda: roots(self.cov))

    @property
    def logs(self):
        return self.get("logs", lambda: logm(self.cov))

    @property
    def lmin(self):
        return self.get("lmin", lambda: np.linalg.eigvalsh(self.cov)[:, 0])

    def levels(self, alpha: float, geom: str = "airm") -> np.ndarray:
        """EWMA level (T, n, n) for one alpha; row t includes cov[t]."""
        return self.get(("level", geom, round(float(alpha), 12)), lambda: ewma_levels(self.cov, [alpha], geom)[0])


# ---------------------------------------------------------------------------------------------- base class

class Model:
    own_loss = "airm"

    def __init__(self, val: str = "own", bc: bool = False, val_days: int = 40):
        self.val, self.bc, self.val_days = val, bc, val_days

    # -- to override
    def grid(self, ctx: Ctx) -> list[dict]:
        return [{}]

    def warm(self, ctx: Ctx) -> int:
        """First index with a forecast (rows before it are not used for fitting)."""
        return 1

    def fit_core(self, ctx: Ctx, rows: np.ndarray, h: dict) -> dict:
        return {}

    def predict_core(self, ctx: Ctx, params: dict, idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def coef(self, params: dict) -> dict:
        return {}

    # -- shared
    @property
    def val_loss(self) -> str:
        return self.own_loss if self.val == "own" else self.val

    def _fit1(self, ctx: Ctx, rows: np.ndarray, h: dict) -> dict:
        p = self.fit_core(ctx, rows, h)
        p["h"], p["kappa"] = h, 1.0
        if self.bc:
            f = self.predict_core(ctx, p, rows)
            p["kappa"] = float(_tr(np.linalg.solve(f, ctx.cov[rows])).mean() / ctx.n)
        return p

    def fit(self, ctx: Ctx, train: np.ndarray) -> dict:
        train = np.asarray(train)
        rows = train[train >= self.warm(ctx)]
        grid = self.grid(ctx)
        table, best = [], 0
        if len(grid) > 1:
            nv = min(self.val_days * ctx.per_day, len(rows) // 3)
            fit_rows, val_rows = rows[:-nv], rows[-nv:]
            fn = LOSSES[self.val_loss]
            for h in grid:
                p = self._fit1(ctx, fit_rows, h)
                try:
                    loss = float(fn(self.predict(ctx, p, val_rows), ctx.cov[val_rows]).mean())
                except np.linalg.LinAlgError:             # a forecast that is not a finite matrix
                    loss = np.inf
                table.append(loss if np.isfinite(loss) else np.inf)
            best = int(np.argmin(table))
        params = self._fit1(ctx, rows, grid[best])
        params["val_table"], params["n_fit"] = table, len(rows)
        return params

    def predict(self, ctx: Ctx, params: dict, idx: np.ndarray) -> np.ndarray:
        f = self.predict_core(ctx, params, np.asarray(idx))
        return f if params["kappa"] == 1.0 else params["kappa"] * f

    def describe(self, params: dict) -> dict:
        out = {"h": params["h"], "kappa": params["kappa"], "n_fit": params["n_fit"]}
        out.update({k: np.asarray(v).tolist() for k, v in self.coef(params).items()})
        if params["val_table"]:
            out["val_loss"] = self.val_loss
            out["val_table"] = params["val_table"]
        if "floor" in params:
            out["floor"] = params["floor"]
        return out

    def diagnostics(self, ctx: Ctx, params: dict, idx: np.ndarray) -> dict:
        """For models that can leave the cone: how many raw forecasts were not positive definite or were
        below the floor before the projection."""
        if not hasattr(self, "raw"):
            return {}
        lam = np.linalg.eigvalsh(sym(self.raw(ctx, params, np.asarray(idx))))[:, 0]
        return {"n": len(idx), "not_pd": int((lam <= 0).sum()), "clipped": int((lam < params["floor"]).sum())}


class Persistence(Model):
    def predict_core(self, ctx, params, idx):
        return ctx.cov[idx - 1]


# ---------------------------------------------------------------------------------------------- autoregression on steps

def _diff_features(ctx: Ctx, geom: str, transport: str, P: int) -> dict:
    """Regressors and targets of the step autoregression, in coordinates where the fitting norm is Frobenius.

    X[t, k] is the step from s = t-2-k to s+1 brought to the base point cov[t-1]; Y[t] is the step from t-1 to t
    (a target: uses cov[t]). Rows t < P + 1 are incomplete and are not used.

    airm: steps V_s = Log_{S_s}(S_{s+1}); in whitened coordinates at S_s the step is W_s = logm(S_s^-1/2 S_{s+1}
          S_s^-1/2). Parallel transport along the geodesic from A to B followed by whitening at B is the rotation
          W -> Q W Q' with Q = B^-1/2 A^1/2 (A^-1/2 B A^-1/2)^1/2 (orthogonal), so
          X[t, k] = Q W_s Q' with A = S_s, B = S_{t-1}                                  (transport "direct"), or
          Q = Q_{t-2} Q_{t-3} ... Q_s with Q_u the rotation of the single step u -> u+1  (transport "stepwise").
          The two agree for k = 0 and differ by the holonomy of the path for k >= 1.
          X[t, k] = W_s, no rotation                                                    (transport "none": an
          ablation; the whitened frames of different base points are then treated as one frame, which is not
          a coordinate-free operation).
          X[t, k] = S_{t-1}^-1/2 V_s S_{t-1}^-1/2 with V_s = Log_{S_s}(S_{s+1}) as a symmetric matrix
                                                                                        (transport "ambient": an
          ablation; the tangent vector at S_s is read as a tangent vector at S_{t-1} without being moved,
          the identification of tangent spaces of the flat Euclidean structure. It commutes with S -> G S G').
    euc:  X[t, k] = S_{s+1} - S_s.     le: X[t, k] = logm(S_{s+1}) - logm(S_s).
    """
    cov, T, n = ctx.cov, ctx.T, ctx.n
    X = np.zeros((T, P, n, n))
    Y = np.zeros((T, n, n))
    if geom == "airm":
        r, ir = ctx.roots
        inner = sym(ir[:-1] @ cov[1:] @ ir[:-1])
        W = logm(inner)                                   # W[s], s = 0..T-2
        Y[1:] = W
        Qs = ir[1:] @ r[:-1] @ airm.sqrtm(inner)          # rotation of step s -> s+1
        Qc = np.zeros((T, n, n))
        for k in range(P):
            t = np.arange(k + 2, T)
            s = t - 2 - k
            if transport == "none":                       # ablation: the step stays in the frame of its own base point
                X[t, k] = W[s]
                continue
            if transport == "ambient":                    # ablation: the same symmetric matrix V_s read at S_{t-1}
                B = ir[t - 1] @ r[s]
                X[t, k] = sym(B @ W[s] @ _t(B))
                continue
            if k == 0:
                Qc[t] = Qs[s]
                Q = Qc[t]
            elif transport == "stepwise":
                Qc[t] = Qc[t] @ Qs[s]
                Q = Qc[t]
            else:
                Q = ir[t - 1] @ r[s] @ airm.sqrtm(sym(ir[s] @ cov[t - 1] @ ir[s]))
            X[t, k] = sym(Q @ W[s] @ _t(Q))
    else:
        z = cov if geom == "euc" else ctx.logs
        D = z[1:] - z[:-1]
        Y[1:] = D
        for k in range(P):
            t = np.arange(k + 2, T)
            X[t, k] = D[t - 2 - k]
    xf = X.reshape(T, P, -1)
    tx, ty = _tr(X), _tr(Y)
    return {
        "X": X, "trX": tx,
        "G": xf @ _t(xf), "Gtr": tx[:, :, None] * tx[:, None, :] / n,              # (T, P, P) per-row Gram
        "b": (xf @ Y.reshape(T, -1, 1))[..., 0], "btr": tx * ty[:, None] / n,      # (T, P) per-row X'Y (target)
    }


class DiffAR(Model):
    """S^_t = R_{S_{t-1}}( sum_{k<p} a_k X[t, k] ) with X the past steps brought to S_{t-1} and R the retraction:
    Exp at S_{t-1} (airm), addition (euc), addition of logs then expm (le). a = 0 is persistence.

    Coefficients by least squares on the training rows in the model's own norm (airm: the metric at S_{t-1}).
    struct "scalar": one a_k per lag; "tf": separate coefficients for the trace part (overall variance level;
    for airm and le it is the change of log det) and the trace-free part (shape); "slot": a_k depends on the
    window slot of the target. p and the ridge penalty are chosen on the validation block.
    """

    def __init__(self, geom: str, lags=(1, 2, 4, 8, 16, 32, 64), ridges=(0.0, 0.01, 0.1, 1.0), struct: str = "scalar",
                 transport: str = "direct", P: int | None = None, **kw):
        super().__init__(**kw)
        self.geom, self.lags, self.ridges, self.struct, self.transport = geom, tuple(lags), tuple(ridges), struct, transport
        self.P = max(lags) if P is None else P
        self.own_loss = {"airm": "airm", "euc": "frobenius", "le": "logeuclid"}[geom]

    def feats(self, ctx):
        tr = self.transport if self.geom == "airm" else "-"
        return ctx.get(("diffar", self.geom, tr, self.P), lambda: _diff_features(ctx, self.geom, tr, self.P))

    def grid(self, ctx):
        return [{"p": p, "ridge": lam} for p in self.lags for lam in self.ridges]

    def warm(self, ctx):
        return self.P + 1

    def fit_core(self, ctx, rows, h):
        f, p, lam = self.feats(ctx), h["p"], h["ridge"]
        if self.struct == "slot":
            a = np.zeros((ctx.per_day, p))
            for j in range(ctx.per_day):
                rj = rows[ctx.slot[rows] == j]
                a[j] = _solve(f["G"][rj].sum(0)[:p, :p], f["b"][rj].sum(0)[:p], lam)
            coef = {"a": a}
        else:
            G, Gtr = _take(f["G"], rows).sum(0)[:p, :p], _take(f["Gtr"], rows).sum(0)[:p, :p]
            b, btr = _take(f["b"], rows).sum(0)[:p], _take(f["btr"], rows).sum(0)[:p]
            coef = _fit_coef(G, Gtr, b, btr, self.struct, lam)
        out = {"coef": coef, "p": p}
        if self.geom == "euc":
            out["floor"] = float(ctx.lmin[rows].min())    # smallest eigenvalue seen in training
        return out

    def step(self, ctx, params, idx):
        x = _take(self.feats(ctx)["X"], idx, params["p"])
        coef = params["coef"]
        if self.struct == "slot":
            coef = {"a": coef["a"][ctx.slot[idx]]}
        return _combine(x, coef)

    def raw(self, ctx, params, idx):
        return ctx.cov[idx - 1] + self.step(ctx, params, idx)

    def predict_core(self, ctx, params, idx):
        if self.geom == "euc":
            return project_spd(self.raw(ctx, params, idx), params["floor"])
        u = _bounded(self.step(ctx, params, idx))
        if self.geom == "le":
            return expm(ctx.logs[idx - 1] + u)
        r = ctx.roots[0][idx - 1]
        return sym(r @ expm(u) @ r)

    def coef(self, params):
        return params["coef"]

    def diagnostics(self, ctx, params, idx):
        return super().diagnostics(ctx, params, idx) if self.geom == "euc" else {}


# ---------------------------------------------------------------------------------------------- level smoothers

class EWMA(Model):
    """F[t] = M_{t-1}: geodesic EWMA (airm), exponential of the EWMA of logs (le), or the usual EWMA (euc).
    alpha chosen on the validation block; nothing else is fitted."""

    ALPHAS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0)

    def __init__(self, geom: str, alphas=None, **kw):
        super().__init__(**kw)
        self.geom, self.alphas = geom, tuple(self.ALPHAS if alphas is None else alphas)
        self.own_loss = {"airm": "airm", "euc": "frobenius", "le": "logeuclid"}[geom]

    def grid(self, ctx):
        return [{"alpha": a} for a in self.alphas]

    def _levels(self, ctx):
        return ctx.get(("ewma", self.geom, self.alphas), lambda: ewma_levels(ctx.cov, self.alphas, self.geom))

    def fit_core(self, ctx, rows, h):
        return {"ia": self.alphas.index(h["alpha"])}

    def predict_core(self, ctx, params, idx):
        return self._levels(ctx)[params["ia"], idx - 1]


class HAR(Model):
    """Z^_t = mu + sum_j b_j (mean(Z[t-h_j .. t-1]) - mu) in a chart Z, mapped back to SPD(n).

    chart "le": Z = logm(S); "tm": Z = logm(M^-1/2 S M^-1/2), the tangent space at the Frechet mean M of the
    training matrices; "euc": Z = S (projected to SPD when needed). mu is the training mean of Z, b scalar
    coefficients by least squares ("tf": separate for trace and trace-free parts). The set of horizons is chosen
    on the validation block. sum_j b_j < 1 pulls the forecast toward the long-run mean."""

    def __init__(self, chart: str, horizon_sets=None, struct: str = "scalar", **kw):
        super().__init__(**kw)
        self.chart, self.horizon_sets, self.struct = chart, horizon_sets, struct
        self.own_loss = {"tm": "airm", "euc": "frobenius", "le": "logeuclid"}[chart]

    def sets(self, ctx):
        if self.horizon_sets is not None:
            return [tuple(s) for s in self.horizon_sets]
        k = ctx.per_day
        out = [(1, 5 * k), (1, 5 * k, 22 * k), (1, 2 * k, 10 * k, 44 * k)]
        if k > 1:
            out.insert(2, (1, k, 5 * k, 22 * k))
        return out

    def grid(self, ctx):
        return [{"horizons": s} for s in self.sets(ctx)]

    def warm(self, ctx):
        return max(max(s) for s in self.sets(ctx))

    def _chart(self, ctx, rows):
        def build():
            mr = None
            if self.chart == "euc":
                z = ctx.cov
            elif self.chart == "le":
                z = ctx.logs
            else:
                mr, mir = roots(_frechet(ctx, rows))
                z = logm(sym(mir @ ctx.cov @ mir))
            return {"Z": z, "C": np.concatenate([np.zeros((1, ctx.n, ctx.n)), np.cumsum(z, 0)]), "mr": mr}
        tm = self.chart == "tm"
        return ctx.get(("har", self.chart) + (_rowkey(rows) if tm else ()), build, fold=tm)

    @staticmethod
    def _x(ch, idx, hs, mu):
        return np.stack([(ch["C"][idx] - ch["C"][idx - h]) / h - mu for h in hs], 1)   # rows use Z[idx-h .. idx-1]

    def fit_core(self, ctx, rows, h):
        ch = self._chart(ctx, rows)
        mu = ch["Z"][rows].mean(0)
        out = {"ch": ch, "mu": mu, "coef": _fit_coef(*_gram(self._x(ch, rows, h["horizons"], mu), ch["Z"][rows] - mu), self.struct)}
        if self.chart == "euc":
            out["floor"] = float(ctx.lmin[rows].min())
        return out

    def raw(self, ctx, params, idx):
        return params["mu"] + _combine(self._x(params["ch"], idx, params["h"]["horizons"], params["mu"]), params["coef"])

    def predict_core(self, ctx, params, idx):
        z = self.raw(ctx, params, idx)
        if self.chart == "euc":
            return project_spd(z, params["floor"])
        if self.chart == "le":
            return expm(z)
        mr = params["ch"]["mr"]
        return sym(mr @ expm(z) @ mr)

    def coef(self, params):
        return params["coef"]

    def diagnostics(self, ctx, params, idx):
        return super().diagnostics(ctx, params, idx) if self.chart == "euc" else {}


class MultiScale(Model):
    """Intrinsic HAR. With B the base point and E_j the geodesic EWMA levels of spans h_j (alpha = 2/(h+1)),
        S^_t = Exp_B( sum_j b_j Log_B(E_j) + b_M Log_B(M) ),
    M the Frechet mean of the training matrices, b by least squares in the metric at B.
    base "last": B = S_{t-1}. base "level": B = the level of the first span, and Log_B(S_{t-1}) is a regressor.
    Every ingredient is equivariant under S -> G S G'."""

    def __init__(self, span_sets=None, base: str = "last", **kw):
        super().__init__(**kw)
        self.span_sets, self.base = span_sets, base

    def sets(self, ctx):
        if self.span_sets is not None:
            return [tuple(s) for s in self.span_sets]
        k = ctx.per_day
        k2 = max(k, 2)
        return [(5 * k, 22 * k), (k2, 5 * k, 22 * k), (2 * k2, 10 * k, 44 * k)]

    def grid(self, ctx):
        return [{"spans": s} for s in self.sets(ctx)]

    def warm(self, ctx):
        return max(max(s) for s in self.sets(ctx))

    def _base(self, ctx, spans):
        """Roots of the base point of row t (uses cov[:t]); row 0 is a placeholder."""
        def build():
            b = ctx.cov if self.base == "last" else ctx.levels(2 / (spans[0] + 1))
            r, ir = roots(b)
            r, ir = _lag(r), _lag(ir)
            return r, ir, logm(sym(ir @ ctx.cov @ ir))    # third entry is the target (row t uses cov[t])
        return ctx.get(("ms_base", self.base, self._b0(spans)), build)

    def _b0(self, spans):
        return spans[0] if self.base == "level" else 0

    def _x(self, ctx, spans, mean, rows_key):
        """(T, J, n, n) regressors in whitened coordinates at the base point; row t uses cov[:t]."""
        _, ir, _ = self._base(ctx, spans)

        b0 = self._b0(spans)

        def wlog(pts):                                    # pts[t-1] seen from the base of row t
            return logm(sym(ir @ _lag(pts) @ ir))

        def level(h):
            return ctx.get(("ms_x", self.base, b0, h), lambda: wlog(ctx.levels(2 / (h + 1))))

        cols = [ctx.get(("ms_x", self.base, b0, "last"), lambda: wlog(ctx.cov))] if self.base == "level" else []
        cols += [level(h) for h in (spans[1:] if self.base == "level" else spans)]
        cols.append(ctx.get(("ms_mean", self.base, b0, rows_key), lambda: logm(sym(ir @ mean @ ir)), fold=True))
        return cols

    def fit_core(self, ctx, rows, h):
        key = _rowkey(rows)
        mean = _frechet(ctx, rows)
        cols = self._x(ctx, h["spans"], mean, key)
        y = self._base(ctx, h["spans"])[2]                # target: whitened Log_B(S_t)
        x = np.stack([c[rows] for c in cols], 1)
        return {"coef": _fit_coef(*_gram(x, y[rows]), "scalar"), "mean": mean, "key": key}

    def predict_core(self, ctx, params, idx):
        spans = params["h"]["spans"]
        cols = self._x(ctx, spans, params["mean"], params["key"])
        r = self._base(ctx, spans)[0][idx]
        return sym(r @ expm(_combine(np.stack([c[idx] for c in cols], 1), params["coef"])) @ r)

    def coef(self, params):
        return params["coef"]


# ---------------------------------------------------------------------------------------------- time of day

class SlotTransform:
    """A normalisation of the series by window slot, fitted on the training indices.

    mode "fr":  Z = M_j^-1/2 S M_j^-1/2, M_j the Frechet mean of the training matrices of slot j (AIRM distances
                within a slot are unchanged; across slots they are not, and the map is equivariant only under
                orthogonal G because the identity is not an equivariant reference point)
         "frt": Z = E_j S E_j', E_j = (M M_j^-1)^1/2 with M the Frechet mean of all training matrices: the
                isometry that carries M_j to M along the geodesic. Equivariant under every invertible G.
         "frtw": "frt" followed by whitening with M: Z = M^-1/2 E_j S E_j' M^-1/2. Slot means go to the identity
                as in "fr", but G S G' gives the same Z up to one rotation common to all slots, so any model that
                is equivariant under rotations (Euclidean, log-Euclidean) becomes equivariant under every G
         "wg":  Z = M^-1/2 S M^-1/2 with the Frechet mean M of all training matrices (no slot structure:
                separates the effect of whitening from the effect of the time of day)
         "ar":  as "fr" with the arithmetic mean of the slot
         "vol": Z = D_j^-1 S D_j^-1, D_j the square roots of the diagonal of the arithmetic slot mean
         "lm":  Z = expm(logm S - mean log of the slot + mean log of all), the log-Euclidean analogue
    """

    def __init__(self, mode: str, ctx: Ctx, train: np.ndarray):
        self.mode = mode
        cov, slot, k, n = ctx.cov, ctx.slot, ctx.per_day, ctx.n
        tr_slot = slot[train]
        if mode == "lm":
            logs = ctx.logs
            self.shift = np.stack([logs[train[tr_slot == j]].mean(0) for j in range(k)]) - logs[train].mean(0)
            z = expm(logs - self.shift[slot])
        else:
            if mode == "fr":
                a = np.stack([roots(airm.frechet_mean(cov[train[tr_slot == j]]))[1] for j in range(k)])
            elif mode in ("frt", "frtw"):
                m = airm.frechet_mean(cov[train])
                a = np.empty((k, n, n))
                for j in range(k):
                    r, ir = roots(airm.frechet_mean(cov[train[tr_slot == j]]))
                    a[j] = r @ airm.sqrtm(sym(ir @ m @ ir)) @ ir
                if mode == "frtw":
                    a = roots(m)[1] @ a
            elif mode == "wg":
                a = np.broadcast_to(roots(airm.frechet_mean(cov[train]))[1], (k, n, n)).copy()
            elif mode == "ar":
                a = np.stack([roots(cov[train[tr_slot == j]].mean(0))[1] for j in range(k)])
            elif mode == "vol":
                a = np.stack([np.diag(1 / np.sqrt(np.diag(cov[train[tr_slot == j]].mean(0)))) for j in range(k)])
            else:
                raise ValueError(mode)
            self.a, self.ainv = a, np.linalg.inv(a)
            z = sym(a[slot] @ cov @ _t(a[slot]))
        self.ctx = Ctx(z, slot)

    def inverse(self, f: np.ndarray, slot: np.ndarray) -> np.ndarray:
        if self.mode == "lm":
            return expm(logm(f) + self.shift[slot])
        b = self.ainv[slot]
        return sym(b @ f @ _t(b))


class Deseason:
    """Fit the slot normalisation on the training indices, run `base` on the normalised series, and map each
    forecast back with the normalisation of its own slot."""

    def __init__(self, base: Model, mode: str):
        self.base, self.mode = base, mode

    def _tf(self, ctx, train):
        return ctx.get(("deseason", self.mode, _rowkey(np.asarray(train))), lambda: SlotTransform(self.mode, ctx, np.asarray(train)), fold=True)

    def fit(self, ctx, train):
        tf = self._tf(ctx, train)
        return {"tf": tf, "base": self.base.fit(tf.ctx, train)}

    def predict(self, ctx, params, idx):
        idx = np.asarray(idx)
        return params["tf"].inverse(self.base.predict(params["tf"].ctx, params["base"], idx), ctx.slot[idx])

    def describe(self, params):
        return self.base.describe(params["base"])

    def diagnostics(self, ctx, params, idx):
        return self.base.diagnostics(params["tf"].ctx, params["base"], idx)


# ---------------------------------------------------------------------------------------------- running

def forecast_folds(model, cov: np.ndarray, slot: np.ndarray, folds, ctx: Ctx | None = None):
    """Forecasts on the test indices of every fold: F (T, n, n) with NaN elsewhere, and one description per fold."""
    ctx = Ctx(cov, slot) if ctx is None else ctx
    F = np.full(ctx.cov.shape, np.nan)
    info = []
    for fold in folds:
        params = model.fit(ctx, fold.train)
        F[fold.test] = model.predict(ctx, params, fold.test)
        d = model.describe(params)
        d.update(model.diagnostics(ctx, params, fold.test))
        info.append(d)
        ctx.clear_fold()
    return F, info
