"""Round three, idea 4: the proposal's step model fitted by the loss it is scored on.

The model keeps the intrinsic structure. With the last matrix B = S_{t-1} as base point and X[t, k] the past steps
Log_{S_s}(S_{s+1}), s = t-2-k, parallel-transported to B and written in coordinates whitened at B,

    U_t = sum_k a_k X[t, k]   (+ optional terms, all linear in the parameters)
    F_t = e^{b} B^(1/2) expm(U_t) B^(1/2)

The frozen model (`fin_riem_ar`) chooses a by least squares in the affine-invariant norm, min sum_t |Y_t - U_t|^2 with
Y_t = logm(B^-1/2 S_t B^-1/2). Here the parameters minimise the mean Stein loss

    L(F, S) = tr(F^-1 S) - log det(F^-1 S) - n = e^{-b} tr(expm(-U) C) + tr(U) + n b - log det C - n,   C = B^-1/2 S B^-1/2,

which is smooth in the parameters. Its gradient with respect to U is  I - e^{-b} Dexp(-U)[C], where Dexp is the
Frechet derivative of the matrix exponential (Daleckii-Krein: with -U = Q diag(x) Q', Dexp(-U)[C] = Q (D o Q'CQ) Q',
D_ij the divided differences of exp at x_i, x_j). Everything is exact; the tests compare it with finite differences.

Why an intercept b belongs to the model. Along a geodesic log det is linear and parallel transport keeps the trace of
a whitened tangent vector, so log det F_t = log det S_{t-1} + sum_k a_k tr X[t, k]: with coefficients a only, the mean
log-determinant of the forecast equals that of the data whatever a is. The Stein-optimal forecast is the conditional
mean E[S_t | past], whose log-determinant is above the mean of log det S_t (Jensen; for Wishart noise by the factor of
`wishart_log_bias`). No choice of a can supply that. A constant tangent vector field V(S) with V(A S A') = A V(S) A'
for every invertible A must be b S (in whitened coordinates it commutes with every rotation), so the scalar b is the
only equivariant intercept, and the first-order condition of the Stein loss for b is mean tr(F^-1 S) / n = 1: the
scale factor of the frozen design, fitted jointly with a instead of after it.

Options (every one keeps F(A S A') = A F(S) A'):
    intercept "slot"     b depends on the window slot of the target (a time-of-day level)
    split                separate coefficients for the trace part of a step (the level) and the trace-free part
    slot_coef            a_k + d_{j,k} for target slot j, the deviations d shrunk to zero by their own ridge
    frame                a symmetric matrix B_j per slot (or one for all): a tangent vector at the Frechet mean M of
                         the training matrices, parallel-transported from M to S_{t-1} and added to U_t. It is the
                         intercept of the step regression in a fixed frame (per-direction scale and a time-of-day
                         drift); its trace-free part has a ridge.
    shape "decay"        a_k = c_1 th_1^(k+1) + c_2 th_2^(k+1) over P lags, (c_1, c_2) fitted, rates from a grid
    geom "le"            the log-chart twin: U_t = logm(S_{t-1}) + sum_k a_k (logm S_{s+1} - logm S_s), F = e^b expm(U_t)
    fit "ls"             least squares for a (the frozen fit) with b = log of the training mean of tr(F^-1 S)/n
    fit "hybrid"         least squares for the dynamics (a), Stein loss for the intercepts (b, B) and the gain
    gain "one"|"split"   (hybrid) the least-squares step is multiplied by a scalar g, or its trace part by g_level and its
                         trace-free part by g_shape; g is fitted by Stein loss (one or two parameters for the dynamics)
    revert               one more regressor, Log at S_{t-1} of the Frechet mean M of the training rows (log chart: the mean
                         log minus the last log): a pull to the long-run mean, which the step model does not have (its
                         implied weights on past matrices sum to one). Its coefficient is the last entry of a.
    anchors (mu, ...)    the Stein fit of a is penalised by mu/2 * s2 * |a - a_ls|^2 instead of the ridge to zero; mu is
                         chosen on the validation block with the lags (mu -> infinity is the least-squares fit)
    clip q               the Stein fit sees winsorised targets: the eigenvalues of the whitened step to the target,
                         logm(S_{t-1}^-1/2 S_t S_{t-1}^-1/2), are clipped at the q-quantile (over the training rows) of the
                         largest absolute eigenvalue; with recal the scalar intercept is then reset on the real targets

`AlignedStein` runs a model on the series with the time of day aligned by transport (and, with stretch, the slot
dispersions equalised by the power map Z -> Z^(s_j)); the Stein loss is then evaluated in the original coordinates,
through the inverse power map (`stein_terms` with `power`). `OnlineScale` multiplies by an exponentially weighted
mean of tr(F^-1 S)/n over the windows before the target. `LevelsAR` is the variant whose base point is a geodesic
smoother of the past matrices.

Interface as in spdcov.riem_models: fit(ctx, train) -> params, predict(ctx, params, idx), describe(params). F[t] uses
cov[:t]; everything fitted uses the training indices. No random numbers: L-BFGS-B from the least-squares solution.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from spdcov import airm
from spdcov.airm import logm, sqrtm, sym, unvech, vech
from spdcov.evaluate import LOSSES
from spdcov.riem_models import Ctx, _rowkey, _t, _tr, roots
from spdcov.riem_models2 import THETA_PAIRS, THETAS

__all__ = [
    "sinhc", "exp_dd", "dexp", "dlog", "stein_terms", "stein_loss", "step_features", "decay_features", "SteinAR",
    "LevelsAR", "AlignedStein", "OnlineScale", "implied_weights", "online_kappa", "target_of",
]

BOUND = 30.0   # eigenvalues of a tangent step are clipped here when a forecast is formed (never reached by a fit)


# ---------------------------------------------------------------------------------------------- matrix calculus

def sinhc(z: np.ndarray) -> np.ndarray:
    """sinh(z) / z, with the series 1 + z^2/6 near zero."""
    z = np.asarray(z, float)
    small = np.abs(z) < 1e-3
    zs = np.where(small, 1.0, z)
    return np.where(small, 1.0 + z * z / 6.0, np.sinh(zs) / zs)


def exp_dd(x: np.ndarray) -> np.ndarray:
    """First divided differences of exp at the points x (..., n): D_ij = (e^x_i - e^x_j) / (x_i - x_j), D_ii = e^x_i,
    computed as e^((x_i + x_j)/2) sinhc((x_i - x_j)/2), which is stable for close points."""
    h = 0.5 * (x[..., :, None] + x[..., None, :])
    z = 0.5 * (x[..., :, None] - x[..., None, :])
    return np.exp(h) * sinhc(z)


def dexp(u: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Frechet derivative of expm at the symmetric matrix u in the symmetric direction h (self-adjoint in h)."""
    lam, q = np.linalg.eigh(u)
    return q @ (exp_dd(lam) * (_t(q) @ h @ q)) @ _t(q)


def dlog(f: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Frechet derivative of logm at the SPD matrix f in the symmetric direction h (the inverse of dexp at logm f)."""
    mu, p = np.linalg.eigh(f)
    return p @ ((_t(p) @ h @ p) / exp_dd(np.log(mu))) @ _t(p)


def stein_terms(U: np.ndarray, C: np.ndarray, base_root: np.ndarray | None = None, power: np.ndarray | None = None,
                grad: bool = True):
    """The two parts of the Stein loss of the forecast built from the tangent matrices U (m, n, n), and their
    derivatives with respect to U.

    base_root None, power None:  F = expm(U), target C (for the intrinsic model C is the target whitened at the base
                                 point; for the log chart U is the log of the forecast and C the target itself)
    base_root None, power s:     F = expm(U / s)
    base_root R,    power s:     F = (R expm(U) R)^(1/s)   (the model runs on matrices raised to the power s)

    Returns A (m,) = tr(F^-1 C), B (m,) = log det F, dA (m, n, n) = dA/dU, cB (m,) with dB/dU = cB I.
    The Stein loss of e^b F is e^-b A + B + n b - log det C - n."""
    m, n = U.shape[0], U.shape[-1]
    s = None if power is None else np.asarray(power, float)
    if base_root is None:
        lam, q = np.linalg.eigh(U)
        x = -lam if s is None else -lam / s[:, None]
        ct = _t(q) @ C @ q
        A = (np.exp(x) * np.einsum("mii->mi", ct)).sum(-1)
        cB = np.ones(m) if s is None else 1.0 / s
        B = lam.sum(-1) * cB
        if not grad:
            return A, B, None, cB
        dA = -(q @ (exp_dd(x) * ct) @ _t(q)) * cB[:, None, None]
        return A, B, dA, cB
    if s is None:
        s = np.ones(m)
    lam, q = np.linalg.eigh(U)
    fz = sym(base_root @ ((q * np.exp(lam)[:, None, :]) @ _t(q)) @ base_root)
    mu, p = np.linalg.eigh(fz)
    l = np.log(mu)
    ct = _t(p) @ C @ p
    x = -l / s[:, None]
    A = (np.exp(x) * np.einsum("mii->mi", ct)).sum(-1)
    cB = 1.0 / s
    B = l.sum(-1) * cB
    if not grad:
        return A, B, None, cB
    # A = tr(expm(-H/s) C), H = logm(fz): dA/dH = -(1/s) Dexp(-H/s)[C]; dA/dfz = Dlog(fz)[dA/dH] (same eigenvectors);
    # dA/dE = R dA/dfz R with E = expm(U); dA/dU = Dexp(U)[dA/dE]
    g_f = p @ (-(exp_dd(x) * ct) * cB[:, None, None] / exp_dd(l)) @ _t(p)
    g_e = base_root @ g_f @ base_root
    dA = q @ (exp_dd(lam) * (_t(q) @ g_e @ q)) @ _t(q)
    return A, B, sym(dA), cB


def stein_loss(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """tr(F^-1 C) - log det(F^-1 C) - n per row (the same number as spdcov.evaluate.loss_qlike)."""
    m = np.linalg.solve(f, c)
    return _tr(m) - np.linalg.slogdet(m)[1] - f.shape[-1]


def implied_weights(a: np.ndarray) -> np.ndarray:
    """Weights on the past matrices S_{t-1}, S_{t-2}, ..., S_{t-1-p} implied by step coefficients a_0..a_{p-1} in a
    flat chart: log F = log S_{t-1} + sum_k a_k (log S_{t-1-k} - log S_{t-2-k}) = sum_j w_j log S_{t-1-j} with
    w_0 = 1 + a_0, w_j = a_j - a_{j-1}, w_p = -a_{p-1}. They sum to one."""
    a = np.asarray(a, float)
    return np.concatenate([[1.0 + a[0]], a[1:] - a[:-1], [-a[-1]]])


def online_kappa(rho: np.ndarray, rows: np.ndarray, idx: np.ndarray, half_life: float) -> np.ndarray:
    """kappa[j] for the targets idx[j] (all after rows[-1]): the exponentially weighted mean of rho over the windows
    `rows` (weights lam^age, lam = 0.5^(1 / half_life), half_life in windows) and over every window after them and
    before the target. kappa of a target uses rho of earlier windows only."""
    lam = 0.5 ** (1.0 / half_life)
    first, last = int(rows[-1]) + 1, int(np.max(idx))
    wts = lam ** np.arange(len(rows))[::-1]
    num, den = float((wts * rho[rows]).sum()), float(wts.sum())
    out = np.empty(last + 1)
    for t in range(first, last + 1):
        out[t] = num / den
        num, den = lam * num + rho[t], lam * den + 1.0
    return out[idx]


def target_of(ctx: Ctx) -> np.ndarray:
    """The series a model on ctx forecasts: ctx.cov, or the aligned series before the power map (AlignedStein)."""
    c = getattr(ctx, "cov_c", None)
    return ctx.cov if c is None else c


def _power_of(ctx: Ctx):
    return getattr(ctx, "power_row", None)


def _diag_pos(n: int) -> np.ndarray:
    i, j = np.triu_indices(n)
    return np.flatnonzero(i == j)


def _clip_sym(u: np.ndarray, bound: float = BOUND) -> np.ndarray:
    u = np.where(np.isfinite(u).all((-1, -2), keepdims=True), u, 0.0)
    if np.abs(u).max(initial=0.0) * u.shape[-1] <= bound:
        return u
    w, q = np.linalg.eigh(sym(u))
    return sym((q * np.clip(w, -bound, bound)[..., None, :]) @ _t(q))


def _expm_sym(u: np.ndarray) -> np.ndarray:
    w, q = np.linalg.eigh(u)
    return sym((q * np.exp(w)[..., None, :]) @ _t(q))


def _contig(rows: np.ndarray) -> bool:
    return len(rows) > 0 and int(rows[-1]) - int(rows[0]) + 1 == len(rows)


def _take(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return x[int(rows[0]):int(rows[-1]) + 1] if _contig(rows) else x[rows]


# ---------------------------------------------------------------------------------------------- features

def _steps(ctx: Ctx, geom: str):
    """Whitened steps W[s] (s -> s+1) and the generator of the lag-k regressor rows."""
    cov, T = ctx.cov, ctx.T
    if geom == "airm":
        r, ir = ctx.roots
        inner = sym(ir[:-1] @ cov[1:] @ ir[:-1])
        W = logm(inner)

        def lag(k):
            t = np.arange(k + 2, T)
            s = t - 2 - k
            Q = ir[t - 1] @ r[s] @ sqrtm(inner[s] if k == 0 else sym(ir[s] @ cov[t - 1] @ ir[s]))
            return t, vech(sym(Q @ W[s] @ _t(Q)))
        return W, inner, lag
    logs = ctx.logs
    Dv = vech(logs[1:] - logs[:-1])

    def lag(k):
        t = np.arange(k + 2, T)
        return t, Dv[t - 2 - k]
    return logs[1:] - logs[:-1], None, lag


def step_features(ctx: Ctx, geom: str, P: int) -> dict:
    """Regressors and targets of the step autoregression as vectors (vech with off-diagonals times sqrt 2, so that dot
    products are Frobenius inner products).

    X[t, k] (T, P, d): the step from s = t-2-k to s+1 brought to cov[t-1] (airm: parallel transport along the geodesic
    and whitening at cov[t-1]; le: the difference of logs). Row t uses cov[:t]. trX[t, k] its trace.
    Y[t]: the step from t-1 to t in the same coordinates (a target: uses cov[t]).
    C[t]: airm: cov[t] whitened at cov[t-1] (a target); le: None (the target is the matrix itself)."""
    def build():
        T, n = ctx.T, ctx.n
        d = n * (n + 1) // 2
        W, inner, lag = _steps(ctx, geom)
        X = np.zeros((T, P, d))
        for k in range(P):
            t, x = lag(k)
            if len(t) == 0:
                break
            X[t, k] = x
        Y = np.zeros((T, d))
        Y[1:] = vech(W)
        C = None
        if geom == "airm":
            C = np.empty((T, n, n))
            C[0] = np.eye(n)
            C[1:] = inner
        return {"X": X, "trX": X[:, :, _diag_pos(n)].sum(-1), "Y": Y, "C": C}
    return ctx.get(("stein_steps", geom, P), build)


def decay_features(ctx: Ctx, geom: str, thetas, P: int) -> dict:
    """Z[i, t] = sum_{k<P} theta_i^(k+1) X[t, k] (vech), without storing X; Y and C as in step_features."""
    def build():
        T, n = ctx.T, ctx.n
        d = n * (n + 1) // 2
        th = np.asarray(thetas, float)
        W, inner, lag = _steps(ctx, geom)
        Z = np.zeros((len(th), T, d))
        for k in range(P):
            t, x = lag(k)
            if len(t) == 0:
                break
            Z[:, t] += (th ** (k + 1))[:, None, None] * x[None]
        Y = np.zeros((T, d))
        Y[1:] = vech(W)
        C = None
        if geom == "airm":
            C = np.empty((T, n, n))
            C[0] = np.eye(n)
            C[1:] = inner
        return {"Z": Z, "trZ": Z[:, :, _diag_pos(n)].sum(-1), "Y": Y, "C": C}
    return ctx.get(("stein_decay", geom, tuple(thetas), P), build)


def slot_labels(ctx: Ctx, train: np.ndarray, min_count: int = 20) -> tuple[np.ndarray, int]:
    """Position (T,) of each window's slot among the slots with at least `min_count` training matrices; a slot with
    fewer takes the nearest slot that has enough (the earlier one on a tie). Returns the positions and their number."""
    k = ctx.per_day
    cnt = np.bincount(ctx.slot[train], minlength=k)
    ok = np.flatnonzero(cnt >= min_count)
    if len(ok) == 0:
        return np.zeros(ctx.T, int), 1
    target = np.array([int(np.argmin(np.abs(ok - j))) for j in range(k)])
    return target[ctx.slot], len(ok)


# ---------------------------------------------------------------------------------------------- the model

class _Data:
    """Everything the objective needs for one set of rows."""
    pass


class SteinAR:
    """The step autoregression with its parameters fitted by Stein loss (fit "stein") or by least squares (fit "ls").
    See the module docstring. Hyperparameters (number of lags and ridge, or the pair of decay rates) are chosen on
    the validation block (the last val_days days of the training rows) by `val` ("qlike" = Stein loss, or another key
    of evaluate.LOSSES), then the model is refitted on all training rows."""

    def __init__(self, geom: str = "airm", fit: str = "stein", shape: str = "free", lags=(8, 32, 64), ridges=(0.01, 0.1, 1.0),
                 P: int | None = None, pairs=THETA_PAIRS, thetas=THETAS, intercept: str | None = "scalar", split: bool = False,
                 slot_coef: bool = False, slot_ridge: float = 1.0, frame: str | None = None, frame_ridge: float = 1.0,
                 val: str = "qlike", val_days: int = 40, maxiter: int = 300, min_slot: int = 20, weights=None,
                 clip: float | None = None, recal: bool = False, gain: str | None = None, anchors=None, revert: bool = False,
                 frame_ridges=None):
        assert geom in ("airm", "le") and fit in ("stein", "ls", "hybrid") and shape in ("free", "decay")
        assert intercept in (None, "scalar", "slot") and frame in (None, "one", "slot") and gain in (None, "one", "split")
        if gain is not None and (fit != "hybrid" or split or slot_coef):
            raise ValueError("the gain rescales least-squares dynamics: fit must be 'hybrid'")
        if anchors is not None and (fit != "stein" or split or slot_coef):
            raise ValueError("the anchor pulls Stein-fitted lag coefficients to the least-squares ones")
        self.gain, self.anchors = gain, (None if anchors is None else tuple(anchors))
        if revert and (shape != "free" or split or slot_coef):
            raise ValueError("the reversion term is defined for free lag coefficients")
        self.revert = revert
        self.frame_ridges = None if frame_ridges is None else tuple(frame_ridges)
        if self.frame_ridges is not None and frame is None:
            raise ValueError("frame_ridges needs a frame intercept")
        self.geom, self.fit_kind, self.shape = geom, fit, shape
        self.lags, self.ridges = tuple(lags), tuple(ridges)
        self.P = (max(self.lags) if shape == "free" else 128) if P is None else P
        self.pairs, self.thetas = tuple(tuple(p) for p in pairs), tuple(thetas)
        self.intercept, self.split, self.slot_coef, self.slot_ridge = intercept, split, slot_coef, slot_ridge
        self.frame, self.frame_ridge = frame, frame_ridge
        self.val, self.val_days, self.maxiter, self.min_slot = val, val_days, maxiter, min_slot
        self.weights, self.clip, self.recal = weights, clip, recal
        if clip is not None and geom != "airm":
            raise ValueError("the winsorised target is defined for the intrinsic model")
        if frame is not None and geom != "airm":
            raise ValueError("the frame intercept is defined for the intrinsic model")

    # -- structure
    def grid(self, ctx: Ctx) -> list[dict]:
        if self.shape == "decay":
            return [{"theta": p, "ridge": lam} for p in self.pairs for lam in self.ridges[:1]]
        if self.anchors is not None:
            return [{"p": p, "ridge": lam, "anchor": mu} for p in self.lags for lam in self.ridges for mu in self.anchors]
        return [{"p": p, "ridge": lam} for p in self.lags for lam in self.ridges]

    def warm(self, ctx: Ctx) -> int:
        return self.P + 1 if self.shape == "free" else min(self.P, 22 * ctx.per_day) + 2

    def _feats(self, ctx: Ctx) -> dict:
        if self.shape == "free":
            return step_features(ctx, self.geom, self.P)
        return decay_features(ctx, self.geom, self.thetas, self.P)

    def _lag_x(self, ctx: Ctx, h: dict, rows: np.ndarray):
        f = self._feats(ctx)
        if self.shape == "free":
            p = h["p"]
            x, tx = _take(f["X"], rows), _take(f["trX"], rows)
            return (x if p == x.shape[1] else np.ascontiguousarray(x[:, :p])), tx[:, :p]
        i = [self.thetas.index(a) for a in h["theta"]]
        return np.stack([_take(f["Z"][j], rows) for j in i], 1), np.stack([_take(f["trZ"][j], rows) for j in i], 1)

    def _fold(self, ctx: Ctx, rows: np.ndarray) -> dict:
        """Quantities fitted on `rows` that the terms need: the slot positions and, for the frame intercept, the
        rotation that carries the frame whitened at the Frechet mean M of the rows to the frame whitened at cov[t-1]."""
        def build():
            out = {}
            out["pos"], out["K"] = slot_labels(ctx, rows, self.min_slot)
            if self.revert:                                          # row t: Log at cov[t-1] of the mean of the rows, whitened
                if self.geom == "airm":
                    m = airm.frechet_mean(ctx.cov[rows])
                    ir = ctx.roots[1]
                    rv = vech(logm(sym(ir @ m @ ir)))
                else:
                    rv = vech(ctx.logs[rows].mean(0) - ctx.logs)
                out["R"] = np.concatenate([rv[:1], rv[:-1]])
            if self.frame is not None:
                m = airm.frechet_mean(ctx.cov[rows])
                mr, mir = roots(m)
                r, ir = ctx.roots
                q = ir @ mr @ sqrtm(sym(mir @ ctx.cov @ mir))        # Q[t]: frame at M -> frame at cov[t]
                out["Q"] = np.concatenate([q[:1], q[:-1]])           # row t uses cov[t-1]
                out["M"] = m
            return out
        return ctx.get(("stein_fold", self.geom, self.frame, self.revert, self.min_slot, _rowkey(rows)), build, fold=True)

    def _data(self, ctx: Ctx, h: dict, rows: np.ndarray, fold: dict, target: bool = True) -> _Data:
        D = _Data()
        f = self._feats(ctx)
        D.X, D.trX = self._lag_x(ctx, h, rows)
        D.diag = _diag_pos(ctx.n)
        if self.revert:                                              # the reversion term is one more regressor (the last)
            r = fold["R"][rows]
            D.X = np.concatenate([D.X, r[:, None, :]], 1)
            D.trX = np.concatenate([D.trX, r[:, D.diag].sum(-1)[:, None]], 1)
        D.m, D.J, D.n = len(rows), D.X.shape[1], ctx.n
        power = _power_of(ctx)
        D.s = None if power is None else power[rows]
        D.root, D.U0 = None, None
        if self.geom == "airm":
            D.based = power is not None
            if D.based:
                D.root = ctx.roots[0][rows - 1]
        else:
            D.based = False
            D.U0 = vech(ctx.logs[rows - 1])
        D.root_out = ctx.roots[0][rows - 1] if self.geom == "airm" else None
        D.pos, D.K = fold["pos"][rows], fold["K"]
        D.Q = fold["Q"][rows] if self.frame is not None else None
        D.frame_ridge = float(h.get("frame_ridge", self.frame_ridge))
        if target:
            D.Y = _take(f["Y"], rows)
            if self.geom == "airm" and not D.based:
                D.C = _take(f["C"], rows)
            else:
                D.C = target_of(ctx)[rows]
            D.ld = np.linalg.slogdet(D.C)[1]
            D.w = None
            if self.weights is not None:
                w = np.asarray(self.weights(ctx, rows), float)
                D.w = w / w.mean()
        return D

    # -- parameters
    def _zero(self, D: _Data) -> dict:
        th = {"a": np.zeros(D.J)}
        if self.split:
            th["dtr"] = np.zeros(D.J)
        if self.slot_coef:
            th["da"] = np.zeros((D.K, D.J))
        if self.intercept == "scalar":
            th["b"] = np.zeros(1)
        elif self.intercept == "slot":
            th["b"] = np.zeros(D.K)
        if self.frame is not None:
            th["B"] = np.zeros((D.K if self.frame == "slot" else 1, D.n * (D.n + 1) // 2))
        if self.gain is not None:
            th["g"] = np.ones(1 if self.gain == "one" else 2)       # (shape, level) for "split"
        return th

    @staticmethod
    def _pack(th: dict) -> np.ndarray:
        return np.concatenate([np.ravel(th[k]) for k in th])

    @staticmethod
    def _unpack(x: np.ndarray, like: dict) -> dict:
        out, i = {}, 0
        for k, v in like.items():
            out[k] = x[i:i + v.size].reshape(v.shape)
            i += v.size
        return out

    def _step(self, th: dict, D: _Data) -> np.ndarray:
        """The step of the dynamics in vech coordinates (m, d), before the gain."""
        u = th["a"] @ D.X
        if "da" in th:
            u = u + np.einsum("mj,mjd->md", th["da"][D.pos], D.X)
        if "dtr" in th:
            u = u.copy()
            u[:, D.diag] += ((D.trX @ th["dtr"]) / D.n)[:, None]
        return u

    def _tangent(self, th: dict, D: _Data):
        """U (m, n, n) and the scalar shift (m,) for the parameters th."""
        u = self._step(th, D)
        if "g" in th:                                               # gain on the step: one, or (trace-free part, trace part)
            g = th["g"]
            tm = u[:, D.diag].mean(1)
            u = g[0] * u
            if g.size > 1:
                u[:, D.diag] += ((g[1] - g[0]) * tm)[:, None]
        if D.U0 is not None:
            u = u + D.U0
        U = unvech(u)
        if "B" in th:
            b = unvech(th["B"])[D.pos if th["B"].shape[0] > 1 else np.zeros(D.m, int)]
            U = U + D.Q @ b @ _t(D.Q)
        if "b" in th:
            shift = th["b"][D.pos] if th["b"].size > 1 else np.full(D.m, th["b"][0])
        else:
            shift = np.zeros(D.m)
        return U, shift

    def _loss_rows(self, th: dict, D: _Data, grad: bool = False):
        U, shift = self._tangent(th, D)
        A, B, dA, cB = stein_terms(U, D.C, D.root if D.based else None, D.s, grad)
        e = np.exp(-shift)
        loss = e * A + B + D.n * shift - D.ld - D.n
        if D.based:
            loss = loss + 0.0      # B already holds log det of the forecast in the target's coordinates
        return loss, (U, shift, A, dA, cB, e)

    def _penalty_scale(self, D: _Data) -> float:
        return float((D.X ** 2).sum() / (D.m * D.J))

    def _objective(self, x: np.ndarray, like: dict, D: _Data, lam: float, s2: float, fixed: dict | None = None,
                   anchor: tuple | None = None):
        th = self._unpack(x, like)
        if fixed:
            th = {**fixed, **th}
        with np.errstate(over="ignore", invalid="ignore"):
            loss, (U, shift, A, dA, cB, e) = self._loss_rows(th, D, True)
        if not np.isfinite(loss).all():
            return 1e30, np.zeros_like(x)
        w = np.ones(D.m) if D.w is None else D.w
        f = float((w * loss).mean())
        gU = (w * e)[:, None, None] * dA
        gU[:, np.arange(D.n), np.arange(D.n)] += (w * cB)[:, None]
        gv = vech(gU)
        xr = (D.X @ gv[:, :, None])[..., 0]                         # (m, J)
        if "g" in th:                                               # chain rule through the gain
            xr = th["g"][0] * xr
            if th["g"].size > 1:
                xr = xr + (th["g"][1] - th["g"][0]) / D.n * D.trX * _tr(gU)[:, None]
        if anchor is not None:                                      # pull to the least-squares coefficients instead of zero
            da = th["a"] - anchor[1]
            g = {"a": xr.sum(0) / D.m + anchor[0] * s2 * da}
            f += 0.5 * anchor[0] * s2 * float(da @ da)
        else:
            g = {"a": xr.sum(0) / D.m + lam * s2 * th["a"]}
            f += 0.5 * lam * s2 * float(th["a"] @ th["a"])
        if "g" in th:
            st = self._step(th, D)
            tm = st[:, D.diag].mean(1)
            full = float((gv * st).sum()) / D.m                     # <gU, step> in the vech isometry
            lev = float((_tr(gU) * tm).sum()) / D.m                 # <gU, (tr step / n) I>
            g["g"] = np.array([full]) if th["g"].size == 1 else np.array([full - lev, lev])
        if "dtr" in th:
            g["dtr"] = (D.trX * _tr(gU)[:, None]).sum(0) / (D.n * D.m) + lam * s2 * th["dtr"]
            f += 0.5 * lam * s2 * float(th["dtr"] @ th["dtr"])
        if "da" in th:
            ga = np.zeros_like(th["da"])
            np.add.at(ga, D.pos, xr)
            g["da"] = ga / D.m + self.slot_ridge * s2 * th["da"]
            f += 0.5 * self.slot_ridge * s2 * float((th["da"] ** 2).sum())
        if "b" in th:
            gb = w * (D.n - e * A)
            g["b"] = (np.bincount(D.pos, gb, minlength=D.K) if th["b"].size > 1 else np.array([gb.sum()])) / D.m
        if "B" in th:
            r = _t(D.Q) @ gU @ D.Q
            if th["B"].shape[0] > 1:
                acc = np.zeros((D.K, D.n, D.n))
                np.add.at(acc, D.pos, r)
            else:
                acc = r.sum(0, keepdims=True)
            btf = th["B"].copy()
            btf[:, D.diag] -= btf[:, D.diag].mean(1, keepdims=True)
            g["B"] = vech(acc) / D.m + D.frame_ridge * btf
            f += 0.5 * D.frame_ridge * float((btf ** 2).sum())
        return f, np.concatenate([np.ravel(g[k]) for k in like])

    # -- fitting
    def _ls(self, D: _Data, lam: float) -> np.ndarray:
        """Least squares for the lag coefficients with the ridge of the frozen model (relative to the mean diagonal
        of the Gram matrix)."""
        G, b = np.zeros((D.J, D.J)), np.zeros(D.J)
        for i in range(0, D.m, 512):
            x = D.X[i:i + 512]
            xf = x.transpose(0, 2, 1).reshape(-1, D.J)
            G += xf.T @ xf
            b += xf.T @ D.Y[i:i + 512].reshape(-1)
        s = np.trace(G) / D.J
        if not s > 0:
            return np.zeros(D.J)
        return np.linalg.lstsq(G / s + lam * np.eye(D.J), b / s, rcond=None)[0]

    def _kappa_start(self, th: dict, D: _Data) -> dict:
        """b = log of the mean of tr(F^-1 S)/n over the rows (per slot for the slot intercept): the Stein-optimal
        scalar for fixed lag coefficients."""
        if "b" not in th:
            return th
        th["b"] = np.zeros_like(th["b"])
        _, (U, shift, A, dA, cB, e) = self._loss_rows(th, D, False)
        if th["b"].size > 1:
            cnt = np.maximum(np.bincount(D.pos, minlength=D.K), 1)
            th["b"] = np.log(np.bincount(D.pos, A, minlength=D.K) / cnt / D.n)
        else:
            th["b"] = np.array([np.log(A.mean() / D.n)])
        return th

    DYNAMIC = ("a", "dtr", "da")     # parameters of the dynamics; fit "hybrid" keeps them at least squares

    def _winsorise(self, D: _Data) -> dict:
        """Replace the targets of the rows by winsorised ones: with W the target whitened at the point the forecast
        starts from (the last matrix; in the aligned design with the power map, the last matrix of the model's series
        taken to the power 1/s of the target's slot), the eigenvalues of logm(W) are clipped at +-c, c the `clip`
        quantile over the rows of the largest absolute eigenvalue. The operation commutes with S -> A S A' (it acts on
        the spectrum of S_{t-1}^-1 S_t). Returns the originals."""
        if D.U0 is not None:
            raise ValueError("the winsorised target is defined for the intrinsic model")
        keep = {"C": D.C, "ld": D.ld}
        if D.based:                                  # D.C is in the target's coordinates; whiten at root^(2/s)
            w, v = np.linalg.eigh(D.root)
            hw = w ** (1.0 / D.s[:, None])           # eigenvalues of the square root of the base
            b = sym((v * hw[:, None, :]) @ _t(v))
            ib = sym((v / hw[:, None, :]) @ _t(v))
            W = sym(ib @ D.C @ ib)
        else:
            W = D.C
        lam, q = np.linalg.eigh(W)
        l = np.log(lam)
        c = float(np.quantile(np.abs(l).max(-1), self.clip))
        lc = np.clip(l, -c, c)
        Wc = sym((q * np.exp(lc)[:, None, :]) @ _t(q))
        D.C = sym(b @ Wc @ b) if D.based else Wc
        D.ld = np.linalg.slogdet(D.C)[1]
        keep["threshold"], keep["n_clipped"] = c, int((np.abs(l).max(-1) > c).sum())
        return keep

    def _fit1(self, ctx: Ctx, rows: np.ndarray, h: dict, fold: dict, start: dict | None = None) -> dict:
        D = self._data(ctx, h, rows, fold)
        lam = float(h.get("ridge", 0.0))
        th = self._zero(D)
        th["a"] = self._ls(D, lam)
        th = self._kappa_start(th, D)
        out = {"h": h, "fold": fold, "n_fit": D.m, "ls_a": th["a"].copy(), "ls_b": th["b"].copy() if "b" in th else None}
        out["train_loss_ls"] = float(self._loss_rows(th, D)[0].mean())
        free = [k for k in th if self.fit_kind == "stein" or k not in self.DYNAMIC]
        if self.fit_kind == "ls" or (self.fit_kind == "hybrid" and free in ([], ["b"])):
            free = []                                   # the intercept alone has the closed form of _kappa_start
        if free:
            keep = self._winsorise(D) if self.clip is not None else None
            if keep is not None:
                th = self._kappa_start(th, D)
                out["clip_threshold"], out["n_clipped"] = keep["threshold"], keep["n_clipped"]
            s2 = self._penalty_scale(D)
            if start is not None and all(k in start and start[k].shape == v.shape for k, v in th.items()):
                th = {k: (start[k].copy() if k in free else th[k]) for k in th}
            like = {k: th[k] for k in free}
            fixed = {k: th[k] for k in th if k not in free}
            anchor = (float(h["anchor"]), out["ls_a"]) if "anchor" in h else None
            out["objective_start"] = float(self._objective(self._pack(like), like, D, lam, s2, fixed, anchor)[0])
            res = minimize(self._objective, self._pack(like), args=(like, D, lam, s2, fixed, anchor), jac=True, method="L-BFGS-B",
                           options={"maxiter": self.maxiter, "maxcor": 20, "ftol": 1e-11, "gtol": 1e-7})
            th = {**fixed, **{k: v.copy() for k, v in self._unpack(res.x, like).items()}}
            th = {k: th[k] for k in self._zero(D)}      # the fixed order of the parameters
            out.update({"n_iter": int(res.nit), "n_eval": int(res.nfev), "grad_max": float(np.abs(res.jac).max()),
                        "objective": float(res.fun)})
            if keep is not None:
                D.C, D.ld = keep["C"], keep["ld"]
                if self.recal:
                    th = self._kappa_start(th, D)
            out["train_loss"] = float(self._loss_rows(th, D)[0].mean())
        else:
            out["train_loss"] = out["train_loss_ls"]
        out["theta"] = th
        return out

    def fit(self, ctx: Ctx, train: np.ndarray) -> dict:
        train = np.asarray(train)
        rows = train[train >= self.warm(ctx)]
        grid = self.grid(ctx)
        table, best, start = [], 0, None
        if len(grid) > 1:
            nv = min(self.val_days * ctx.per_day, len(rows) // 3)
            fit_rows, val_rows = rows[:-nv], rows[-nv:]
            fold = self._fold(ctx, fit_rows)
            fn = LOSSES[self.val]
            fits = []
            for h in grid:
                p = self._fit1(ctx, fit_rows, h, fold)
                with np.errstate(all="ignore"):
                    try:
                        loss = float(fn(self.predict(ctx, p, val_rows), target_of(ctx)[val_rows]).mean())
                    except np.linalg.LinAlgError:
                        loss = np.inf
                table.append(loss if np.isfinite(loss) else np.inf)
                fits.append(p["theta"])
            best = int(np.argmin(table))
            start = fits[best]
        h = grid[best]
        if self.frame_ridges is not None and len(grid) > 1:     # second stage: the ridge of the frame intercept
            ftab = {float(self.frame_ridge): table[best]}
            for fr in self.frame_ridges:
                if float(fr) in ftab:
                    continue
                hf = {**h, "frame_ridge": float(fr)}
                p = self._fit1(ctx, fit_rows, hf, fold, start)
                with np.errstate(all="ignore"):
                    try:
                        loss = float(fn(self.predict(ctx, p, val_rows), target_of(ctx)[val_rows]).mean())
                    except np.linalg.LinAlgError:
                        loss = np.inf
                ftab[float(fr)] = loss if np.isfinite(loss) else np.inf
                if ftab[float(fr)] < min(v for k, v in ftab.items() if k != float(fr)):
                    h, start = hf, p["theta"]
        params = self._fit1(ctx, rows, h, self._fold(ctx, rows), start)
        params["val_table"] = table
        return params

    def tangent(self, ctx: Ctx, params: dict, idx: np.ndarray):
        D = self._data(ctx, params["h"], np.asarray(idx), params["fold"], target=False)
        return self._tangent(params["theta"], D) + (D,)

    def predict(self, ctx: Ctx, params: dict, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        U, shift, D = self.tangent(ctx, params, idx)
        U = _clip_sym(U)
        if self.geom == "airm":
            f = sym(D.root_out @ _expm_sym(U) @ D.root_out)
            if D.s is not None:
                w, q = np.linalg.eigh(f)
                f = sym((q * (w ** (1.0 / D.s)[:, None])[:, None, :]) @ _t(q))
        else:
            f = _expm_sym(U if D.s is None else U / D.s[:, None, None])
        return np.exp(shift)[:, None, None] * f

    predict_core = predict

    def coefficients(self, params: dict) -> np.ndarray:
        """The lag coefficients a_0 .. a_{P-1} of the trace-free part (for the decay shape, the implied ones)."""
        a = np.asarray(params["theta"]["a"])
        if self.shape == "free":
            return a[:-1] if self.revert else a
        k = np.arange(1, self.P + 1)
        return sum(c * th ** k for c, th in zip(a, params["h"]["theta"]))

    def describe(self, params: dict) -> dict:
        th = params["theta"]
        out = {"h": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params["h"].items()}, "n_fit": params["n_fit"],
               "fit": self.fit_kind, "a": self.coefficients(params).tolist(), "ls_a": np.asarray(params["ls_a"]).tolist(),
               "train_loss": params["train_loss"], "train_loss_ls": params["train_loss_ls"]}
        if self.shape == "decay":
            out["c"] = np.asarray(th["a"]).tolist()
        if "b" in th:
            out["b"] = np.asarray(th["b"]).tolist()
            out["ls_b"] = np.asarray(params["ls_b"]).tolist()
        if "dtr" in th:
            out["dtr"] = np.asarray(th["dtr"]).tolist()
        if "g" in th:
            out["g"] = np.asarray(th["g"]).tolist()
        if self.revert:
            out["revert"] = float(th["a"][-1])
        if "da" in th:
            out["da_norm"] = float(np.sqrt((th["da"] ** 2).sum()))
            out["da_lag0"] = np.asarray(th["da"][:, 0]).tolist()
        if "B" in th:
            b = th["B"]
            n = int((np.sqrt(8 * b.shape[1] + 1) - 1) / 2)
            out["B_trace_over_n"] = (b[:, _diag_pos(n)].sum(1) / n).tolist()
            out["B_norm"] = np.sqrt((b ** 2).sum(1)).tolist()
        for k in ("n_iter", "n_eval", "grad_max", "objective", "objective_start", "clip_threshold", "n_clipped"):
            if k in params:
                out[k] = params[k]
        if params.get("val_table"):
            out["val_loss"] = self.val
            out["val_table"] = params["val_table"]
        return out

    def diagnostics(self, ctx: Ctx, params: dict, idx: np.ndarray) -> dict:
        return {}


# ---------------------------------------------------------------------------------------------- smoothed base point

class LevelsAR(SteinAR):
    """The model with a smoothed base point. B_t is the geodesic exponential smoother of the matrices before t
    (weight alpha on the newest; alpha = 1 gives B_t = S_{t-1}). The regressors are the past matrices seen from B_t,

        X[t, j] = logm(B_t^-1/2 S_{t-1-j} B_t^-1/2),  j = 0..p-1,     F_t = e^b B_t^(1/2) expm(sum_j c_j X[t, j]) B_t^(1/2),

    so no transport is needed (every regressor is a tangent vector at B_t) and c = 0 is the smoother itself. The
    smoother, the logarithm and the exponential commute with S -> A S A'. (alpha, p) and the ridge are chosen on the
    validation block. Free shape, intrinsic geometry only."""

    def __init__(self, alphas=(0.1, 0.2, 0.4), lags=(4, 16), ridges=(0.01, 0.1, 1.0), **kw):
        super().__init__(geom="airm", shape="free", lags=lags, ridges=ridges, **kw)
        self.alphas = tuple(alphas)
        if self.frame is not None or self.split or self.slot_coef:
            raise ValueError("LevelsAR supports the scalar and slot intercepts only")

    def grid(self, ctx):
        return [{"alpha": a, "p": p, "ridge": lam} for a in self.alphas for p in self.lags for lam in self.ridges]

    def warm(self, ctx):
        return max(self.P, 64) + 1     # the same first row as the step model with 64 lags; the smoother has settled

    def _lv(self, ctx: Ctx, alpha: float) -> dict:
        def build():
            T, n, P = ctx.T, ctx.n, self.P
            lev = ctx.levels(alpha, "airm")                  # lev[t] includes cov[t]
            base = np.concatenate([lev[:1], lev[:-1]])       # base[t] uses cov[:t]
            r, ir = roots(base)
            X = np.zeros((T, P, n * (n + 1) // 2))
            for j in range(P):
                t = np.arange(j + 1, T)
                X[t, j] = vech(logm(sym(ir[t] @ ctx.cov[t - 1 - j] @ ir[t])))
            C = sym(ir @ ctx.cov @ ir)                       # target of row t whitened at base[t]
            Y = vech(logm(C))
            return {"X": X, "trX": X[:, :, _diag_pos(n)].sum(-1), "Y": Y, "C": C, "root": r}
        return ctx.get(("stein_levels", round(float(alpha), 12), self.P), build)

    def _feats(self, ctx):
        raise RuntimeError("LevelsAR reads its features per alpha")

    def _data(self, ctx, h, rows, fold, target=True):
        if _power_of(ctx) is not None:
            raise ValueError("LevelsAR does not run on a stretched series")
        f = self._lv(ctx, h["alpha"])
        D = _Data()
        p = h["p"]
        x, tx = _take(f["X"], rows), _take(f["trX"], rows)
        D.X, D.trX = (x if p == x.shape[1] else np.ascontiguousarray(x[:, :p])), tx[:, :p]
        D.m, D.J, D.n = len(rows), p, ctx.n
        D.diag = _diag_pos(ctx.n)
        D.s, D.root, D.U0, D.based, D.Q = None, None, None, False, None
        D.root_out = f["root"][rows]
        D.pos, D.K = fold["pos"][rows], fold["K"]
        if target:
            D.Y, D.C = _take(f["Y"], rows), _take(f["C"], rows)
            D.ld = np.linalg.slogdet(D.C)[1]
            D.w = None
        return D

    def coefficients(self, params):
        return np.asarray(params["theta"]["a"])


# ---------------------------------------------------------------------------------------------- wrappers

class OnlineScale:
    """base forecast times an exponentially weighted mean of rho_u = tr(F_u^-1 S_u)/n over all windows u before the
    target, started from the training rows; half-life (days) chosen by Stein loss on the validation block with the
    base model fitted on all training rows (as the frozen design does). With a jointly fitted intercept the training
    mean of rho is one, so the factor only tracks drift of the scale after the fit."""

    def __init__(self, base, half_lives=(5, 10, 20, 40, 80), val_days: int = 40):
        self.base, self.half_lives, self.val_days = base, tuple(half_lives), val_days

    def warm(self, ctx):
        return self.base.warm(ctx)

    def fit(self, ctx, train):
        train = np.asarray(train)
        bp = self.base.fit(ctx, train)
        rows = train[train >= self.base.warm(ctx)]
        t = np.arange(self.base.warm(ctx), ctx.T)
        tgt = target_of(ctx)
        rho = np.full(ctx.T, np.nan)
        with np.errstate(all="ignore"):
            f0 = self.base.predict(ctx, bp, t)
            rho[t] = _tr(np.linalg.solve(f0, tgt[t])) / ctx.n
        par, table = self.half_lives[0], []
        if len(self.half_lives) > 1:
            nv = min(self.val_days * ctx.per_day, len(rows) // 3)
            fit_rows, val_rows = rows[:-nv], rows[-nv:]
            fv = f0[val_rows - t[0]]
            for hl in self.half_lives:
                k = online_kappa(rho, fit_rows, val_rows, hl * ctx.per_day)
                table.append(float(stein_loss(k[:, None, None] * fv, tgt[val_rows]).mean()))
            par = self.half_lives[int(np.argmin(table))]
        return {"base": bp, "rows": rows, "rho": rho, "par": par, "val_table": table, "per_day": ctx.per_day}

    def predict(self, ctx, params, idx):
        idx = np.asarray(idx)
        f0 = self.base.predict(ctx, params["base"], idx)
        k = online_kappa(params["rho"], params["rows"], idx, params["par"] * params["per_day"])
        return k[:, None, None] * f0

    def describe(self, params):
        out = self.base.describe(params["base"])
        out["scale_half_life_days"] = params["par"]
        out["scale_val_table"] = params["val_table"]
        out["rho_train_mean"] = float(np.nanmean(params["rho"][params["rows"]]))
        return out

    def diagnostics(self, ctx, params, idx):
        return {"rho_test_mean": float(params["rho"][np.asarray(idx)].mean())}


class AlignedStein:
    """Time of day aligned by transport, as in the frozen design (spdcov.riem_round2.Align, mode "frtw"): with M_j the
    Frechet mean of the training matrices of slot j and M that of all training matrices, Zc = M^-1/2 E_j S E_j' M^-1/2,
    E_j = (M M_j^-1)^1/2. With stretch the model runs on Z = Zc^(s_j), s_j = sqrt(v / v_j) (v_j the Frechet variance of
    slot j, v the pooled one), and its forecast is taken to the power 1/s_j of its target's slot. The base model is
    handed a context whose `cov` is Z and whose target is Zc, so a Stein fit minimises the Stein loss of the forecast
    that is finally issued (the congruence does not change the loss; the power map does and is differentiated
    through). Slots with fewer than `min_slot` training matrices use the maps of the nearest slot that has enough."""

    def __init__(self, base, stretch: bool = True, min_slot: int = 20):
        self.base, self.stretch, self.min_slot = base, stretch, min_slot

    def warm(self, ctx):
        return self.base.warm(ctx)

    def _tf(self, ctx, train):
        def build():
            from spdcov.riem_round2 import Align, make_labels_slot
            al = Align("frtw", ctx.cov, make_labels_slot(self.min_slot)(ctx, train), train, self.stretch)
            a = al.a[al.pos]
            sub = Ctx(al.z, ctx.slot)
            if self.stretch:
                sub.cov_c = sym(a @ ctx.cov @ _t(a))
                sub.power_row = al.power[al.pos]
            al.ctx = sub
            return al
        return ctx.get(("aligned_stein", self.stretch, self.min_slot, _rowkey(np.asarray(train))), build, fold=True)

    def fit(self, ctx, train):
        train = np.asarray(train)
        tf = self._tf(ctx, train)
        return {"tf": tf, "base": self.base.fit(tf.ctx, train)}

    def predict(self, ctx, params, idx):
        idx = np.asarray(idx)
        tf = params["tf"]
        f = self.base.predict(tf.ctx, params["base"], idx)
        b = tf.ainv[tf.pos[idx]]
        return sym(b @ f @ _t(b))

    def describe(self, params):
        out = self.base.describe(params["base"])
        if params["tf"].power is not None:
            out["slot_powers"] = np.asarray(params["tf"].power).tolist()
        return out

    def diagnostics(self, ctx, params, idx):
        return self.base.diagnostics(params["tf"].ctx, params["base"], idx)
