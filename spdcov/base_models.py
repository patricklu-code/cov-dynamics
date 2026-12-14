"""Classical baseline forecasters of the realized covariance matrix.

Every model returns F of shape (T, n, n) aligned with the series: F[t] is the forecast of cov[t] and
uses realized matrices and one-minute returns of windows before t only. Anything fitted uses a fold's
training indices; a hyperparameter is chosen on the validation block (the last `val_days` days of the
training indices, by mean Stein/QLIKE loss unless stated) and frozen for the fold's test block. Models
with fitted parameters are filled on the test indices only (NaN elsewhere).

Models (name of the forecast file -> function):
    persistence, seasonal_persistence
    ewma, ewma_fixed, ewma_fro, ewma_airm_scaled      Euclidean EWMA of past matrices
    ewma_slot, ewma_slotm                             EWMA of matrices with the time-of-day pattern removed
    har, har_q, har_slot, har_slot_q, har_slotm_q     HAR with pooled non-negative scalar coefficients
    realized_bekk, realized_bekk_slot                 scalar-BEKK / CAW recursion on realized matrices
    ledoit_wolf, ledoit_wolf_corr                     Ledoit-Wolf shrinkage on one-minute returns
    dcc_garch (+ dcc_w, dcc_5m, dcc_1m, dcc_mc_5m, dcc_mc_1m)   DCC(1,1)-GARCH(1,1)
    combo_all                                         equal-weight average of five baselines

Time-of-day pattern ("slot" variants). d[k, i]^2 = (training mean of cov[i, i] in slot k) / (training
mean of cov[i, i] over all slots), one factor per asset and slot. A matrix of slot k is deseasonalised
by the congruence C -> D_k^-1 C D_k^-1 with D_k = diag(d[k]) and a forecast is mapped back by
F -> D_k F D_k, which keeps positive definiteness. The "slotm" variants use the full-matrix version
(slot_matrices): a control for geometric models that remove a slot mean matrix.

Series built with `shrink` (the off-diagonals of every realized matrix scaled by 1 - shrink): models
that forecast from returns (Ledoit-Wolf, DCC) apply the same known linear map to their forecast, so
that they forecast the series that is scored.

Round two (2026-11-28):

Centres of the time-of-day pattern (`CENTRES`). The factor of asset i in slot k is the root of a centre of
the training variances cov[t][i, i] of that slot: "arith" the arithmetic mean (round one), "geo" the
geometric mean, "median", "wins95" / "wins99" the arithmetic mean after the values above the 95% / 99%
quantile of that asset and slot are set to the quantile. Full-matrix versions: "matrix" (arithmetic slot
mean matrices, round one's slotm) and "geocorr" (M_k = D_k R_k D_k with D_k the geometric-mean volatilities
and R_k the mean of the correlation matrices of the slot's windows; no matrix logarithm anywhere). A slot
with fewer than MIN_SLOT training matrices uses the factors of the nearest slot that has them.

Stein scale factor (`SCALES`). rho_u = tr(F_u^-1 S_u) / n; the scalar c minimising the mean Stein loss of
c F is the mean of rho. "static": the forecast is multiplied by the mean of rho over the training rows
(in-sample forecasts). "online": by an exponentially weighted mean of rho_u over all windows u before the
target (training rows with in-sample forecasts, then every later window as it is realised), half-life in
HALF_LIVES days chosen by Stein loss on the validation block. This is the factor of the geometric designs
(experiments/f1_final.py, (iii)).

Any series. `Ctx` takes any CovSeries whose days are days of the panel and whose window t covers the
minutes [slot * window, (slot + 1) * window) of its day (the windows need not fill the session). When the
series is not the realized covariance of the panel's one-minute returns (tick-based targets), the models
that forecast from returns still use the panel's one-minute returns of the same days and windows, and
their forecast is mapped to the scale of the target by `Ctx.to_target` (see there).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import optimize

from spdcov import dcc as dccm
from spdcov import evaluate as ev
from spdcov import airm
from spdcov.data import CovSeries, Panel
from spdcov.rcov import shrink_to_diagonal

VAL_DAYS = 60
EWMA_GRID = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995)
RISKMETRICS_DAILY = 0.94
LW_DAYS = (1, 2, 3, 5, 10, 20, 40)
DCC_VARIANTS = ("dcc_w", "dcc_5m", "dcc_1m", "dcc_mc_5m", "dcc_mc_1m")
COMBO = ("ewma", "ewma_slot", "har", "ledoit_wolf", "dcc_garch")
DCC_VERSION = 2  # part of the key of cached fits
CENTRES = ("arith", "geo", "median", "wins95", "wins99")   # per-asset centres of the slot variances
MATRIX_CENTRES = ("matrix", "geocorr")                     # full-matrix centres
SCALES = ("none", "static", "online")
HALF_LIVES = (5, 10, 20, 40, 80)                           # days, for the online scale factor
MIN_SLOT = 20                                              # training matrices a slot needs for its own factors


@dataclass
class Ctx:
    """What a baseline may use: the series, the one-minute panel of the same assets, the folds."""
    series: CovSeries
    panel: Panel
    folds: list
    val_days: int = VAL_DAYS
    n_jobs: int = 1
    cache_dir: Path | None = None
    dcc_method: str = "full"

    def __post_init__(self):
        s = self.series
        if list(self.panel.roots) != list(s.roots):
            self.panel = self.panel.select(list(s.roots))
        if not np.array_equal(self.panel.dates, s.dates):  # keep the panel days of the series, in its order
            pos = np.searchsorted(self.panel.dates, s.dates)
            if pos.max(initial=0) >= len(self.panel.dates) or not np.array_equal(self.panel.dates[pos], s.dates):
                raise ValueError("the series has days that are not in the panel")
            self.panel = Panel(self.panel.ret[pos], self.panel.dates[pos], self.panel.roots, self.panel.minutes)
        if (int(s.slot.max()) + 1) * s.window > self.panel.ret.shape[1]:
            raise ValueError("the windows of the series do not fit in the panel's session")
        self.memo: dict = {}
        bar = to_series_scale(raw_cov(self.panel, s), s)
        tol = 1e-8 * np.abs(s.cov).max((1, 2), keepdims=True)
        self.bar_based = bool((np.abs(bar - s.cov) <= tol).all())
        self.bar_cov = None if self.bar_based else bar

    def target_maps(self, rows: np.ndarray) -> np.ndarray:
        """A (per_day, n, n), symmetric positive definite, with A_k Mb_k A_k = Mt_k: Mt_k the mean of the
        target series and Mb_k the mean of the bar-based realized matrices (with the series' shrinkage) over
        the windows `rows` that are in slot k. A slot with fewer than MIN_SLOT rows uses the pooled means."""
        s = self.series
        n = s.cov.shape[-1]
        a = np.empty((self.per_day, n, n))
        pooled = None
        for k in range(self.per_day):
            r = rows[s.slot[rows] == k]
            if len(r) < MIN_SLOT:
                if pooled is None:
                    pooled = spd_map(self.bar_cov[rows].mean(0), s.cov[rows].mean(0))
                a[k] = pooled
            else:
                a[k] = spd_map(self.bar_cov[r].mean(0), s.cov[r].mean(0))
        return a

    def to_target(self, f: np.ndarray, rows: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """Map forecasts of the bar-based realized matrix (already with the series' shrinkage) to the scale of
        the target series. Bar-based series: unchanged. Otherwise F -> A_k F A_k with the maps of
        `target_maps(rows)` (rows: training windows only) and k the slot of each forecast; f is aligned with
        the series, or with idx if given."""
        if self.bar_based:
            return f
        key = ("target_maps", int(rows[0]), int(rows[-1]), len(rows))
        if key not in self.memo:
            self.memo[key] = self.target_maps(rows)
        a = self.memo[key][self.series.slot[: len(f)] if idx is None else self.series.slot[idx]]
        return congruence(f, a)

    @property
    def inputs_note(self) -> str:
        if self.bar_based:
            return ""
        return (" Inputs: the one-minute bar returns of the same days and windows as the target (which is not built from "
                "them). The forecast of the bar-based realized matrix is mapped to the scale of the target by the congruence "
                "A_k F A_k, A_k the symmetric positive definite matrix with A_k Mb_k A_k = Mt_k, where Mt_k and Mb_k are the "
                "means of the target and of the bar-based realized matrix over the fold's training windows of slot k.")

    @property
    def cov(self) -> np.ndarray:
        return self.series.cov

    @property
    def per_day(self) -> int:
        return self.series.per_day

    def split(self, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(fit, validation): the validation block is the last val_days days of the training indices."""
        day = self.series.day[train]
        cut = day.max() + 1 - self.val_days
        return train[day < cut], train[day >= cut]

    def empty(self) -> np.ndarray:
        return np.full_like(self.series.cov, np.nan)


# ---------------------------------------------------------------- returns <-> windows

def window_returns(panel: Panel, series: CovSeries) -> np.ndarray:
    """(T, window, n): the one-minute returns of each window of the series.

    Window t is slot[t] of day[t] and covers minutes [slot * window, (slot + 1) * window) of that day
    (day[t] indexes the panel's days). The windows need not fill the session, and a day may lack windows.
    """
    w = int(series.window)
    if (int(series.slot.max()) + 1) * w > panel.ret.shape[1] or int(series.day.max()) >= panel.ret.shape[0]:
        raise ValueError("panel and series do not line up")
    return panel.ret[series.day[:, None], series.slot[:, None] * w + np.arange(w)[None, :]]


def raw_cov(panel: Panel, series: CovSeries) -> np.ndarray:
    """Realized covariance of each window recomputed from its returns, without the series' shrinkage."""
    r = window_returns(panel, series)
    return np.einsum("tmi,tmj->tij", r, r)


def to_series_scale(f: np.ndarray, series: CovSeries) -> np.ndarray:
    """Apply the series' shrinkage map to a forecast of the unshrunk realized covariance."""
    return shrink_to_diagonal(f, series.shrink) if series.shrink else f


# ---------------------------------------------------------------- small helpers

def sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def qlike(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    return ev.loss_qlike(f, c)


def spd_map(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The symmetric positive definite A with A src A = dst: A = src^-1/2 (src^1/2 dst src^1/2)^1/2 src^-1/2."""
    r, ri = airm.sqrtm(src), airm.invsqrtm(src)
    return sym(ri @ airm.sqrtm(sym(r @ dst @ r)) @ ri)


def centre(x: np.ndarray, kind: str) -> np.ndarray:
    """Centre over axis 0 of positive values x (m, n). See CENTRES. Zeros (an asset that did not move) are
    replaced by the column's smallest positive value before the geometric mean."""
    if kind == "arith":
        return x.mean(0)
    if kind == "median":
        return np.median(x, 0)
    if kind == "geo":
        tiny = np.where(x > 0, x, np.inf).min(0)
        return np.exp(np.log(np.maximum(x, tiny)).mean(0))
    if kind.startswith("wins"):
        return np.minimum(x, np.quantile(x, float(kind[4:]) / 100.0, axis=0)).mean(0)
    raise ValueError(kind)


def _slot_rows(slot: np.ndarray, idx: np.ndarray, per_day: int, min_count: int) -> list[np.ndarray]:
    """For each slot the rows of idx used for its centre: its own if there are at least min_count, else those
    of the nearest slot that has min_count (ties: the earlier slot), else all rows."""
    rows = [idx[slot[idx] == k] for k in range(per_day)]
    ok = [k for k in range(per_day) if len(rows[k]) >= min(min_count, max(1, len(idx) // per_day))]
    out = []
    for k in range(per_day):
        if k in ok:
            out.append(rows[k])
        elif ok:
            out.append(rows[min(ok, key=lambda j: (abs(j - k), j))])
        else:
            out.append(idx)
    return out


def slot_factors(cov: np.ndarray, slot: np.ndarray, idx: np.ndarray, per_day: int, kind: str = "arith",
                 min_count: int = MIN_SLOT) -> np.ndarray:
    """d (per_day, n): time-of-day volatility factors from the matrices at idx; d^2 is the centre `kind` of the
    slot's variances, divided by its mean over the slots (the normalisation does not change any forecast)."""
    diag = np.einsum("tii->ti", cov)
    f = np.stack([centre(diag[r], kind) for r in _slot_rows(slot, idx, per_day, min_count)])
    return np.sqrt(f / f.mean(0))


def scale(cov: np.ndarray, d: np.ndarray) -> np.ndarray:
    """cov[t][i, j] * d[t, i] * d[t, j]."""
    return cov * d[..., :, None] * d[..., None, :]


def to_corr(c: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.einsum("...ii->...i", c))
    return c / (sd[..., :, None] * sd[..., None, :])


def slot_centres(cov: np.ndarray, slot: np.ndarray, idx: np.ndarray, per_day: int, kind: str = "matrix",
                 min_count: int = MIN_SLOT) -> np.ndarray:
    """M (per_day, n, n): the centre matrix of each slot from the matrices at idx.
    kind "matrix":  the arithmetic mean of the slot's matrices.
    kind "geocorr": D_k R_k D_k, D_k the geometric means of the slot's volatilities and R_k the arithmetic
                    mean of the slot's correlation matrices (robust to single extreme windows of one asset:
                    a correlation matrix is bounded and the volatility centre is geometric)."""
    rows = _slot_rows(slot, idx, per_day, min_count)
    if kind == "matrix":
        return np.stack([cov[r].mean(0) for r in rows])
    if kind == "geocorr":
        diag = np.einsum("tii->ti", cov)
        d = np.sqrt(np.stack([centre(diag[r], "geo") for r in rows]))
        return np.stack([to_corr(cov[r]).mean(0) for r in rows]) * d[:, :, None] * d[:, None, :]
    raise ValueError(kind)


def slot_matrices(cov: np.ndarray, slot: np.ndarray, idx: np.ndarray, per_day: int, kind: str = "matrix",
                  min_count: int = MIN_SLOT) -> tuple[np.ndarray, np.ndarray]:
    """Full-matrix time-of-day maps (A, B), each (per_day, n, n), from the matrices at idx.

    With M_k the centre matrix of slot k (`slot_centres`) and M their average, A_k = M^(1/2) M_k^(-1/2) and
    B_k = A_k^-1. C -> A_k C A_k' gives every slot the centre M; F -> B_k F B_k' maps a forecast back.
    Positive definiteness is kept. With one slot both maps are the identity.
    """
    n = cov.shape[-1]
    if per_day == 1:
        eye = np.eye(n)[None]
        return eye.copy(), eye.copy()
    m = slot_centres(cov, slot, idx, per_day, kind, min_count)
    mbar = m.mean(0)
    return airm.sqrtm(mbar) @ airm.invsqrtm(m), airm.sqrtm(m) @ airm.invsqrtm(mbar)


def congruence(cov: np.ndarray, a: np.ndarray) -> np.ndarray:
    """a[t] cov[t] a[t]'."""
    return sym(a @ cov @ np.swapaxes(a, -1, -2))


def slot_transform(cov: np.ndarray, slot: np.ndarray, idx: np.ndarray, per_day: int, mode: str):
    """(remove, restore): functions (matrices, their slots) -> matrices for the time-of-day pattern estimated
    at idx. mode "diag" (= "arith") or any of CENTRES: per-asset volatility factors with that centre; mode in
    MATRIX_CENTRES: the full-matrix maps of slot_matrices; None: no adjustment."""
    if mode is None:
        return (lambda c, s: c), (lambda f, s: f)
    if mode == "diag" or mode in CENTRES:
        d = slot_factors(cov, slot, idx, per_day, "arith" if mode == "diag" else mode)
        return (lambda c, s: scale(c, 1.0 / d[s])), (lambda f, s: scale(f, d[s]))
    if mode in MATRIX_CENTRES:
        a, b = slot_matrices(cov, slot, idx, per_day, mode)
        return (lambda c, s: congruence(c, a[s])), (lambda f, s: congruence(f, b[s]))
    raise ValueError(mode)


def ewma_paths(cov: np.ndarray, decays) -> np.ndarray:
    """E (G, T, n, n): E[g, t] = decay_g * E[g, t-1] + (1 - decay_g) * cov[t-1], E[g, 1] = cov[0], E[g, 0] = NaN.

    E[g, t] is the forecast of cov[t]; decay 0 is persistence.
    """
    lam = np.asarray(decays, float)[:, None, None]
    out = np.full((len(lam),) + cov.shape, np.nan)
    e = np.repeat(cov[:1], len(lam), 0)
    for t in range(1, len(cov)):
        if t > 1:
            e = lam * e + (1.0 - lam) * cov[t - 1]
        out[:, t] = e
    return out


def check_spd(f: np.ndarray, idx: np.ndarray, name: str) -> np.ndarray:
    """Symmetrise and verify that the forecasts at idx are finite and positive definite."""
    f = sym(f)
    ft = f[idx]
    if not np.isfinite(ft).all():
        raise ValueError(f"{name}: missing forecasts on {int((~np.isfinite(ft).all((1, 2))).sum())} test indices")
    w = np.linalg.eigvalsh(ft)
    if w[:, 0].min() <= 0:
        raise ValueError(f"{name}: {int((w[:, 0] <= 0).sum())} forecasts are not positive definite")
    return f


def _test_idx(ctx: Ctx) -> np.ndarray:
    return ev.test_index(ctx.folds)


# ---------------------------------------------------------------- persistence

def persistence(ctx: Ctx) -> dict:
    f = ctx.empty()
    f[1:] = ctx.cov[:-1]
    return {"persistence": (f, {"description": "F[t] = cov[t-1]", "variants_tried": 1})}


def seasonal_persistence(ctx: Ctx) -> dict:
    f = ctx.empty()
    p = ctx.per_day
    f[p:] = ctx.cov[:-p]
    return {"seasonal_persistence": (f, {"description": f"F[t] = cov[t - {p}]: the same slot on the previous day"
                                         + (" (one window per day: identical to persistence)" if p == 1 else ""),
                                         "variants_tried": 1})}


# ---------------------------------------------------------------- EWMA family

def ewma(ctx: Ctx) -> dict:
    """ewma (decay on validation by QLIKE), ewma_fro (by squared Frobenius), ewma_fixed (RiskMetrics),
    ewma_airm_scaled (decay and a scalar multiplier chosen on validation by squared AIRM distance)."""
    cov, n = ctx.cov, ctx.cov.shape[-1]
    paths = ewma_paths(cov, EWMA_GRID)
    out = {}

    lam_fixed = RISKMETRICS_DAILY ** (1.0 / ctx.per_day)
    f = ewma_paths(cov, [lam_fixed])[0]
    out["ewma_fixed"] = (f, {"description": "Euclidean EWMA with the RiskMetrics daily decay 0.94 converted to windows: "
                             f"decay = 0.94^(1/{ctx.per_day}) = {lam_fixed:.5f}", "decay": lam_fixed, "variants_tried": 1})

    per_obs = {"qlike": np.full(paths.shape[:2], np.nan), "frobenius": np.full(paths.shape[:2], np.nan),
               "airm": np.full(paths.shape[:2], np.nan), "logdet_ratio": np.full(paths.shape[:2], np.nan)}
    for g in range(len(EWMA_GRID)):
        per_obs["qlike"][g, 1:] = qlike(paths[g, 1:], cov[1:])
        per_obs["frobenius"][g, 1:] = ev.loss_frobenius(paths[g, 1:], cov[1:])
        per_obs["airm"][g, 1:] = ev.loss_airm(paths[g, 1:], cov[1:])
        per_obs["logdet_ratio"][g, 1:] = np.linalg.slogdet(cov[1:])[1] - np.linalg.slogdet(paths[g, 1:])[1]

    for name, crit in (("ewma", "qlike"), ("ewma_fro", "frobenius")):
        f = ctx.empty()
        chosen, curves = [], []
        for fold in ctx.folds:
            _, val = ctx.split(fold.train)
            v = per_obs[crit][:, val].mean(1)
            g = int(np.argmin(v))
            f[fold.test] = paths[g, fold.test]
            chosen.append(EWMA_GRID[g])
            curves.append([float(x) for x in v])
        out[name] = (f, {"description": f"Euclidean EWMA of past matrices, decay chosen per fold on the validation block by mean {crit}",
                         "grid": list(EWMA_GRID), "decay_per_fold": chosen, "validation_loss_per_fold": curves,
                         "val_days": ctx.val_days, "variants_tried": len(EWMA_GRID)})

    # diagnostic: the best scalar multiple of an EWMA under the geodesic loss.
    # mean d^2(c E, C) = mean d^2(E, C) - n (log c*)^2 at log c* = mean log det(E^-1 C) / n
    f = ctx.empty()
    chosen = []
    for fold in ctx.folds:
        _, val = ctx.split(fold.train)
        logc = per_obs["logdet_ratio"][:, val].mean(1) / n
        v = per_obs["airm"][:, val].mean(1) - n * logc ** 2
        g = int(np.argmin(v))
        f[fold.test] = np.exp(logc[g]) * paths[g, fold.test]
        chosen.append({"decay": EWMA_GRID[g], "multiplier": float(np.exp(logc[g]))})
    out["ewma_airm_scaled"] = (f, {
        "description": "Diagnostic, not a covariance forecast one would use: c * EWMA with the decay and the scalar c chosen per fold "
                       "on the validation block to minimise the mean squared AIRM distance (closed form for c). Shows how much "
                       "of a gain under the geodesic loss is available from rescaling alone.",
        "per_fold": chosen, "val_days": ctx.val_days, "variants_tried": len(EWMA_GRID)})
    return out


def ewma_slot(ctx: Ctx) -> dict:
    """ewma_slot / ewma_slotm: EWMA of deseasonalised matrices, mapped back to the target's slot."""
    cov, slot = ctx.cov, ctx.series.slot
    out = {}
    for name, mode in (("ewma_slot", "diag"), ("ewma_slotm", "matrix")):
        f = ctx.empty()
        chosen = []
        for fold in ctx.folds:
            fit, val = ctx.split(fold.train)
            end = val.max() + 1
            remove, restore = slot_transform(cov, slot, fit, ctx.per_day, mode)
            paths = ewma_paths(remove(cov[:end], slot[:end]), EWMA_GRID)
            v = [float(qlike(restore(paths[g, val], slot[val]), cov[val]).mean()) for g in range(len(EWMA_GRID))]
            g = int(np.argmin(v))
            end = fold.test.max() + 1
            remove, restore = slot_transform(cov, slot, fold.train, ctx.per_day, mode)
            path = ewma_paths(remove(cov[:end], slot[:end]), [EWMA_GRID[g]])[0]
            f[fold.test] = restore(path[fold.test], slot[fold.test])
            chosen.append(EWMA_GRID[g])
        how = ("each matrix is divided by per-asset slot volatility factors (D_k^-1 C D_k^-1, factors from the training indices)"
               if mode == "diag" else
               "each matrix of slot k is mapped by A_k C A_k' with A_k = M^(1/2) M_k^(-1/2), M_k the training-mean matrix of the "
               "slot and M their average (a full-matrix version of the volatility factors; a control for the geometric models "
               "that remove a slot mean matrix)")
        out[name] = (f, {
            "description": f"EWMA with the time-of-day pattern handled multiplicatively: {how}, the EWMA is run on the "
                           "deseasonalised matrices and the forecast is mapped back to the target's slot. "
                           "Decay chosen per fold on the validation block by mean QLIKE (pattern from the indices before the block), "
                           "then the pattern is re-estimated on all training indices."
                           + (" One window per day: identical to ewma." if ctx.per_day == 1 else ""),
            "grid": list(EWMA_GRID), "decay_per_fold": chosen, "val_days": ctx.val_days, "variants_tried": len(EWMA_GRID)})
    return out


# ---------------------------------------------------------------- HAR

def har_lags(per_day: int) -> list[int]:
    """Averaging lengths in windows: 1 window, 1 day, 1 week, 1 month (duplicates removed)."""
    return sorted({1, per_day, 5 * per_day, 22 * per_day})


def har_features(cov: np.ndarray, lags: list[int]) -> np.ndarray:
    """X (L, T, n, n): X[k, t] = mean of cov[t - lags[k] : t]; NaN where fewer than lags[k] matrices precede t."""
    t_n = len(cov)
    cs = np.concatenate([np.zeros_like(cov[:1]), np.cumsum(cov, 0)])
    x = np.full((len(lags),) + cov.shape, np.nan)
    for k, lag in enumerate(lags):
        if lag < t_n:
            x[k, lag:] = (cs[lag:t_n] - cs[: t_n - lag]) / lag
    x[0, 1:] = cov[:-1]  # lag 1 exactly
    return x


def _har_ls(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pooled least squares of y (m, n, n) on z (L, m, n, n): non-negative and unrestricted coefficients."""
    a = np.einsum("ktij,ltij->kl", z, z)
    b = np.einsum("ktij,tij->k", z, y)
    ols = np.linalg.solve(a, b)
    c = np.linalg.cholesky(a)
    nn, _ = optimize.nnls(c.T, np.linalg.solve(c, b))
    return nn, ols


def _har_qlike(z: np.ndarray, y: np.ndarray, beta0: np.ndarray) -> np.ndarray:
    """Coefficients >= 0 minimising the mean Stein loss of sum_k beta_k z_k against y (Wishart quasi-likelihood)."""
    m, n = y.shape[0], y.shape[-1]

    def fun(beta):
        f = np.einsum("k,ktij->tij", beta, z)
        try:
            fi = np.linalg.inv(f)
        except np.linalg.LinAlgError:  # a trial point of the line search with a singular combination (all weights ~ 0)
            return 1e12, np.zeros_like(beta)
        g = fi @ y
        sign, ld = np.linalg.slogdet(g)
        if (sign <= 0).any() or not np.isfinite(ld).all():
            return 1e12, np.zeros_like(beta)
        loss = np.trace(g, axis1=-1, axis2=-2) - ld - n
        grad = np.einsum("tij,ktji->k", fi - g @ fi, z) / m
        return float(loss.mean()), grad

    x0 = np.maximum(beta0, 1e-3)
    res = optimize.minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * len(x0))
    if not np.isfinite(res.x).all() or not res.fun <= fun(x0)[0]:  # never worse than the starting point
        return x0
    return res.x


def har(ctx: Ctx) -> dict:
    """har, har_slot (least squares, non-negative), har_q, har_slot_q, har_slotm_q (Stein loss, non-negative)."""
    cov, slot, lags = ctx.cov, ctx.series.slot, har_lags(ctx.per_day)
    names = ["train_mean"] + [f"avg_{lag}" for lag in lags]
    out = {}
    for name, use_slot, crit in (("har", None, "ls"), ("har_q", None, "qlike"), ("har_slot", "diag", "ls"),
                                 ("har_slot_q", "diag", "qlike"), ("har_slotm_q", "matrix", "qlike")):
        f = ctx.empty()
        folds_meta = []
        n_bad_ols = 0
        x_all = None if use_slot else har_features(cov, lags)
        for fold in ctx.folds:
            end = fold.test.max() + 1
            if use_slot:
                remove, restore = slot_transform(cov, slot, fold.train, ctx.per_day, use_slot)
                c = remove(cov[:end], slot[:end])
                x = har_features(c, lags)
            else:
                c, x = cov[:end], x_all[:, :end]
            tr = fold.train[fold.train >= lags[-1]]
            mean = c[fold.train].mean(0)
            s = np.sqrt(np.diag(mean))
            w = 1.0 / np.outer(s, s)  # put all assets on the same scale in the regression
            z_tr = np.concatenate([np.broadcast_to(mean, (1, len(tr)) + mean.shape), x[:, tr]]) * w
            nn, ols = _har_ls(z_tr, c[tr] * w)
            beta = nn if crit == "ls" else _har_qlike(z_tr, c[tr] * w, nn)
            reg = np.concatenate([np.broadcast_to(mean, (1, len(fold.test)) + mean.shape), x[:, fold.test]])
            ft = np.einsum("k,ktij->tij", beta, reg)
            f_ols = np.einsum("k,ktij->tij", ols, reg)
            bad = int((np.linalg.eigvalsh(sym(f_ols))[:, 0] <= 0).sum())
            n_bad_ols += bad
            f[fold.test] = restore(ft, slot[fold.test]) if use_slot else ft
            folds_meta.append({"coef": dict(zip(names, (float(b) for b in beta))),
                               "unrestricted_ols_coef": dict(zip(names, (float(b) for b in ols))),
                               "unrestricted_ols_not_spd_on_test": bad, "n_train": int(len(tr))})
        how = ("pooled least squares over all matrix elements, each asset scaled by its training-mean volatility, coefficients "
               "constrained to be non-negative (NNLS)") if crit == "ls" else \
              "coefficients >= 0 minimising the mean Stein/QLIKE loss on the training indices (Wishart quasi-likelihood)"
        out[name] = (f, {
            "description": f"HAR on the matrices: cov[t] regressed on the training-mean matrix and the averages of the last {lags} "
                           f"windows with one scalar coefficient per regressor; {how}. The forecast is a non-negative combination "
                           "of positive definite matrices."
                           + (" Run on slot-deseasonalised matrices (per-asset factors, see ewma_slot) and mapped back." if use_slot == "diag" else "")
                           + (" Run on slot-deseasonalised matrices (full-matrix maps, see ewma_slotm) and mapped back." if use_slot == "matrix" else "")
                           + (" One window per day: no time-of-day pattern to remove." if use_slot and ctx.per_day == 1 else ""),
            "lags_windows": lags, "per_fold": folds_meta, "variants_tried": 1,
            "unrestricted_ols_not_spd_on_test_total": n_bad_ols, "n_test": int(len(_test_idx(ctx)))})
    return out


# ---------------------------------------------------------------- scalar BEKK / CAW on realized matrices

def realized_bekk(ctx: Ctx) -> dict:
    """H[t] = w * M + (1 - w) * EWMA_decay[t], M the training mean: the scalar-BEKK-type recursion
    H[t] = (1 - a - b) M + a cov[t-1] + b H[t-1] with b = decay and a = (1 - w)(1 - decay) (the conditional
    autoregressive Wishart model with scalar dynamics and targeting). (decay, w) minimise the mean Stein loss
    on the training indices (Wishart quasi-likelihood), decay over the EWMA grid and w in [0, 1]."""
    cov, slot = ctx.cov, ctx.series.slot
    out = {}
    burn = 22 * ctx.per_day
    paths_plain = ewma_paths(cov, EWMA_GRID)
    for name, use_slot in (("realized_bekk", False), ("realized_bekk_slot", True)):
        f = ctx.empty()
        chosen = []
        for fold in ctx.folds:
            end = fold.test.max() + 1
            if use_slot:
                d = slot_factors(cov, slot, fold.train, ctx.per_day)[slot[:end]]
                c = scale(cov[:end], 1.0 / d)
                paths = ewma_paths(c, EWMA_GRID)
            else:
                d, c, paths = None, cov[:end], paths_plain[:, :end]
            tr = fold.train[fold.train >= burn]
            mean = c[fold.train].mean(0)
            best = None
            for g in range(len(EWMA_GRID)):
                e = paths[g, tr]
                res = optimize.minimize_scalar(lambda w: float(qlike(w * mean + (1 - w) * e, c[tr]).mean()),
                                               bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-3})
                for w, v in ((res.x, res.fun), (0.0, float(qlike(e, c[tr]).mean()))):
                    if best is None or v < best[0]:
                        best = (float(v), g, float(w))
            _, g, w = best
            ft = w * mean + (1 - w) * paths[g, fold.test]
            f[fold.test] = scale(ft, d[fold.test]) if use_slot else ft
            lam = EWMA_GRID[g]
            chosen.append({"decay_b": lam, "weight_long_run": w, "a": (1 - w) * (1 - lam), "train_qlike": best[0]})
        out[name] = (f, {
            "description": "Scalar-BEKK-type recursion on realized matrices with targeting (scalar CAW; equivalently an EWMA mixed "
                           "with the training-mean matrix): H[t] = (1-a-b) M + a cov[t-1] + b H[t-1]. Parameters by Wishart "
                           "quasi-likelihood (mean Stein loss) on the training indices, b over the EWMA grid, a continuous."
                           + (" Run on slot-deseasonalised matrices (see ewma_slot) and mapped back." if use_slot else ""),
            "per_fold": chosen, "grid_b": list(EWMA_GRID), "variants_tried": 1})
    return out


# ---------------------------------------------------------------- Ledoit-Wolf

def lw_grid(per_day: int) -> list[int]:
    """Numbers of past windows: a few short ones inside the day, then whole days."""
    return sorted({k for k in (1, 2, 4) if k < per_day} | {per_day * d for d in LW_DAYS})


def lw_stats(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-window sums needed by the estimator: S = sum x x' and Q[i, j] = sum x_i^2 x_j^2."""
    s = np.einsum("tmi,tmj->tij", r, r)
    r2 = r * r
    q = np.einsum("tmi,tmj->tij", r2, r2)
    return s, q


def _rolling_sum(x: np.ndarray, k: int) -> np.ndarray:
    """out[t] = sum of x[max(0, t - k) : t] (the k entries before t); out[0] = 0."""
    cs = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, 0)])
    t = np.arange(len(x))
    return cs[t] - cs[np.maximum(t - k, 0)]


def lw_shrink(s_sum: np.ndarray, q_sum: np.ndarray, n_obs: np.ndarray, corr: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Ledoit-Wolf (2004) linear shrinkage of the second-moment matrix of n_obs zero-mean observations.

    s_sum  (..., n, n) sum of x x';  q_sum (..., n, n) sum of x_i^2 x_j^2;  n_obs (...) number of observations
    corr=False: target mu * I with mu the mean variance (the estimator of Ledoit and Wolf 2004, the same
                as sklearn.covariance.ledoit_wolf(assume_centered=True)).
    corr=True:  the same estimator applied to the observations scaled to unit sample variance, i.e. the
                correlation matrix is shrunk towards the identity and the variances are kept:
                (1 - delta) S + delta diag(S).
    Returns (per-observation covariance estimate, shrinkage intensity delta).
    """
    n = s_sum.shape[-1]
    nn = np.asarray(n_obs, float)[..., None, None]
    s = s_sum / nn
    if corr:
        var = np.einsum("...ii->...i", s)
        ok = var > 0
        sd = np.sqrt(np.where(ok, var, 1.0))
        dd = sd[..., :, None] * sd[..., None, :]
        sz = s / dd
        qz = q_sum / dd ** 2
        mu = np.ones(s.shape[:-2])
    else:
        sz, qz = s, q_sum
        mu = np.einsum("...ii->...", s) / n
    eye = np.eye(n)
    d2 = ((sz - mu[..., None, None] * eye) ** 2).sum((-1, -2))
    b2 = (qz.sum((-1, -2)) / nn[..., 0, 0] - (sz ** 2).sum((-1, -2))) / nn[..., 0, 0]
    delta = np.where(d2 > 0, np.clip(b2, 0.0, d2) / np.where(d2 > 0, d2, 1.0), 1.0)
    dl = delta[..., None, None]
    est = (1 - dl) * sz + dl * mu[..., None, None] * eye
    if corr:
        est = np.where(ok.all(-1)[..., None, None], est * dd, np.nan)  # undefined if an asset did not move
    return est, delta


def lw_paths(ctx: Ctx, grid: list[int], corr: bool) -> tuple[np.ndarray, np.ndarray]:
    """F (G, T, n, n): the forecast of cov[t] from the one-minute returns of the grid[g] windows before t."""
    series = ctx.series
    s, q = lw_stats(window_returns(ctx.panel, series))
    out = np.full((len(grid),) + s.shape, np.nan)
    deltas = np.full((len(grid), len(s)), np.nan)
    for g, k in enumerate(grid):
        n_win = np.minimum(np.arange(len(s)), k)
        est, delta = lw_shrink(_rolling_sum(s, k)[1:], _rolling_sum(q, k)[1:], n_win[1:] * series.window, corr)
        out[g, 1:] = to_series_scale(series.window * est, series)
        deltas[g, 1:] = delta
    return out, deltas


def ledoit_wolf(ctx: Ctx) -> dict:
    """ledoit_wolf (identity target) and ledoit_wolf_corr (correlations shrunk to the identity)."""
    cov = ctx.cov
    grid = lw_grid(ctx.per_day)
    out = {}
    for name, corr in (("ledoit_wolf", False), ("ledoit_wolf_corr", True)):
        paths, deltas = lw_paths(ctx, grid, corr)
        ok = np.isfinite(paths[:, 1:]).all((2, 3))
        eig = np.full(paths.shape[:2], -np.inf)
        eig[:, 1:][ok] = np.linalg.eigvalsh(paths[:, 1:][ok])[:, 0]
        loss = np.full(paths.shape[:2], np.inf)
        good = eig > 0
        for g in range(len(grid)):
            loss[g, good[g]] = qlike(paths[g, good[g]], cov[good[g]])
        f = ctx.empty()
        chosen, shr = [], []
        n_fallback = 0
        for fold in ctx.folds:
            fit, val = ctx.split(fold.train)
            usable = good[:, val].all(1) & good[:, fold.train[fold.train >= 1]].all(1)  # a K that ever failed is not used
            if ctx.bar_based:
                v = np.where(usable, loss[:, val].mean(1), np.inf)
            else:  # the target is not the bar-based matrix: validate on the forecasts mapped to its scale
                v = np.array([float(qlike(ctx.to_target(paths[g, val], fit, val), cov[val]).mean()) if usable[g] else np.inf
                              for g in range(len(grid))])
            g = int(np.argmin(v))
            ok = good[g, fold.test]
            f[fold.test[ok]] = ctx.to_target(paths[g, fold.test[ok]], fold.train, fold.test[ok])
            for t in fold.test[~ok]:  # singular or undefined on a test window: next longer K that works
                g2 = next(j for j in range(g + 1, len(grid)) if good[j, t])
                f[t] = ctx.to_target(paths[g2, t:t + 1], fold.train, np.array([t]))[0]
                n_fallback += 1
            chosen.append(grid[g])
            shr.append(float(deltas[g, fold.test].mean()))
        target = "mu * I, mu the mean variance (Ledoit and Wolf 2004)" if not corr else \
            "the diagonal of the sample matrix, i.e. Ledoit-Wolf applied to returns scaled to unit sample variance (the " \
            "correlation matrix shrunk to the identity)"
        out[name] = (f, {
            "description": "Ledoit-Wolf linear shrinkage of the second-moment matrix of the one-minute returns (no demeaning, as in "
                           f"the realized matrix) in the last K windows before the target, times the window length; target {target}. "
                           "K (in windows) chosen per fold on the validation block by mean QLIKE."
                           + (f" The series' shrinkage {ctx.series.shrink:g} is applied to the forecast." if ctx.series.shrink else "")
                           + ctx.inputs_note,
            "grid_windows": grid, "K_per_fold": chosen, "mean_shrinkage_intensity_on_test_per_fold": shr,
            "test_windows_where_a_longer_K_was_substituted": n_fallback,
            "val_days": ctx.val_days, "variants_tried": len(grid)})
    return out


# ---------------------------------------------------------------- DCC-GARCH

def _dcc_prepare(ret: np.ndarray, k: int, mc: bool) -> tuple[np.ndarray, np.ndarray]:
    """k-minute returns r (days, bins, n) inside the session and the daily level (days, n).

    mc ("multiplicative component", Engle and Sokalska 2012): each day's returns are divided by a daily
    volatility level, the RiskMetrics EWMA (decay 0.94) of the asset's realized variance on previous
    days. Day 0 has no previous day and gets the level of day 1 (it is never a forecast target).
    """
    days, minutes, n = ret.shape
    nb = minutes // k
    r = ret[:, : nb * k].reshape(days, nb, k, n).sum(2)
    level = np.ones((days, n))
    if mc:
        rv = (r ** 2).sum(1)
        e = rv[0].copy()
        level[0] = e
        for d in range(1, days):
            level[d] = e
            e = RISKMETRICS_DAILY * e + (1 - RISKMETRICS_DAILY) * rv[d]
        level = np.sqrt(np.maximum(level, 1e-300))
    return r, level


def dcc_fit(ret: np.ndarray, k: int, mc: bool, d_end: int, method: str = "full", prof_minutes: int = 5,
            profile: str = "arith") -> dict:
    """Two-step fit on days [0, d_end) of the one-minute panel ret (days, minutes, n).

    1. k-minute returns inside the session (overnight returns are not in the panel; the recursions run
       across the gap), optionally divided by a daily level (mc).
    2. Deseasonalise: divide by the time-of-day volatility profile, the root of the training mean of the
       squared return in each bin, averaged over blocks of prof_minutes (for k below that). With `profile`
       other than "arith" the mean over the training days of each block's mean squared return is replaced
       by that centre (see `centre`); the GARCH step targets the variance of the result, so the level of
       the profile does not matter.
    3. GARCH(1,1) per asset by Gaussian QML, then DCC(1,1) with correlation targeting.
    """
    r, level = _dcc_prepare(ret, k, mc)
    days, nb, n = r.shape
    tr = r[:d_end] / level[:d_end, None, :]
    pb = max(1, prof_minutes // k)
    if profile == "arith":
        m2 = (tr ** 2).mean(0)  # (nb, n)
        prof = np.concatenate([np.repeat(m2[i:i + pb].mean(0, keepdims=True), len(m2[i:i + pb]), 0) for i in range(0, nb, pb)])
    else:
        sq = tr ** 2
        prof = np.concatenate([np.repeat(centre(sq[:, i:i + pb].mean(1), profile)[None], sq[:, i:i + pb].shape[1], 0)
                               for i in range(0, nb, pb)])
    prof = np.maximum(prof, 1e-12 * prof.mean(0))
    scl = np.sqrt(prof)
    z = (tr / scl).reshape(-1, n)
    garch = [dccm.fit_garch(np.ascontiguousarray(z[:, i])) for i in range(n)]
    h = np.stack([dccm.garch_filter(np.ascontiguousarray(z[:, i]), g["omega"], g["alpha"], g["beta"], g["h0"])[:-1]
                  for i, g in enumerate(garch)], 1)
    eps = z / np.sqrt(h)
    fit = dccm.fit_dcc(eps, method)
    return {"k": int(k), "mc": bool(mc), "d_end": int(d_end), "profile": profile, "scale": scl.tolist(),
            "omega": [g["omega"] for g in garch], "alpha": [g["alpha"] for g in garch], "beta": [g["beta"] for g in garch],
            "h0": [g["h0"] for g in garch], "a": fit["a"], "b": fit["b"], "qbar": fit["qbar"].tolist(),
            "nll": fit["nll"], "nll_ccc": fit["nll_ccc"], "method": method, "n_obs": fit["n_obs"], "n_eval": fit["n_eval"]}


def dcc_window_starts(days: int, bins_per_day: int, bins_per_window: int) -> np.ndarray:
    """Index, in the day-concatenated series of k-minute bins, of the first bin of every window."""
    per_day = bins_per_day // bins_per_window
    return (np.arange(days)[:, None] * bins_per_day + np.arange(per_day)[None, :] * bins_per_window).reshape(-1)


def dcc_window_bins(ret: np.ndarray, k: int, window: int) -> np.ndarray:
    """(T, window // k, n): the k-minute returns the DCC model assigns to each window (used by the alignment test)."""
    r, _ = _dcc_prepare(ret, k, False)
    days, nb, n = r.shape
    m = window // k
    flat = r.reshape(-1, n)
    starts = dcc_window_starts(days, nb, m)
    return flat[starts[:, None] + np.arange(m)[None, :]]


def dcc_path(ret: np.ndarray, p: dict, window: int) -> np.ndarray:
    """F (days * windows_per_day, n, n): forecast of the realized covariance of each window from the
    returns before it, with the parameters p frozen. windows_per_day = minutes // window: window j of a day
    covers the minutes [j * window, (j + 1) * window); minutes after the last whole window enter the
    filters (they precede the next day's windows) and no forecast.

    At the start of a window the filters give the one-step variances h1 and correlation R1. For the s-th
    bin of the window (s = 1..m): h_s = omega + (alpha + beta) h_{s-1}, R_s = Qbar + (a + b)^(s-1) (R1 - Qbar)
    (Engle and Sheppard's forecast of the correlation), and the forecast is sum_s D_s R_s D_s with D_s the
    volatilities of bin s including the time-of-day profile (and the daily level for mc).
    """
    k, mc = p["k"], p["mc"]
    r, level = _dcc_prepare(ret, k, mc)
    days, nb, n = r.shape
    window = int(window)
    if window % k:
        raise ValueError("the window must be a multiple of the return horizon")
    m = window // k
    per_day = nb // m
    scl = np.asarray(p["scale"])
    omega, alpha, beta, h0 = (np.asarray(p[x]) for x in ("omega", "alpha", "beta", "h0"))
    qbar = np.ascontiguousarray(p["qbar"], float)
    z = (r / level[:, None, :] / scl).reshape(-1, n)
    h = np.stack([dccm.garch_filter(np.ascontiguousarray(z[:, i]), omega[i], alpha[i], beta[i], h0[i]) for i in range(n)], 1)
    eps = z / np.sqrt(h[:-1])
    starts = dcc_window_starts(days, nb, m)
    r1 = dccm.dcc_filter(np.ascontiguousarray(eps), p["a"], p["b"], qbar, starts.astype(np.int64))
    hs = np.empty((len(starts), m, n))
    hs[:, 0] = h[starts]
    for s in range(1, m):
        hs[:, s] = omega + (alpha + beta) * hs[:, s - 1]
    slot = np.tile(np.arange(per_day), days)
    day = np.repeat(np.arange(days), per_day)
    prof_w = scl[: per_day * m].reshape(per_day, m, n)
    d = prof_w[slot] * np.sqrt(hs) * level[day][:, None, :]
    c = (p["a"] + p["b"]) ** np.arange(m)
    a_sum = np.einsum("tsi,tsj->tij", d, d)
    b_sum = np.einsum("s,tsi,tsj->tij", c, d, d)
    return sym(qbar * a_sum + (r1 - qbar) * b_sum)


def _dcc_key(ret: np.ndarray, roots: list[str], k: int, mc: bool, d_end: int, method: str, profile: str = "arith") -> str:
    h = hashlib.sha1(np.ascontiguousarray(ret[:d_end]).tobytes())
    h.update(json.dumps([list(roots), k, mc, d_end, method, DCC_VERSION] + ([] if profile == "arith" else [profile])).encode())
    return h.hexdigest()[:20]


def _dcc_fit_cached(ret, roots, k, mc, d_end, method, cache_dir, profile: str = "arith") -> dict:
    path = None if cache_dir is None else Path(cache_dir) / f"dcc_{_dcc_key(ret, roots, k, mc, d_end, method, profile)}.json"
    if path is not None and path.exists():
        return json.loads(path.read_text())
    p = dcc_fit(ret, k, mc, d_end, method, profile=profile)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{np.random.default_rng().integers(1 << 30)}.part")
        tmp.write_text(json.dumps(p))
        tmp.replace(path)
    return p


def dcc_positions(ctx: Ctx) -> np.ndarray:
    """Index of every window of the series in the output of dcc_path (all windows of all panel days)."""
    s = ctx.series
    return s.day * (ctx.panel.ret.shape[1] // int(s.window)) + s.slot


def dcc_variants(window: int) -> dict[str, tuple[int, bool]]:
    """name -> (return horizon in minutes, multiplicative daily component)."""
    v = {"dcc_w": (window, False), "dcc_5m": (5, False), "dcc_1m": (1, False), "dcc_mc_5m": (5, True), "dcc_mc_1m": (1, True)}
    return {k: x for k, x in v.items() if window % x[0] == 0}


def dcc_garch(ctx: Ctx) -> dict:
    """The five DCC-GARCH variants and dcc_garch, the variant chosen per fold on the validation block."""
    from joblib import Parallel, delayed
    series, cov, ret = ctx.series, ctx.cov, ctx.panel.ret
    variants = dcc_variants(series.window)
    pos = dcc_positions(ctx)
    n_train_days = [int(series.day[f.train].max()) + 1 for f in ctx.folds]
    tasks = sorted({(k, mc, d) for k, mc in variants.values() for dd in n_train_days for d in (dd, dd - ctx.val_days)})
    fits = Parallel(n_jobs=ctx.n_jobs)(delayed(_dcc_fit_cached)(ret, series.roots, k, mc, d, ctx.dcc_method, ctx.cache_dir)
                                       for k, mc, d in tasks)
    fits = dict(zip(tasks, fits))

    def path(k, mc, d, rows):
        return ctx.to_target(to_series_scale(dcc_path(ret, fits[(k, mc, d)], series.window)[pos], series), rows)

    out = {}
    val_loss = {}
    forecasts = {}
    for name, (k, mc) in variants.items():
        f = ctx.empty()
        per_fold, vl = [], []
        for fold, dd in zip(ctx.folds, n_train_days):
            fit, val = ctx.split(fold.train)
            vl.append(float(qlike(path(k, mc, dd - ctx.val_days, fit)[val], cov[val]).mean()))
            f[fold.test] = path(k, mc, dd, fold.train)[fold.test]
            p = fits[(k, mc, dd)]
            per_fold.append({"a": p["a"], "b": p["b"], "garch_persistence_median": float(np.median(np.add(p["alpha"], p["beta"]))),
                             "garch_alpha_median": float(np.median(p["alpha"])), "nll": p["nll"], "nll_ccc": p["nll_ccc"],
                             "n_obs": p["n_obs"], "validation_qlike": vl[-1]})
        val_loss[name], forecasts[name] = vl, f
        horizon = f"{k}-minute returns" + (" (one return per window)" if k == series.window else "")
        out[name] = (f, {
            "description": f"DCC(1,1)-GARCH(1,1) on {horizon} inside the session, deseasonalised by a training-set time-of-day "
                           "volatility profile" + (", after dividing each day by a daily volatility level (RiskMetrics EWMA of the "
                                                   "asset's realized variance on previous days; Engle-Sokalska component model)" if mc else "")
                           + f". Two-step Gaussian QML on the training days ({ctx.dcc_method} likelihood for the correlation step, "
                           "correlation targeting). The forecast of a window aggregates the multi-step forecasts of its bins."
                           + (f" The series' shrinkage {series.shrink:g} is applied to the forecast." if series.shrink else "")
                           + ctx.inputs_note,
            "return_minutes": k, "daily_component": mc, "per_fold": per_fold, "variant_of": "dcc_garch", "variants_tried": len(variants)})
    f = ctx.empty()
    chosen = []
    for j, fold in enumerate(ctx.folds):
        best = min(variants, key=lambda nm: val_loss[nm][j])
        f[fold.test] = forecasts[best][fold.test]
        chosen.append(best)
    out["dcc_garch"] = (f, {
        "description": "DCC(1,1)-GARCH(1,1): of the variants " + ", ".join(variants) + " (return horizon and daily component), the one "
                       "with the lowest mean QLIKE on the validation block of each fold, fitted on days before the block; then "
                       "refitted on all training days.",
        "variant_per_fold": chosen, "validation_qlike_per_fold": val_loss, "val_days": ctx.val_days,
        "variants_tried": len(variants)})
    return out


# ---------------------------------------------------------------- round two: one driver for centres and scale factors

def stein_ratio(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """rho = tr(F^-1 C) / n per window; the mean of rho is the scalar that makes c F Stein-optimal."""
    return np.trace(np.linalg.solve(f, c), axis1=-1, axis2=-2) / f.shape[-1]


def online_kappa(rho: np.ndarray, rows: np.ndarray, idx: np.ndarray, half_life: float) -> np.ndarray:
    """kappa[j] for the targets idx[j] (all after rows[-1]): the exponentially weighted mean of rho over the
    windows `rows` (weights lam^age, lam = 0.5^(1 / half_life), half_life in windows) and over every window
    after them and before the target. kappa for a target uses rho of earlier windows only."""
    lam = 0.5 ** (1.0 / half_life)
    first, last = int(rows[-1]) + 1, int(np.max(idx))
    wts = lam ** np.arange(len(rows))[::-1]
    num, den = float((wts * rho[rows]).sum()), float(wts.sum())
    m = np.empty(last + 1)
    for t in range(first, last + 1):
        m[t] = num / den
        num, den = lam * num + rho[t], lam * den + 1.0
    return m[idx]


class EwmaCore:
    """EWMA of the matrices after the time-of-day adjustment `centre` (None: no adjustment), mapped back to
    the slot of the target. Inner hyperparameter: the decay."""
    grid = EWMA_GRID
    warm = 1

    def __init__(self, centre: str | None = None):
        self.centre = centre

    def paths(self, ctx: Ctx, rows: np.ndarray, end: int, grid) -> tuple[np.ndarray, list]:
        cov, slot = ctx.cov, ctx.series.slot
        if self.centre is None or ctx.per_day == 1:  # nothing depends on the rows: one computation for the series
            key = ("ewma_paths", tuple(grid))
            if key not in ctx.memo:
                ctx.memo[key] = ewma_paths(cov, grid)
            return ctx.memo[key][:, :end], [{} for _ in grid]
        remove, restore = slot_transform(cov, slot, rows, ctx.per_day, self.centre)
        out = ewma_paths(remove(cov[:end], slot[:end]), grid)
        for g in range(len(grid)):
            out[g, 1:] = restore(out[g, 1:], slot[1:end])
        return out, [{} for _ in grid]

    def text(self, ctx: Ctx) -> str:
        return "Euclidean EWMA of past matrices" + centre_text(self.centre, ctx)


class HarCore:
    """HAR on the matrices with pooled non-negative scalar coefficients (see `har`), after the time-of-day
    adjustment `centre`. crit "ls": non-negative least squares; "qlike": Stein loss."""
    grid = (None,)

    def __init__(self, centre: str | None = None, crit: str = "qlike"):
        self.centre, self.crit = centre, crit

    def paths(self, ctx: Ctx, rows: np.ndarray, end: int, grid) -> tuple[np.ndarray, list]:
        cov, slot, lags = ctx.cov, ctx.series.slot, har_lags(ctx.per_day)
        names = ["train_mean"] + [f"avg_{lag}" for lag in lags]
        remove, restore = slot_transform(cov, slot, rows, ctx.per_day, self.centre)
        c = remove(cov[:end], slot[:end])
        if self.centre is None:
            if "har_features" not in ctx.memo:
                ctx.memo["har_features"] = har_features(cov, lags)
            x = ctx.memo["har_features"][:, :end]
        else:
            x = har_features(c, lags)
        tr = rows[rows >= lags[-1]]
        mean = c[rows].mean(0)
        sd = np.sqrt(np.diag(mean))
        w = 1.0 / np.outer(sd, sd)  # put all assets on the same scale in the regression
        z_tr = np.concatenate([np.broadcast_to(mean, (1, len(tr)) + mean.shape), x[:, tr]]) * w
        nn, ols = _har_ls(z_tr, c[tr] * w)
        beta = nn if self.crit == "ls" else _har_qlike(z_tr, c[tr] * w, nn)
        out = np.full((1,) + c.shape, np.nan)
        t = np.arange(lags[-1], end)
        out[0, t] = restore(beta[0] * mean + np.einsum("k,ktij->tij", beta[1:], x[:, t]), slot[t])
        return out, [{"coef": dict(zip(names, (float(b) for b in beta))), "n_train": int(len(tr))}]

    def text(self, ctx: Ctx) -> str:
        how = ("pooled least squares over all matrix elements, each asset scaled by its training-mean volatility, coefficients "
               "constrained to be non-negative (NNLS)") if self.crit == "ls" else \
            "coefficients >= 0 minimising the mean Stein/QLIKE loss on the training rows (Wishart quasi-likelihood)"
        return (f"HAR on the matrices: cov[t] regressed on the training-mean matrix and the averages of the last {har_lags(ctx.per_day)} "
                f"windows with one scalar coefficient per regressor; {how}") + centre_text(self.centre, ctx)


class BekkCore:
    """Scalar-BEKK-type recursion on realized matrices with targeting (see `realized_bekk`), after the
    time-of-day adjustment `centre`."""
    grid = (None,)

    def __init__(self, centre: str | None = None):
        self.centre = centre

    def paths(self, ctx: Ctx, rows: np.ndarray, end: int, grid) -> tuple[np.ndarray, list]:
        cov, slot = ctx.cov, ctx.series.slot
        burn = 22 * ctx.per_day
        remove, restore = slot_transform(cov, slot, rows, ctx.per_day, self.centre)
        c = remove(cov[:end], slot[:end])
        if self.centre is None:
            key = ("ewma_paths", tuple(EWMA_GRID))
            if key not in ctx.memo:
                ctx.memo[key] = ewma_paths(cov, EWMA_GRID)
            paths = ctx.memo[key][:, :end]
        else:
            paths = ewma_paths(c, EWMA_GRID)
        tr = rows[rows >= burn]
        mean = c[rows].mean(0)
        best = None
        for g in range(len(EWMA_GRID)):
            e = paths[g, tr]
            res = optimize.minimize_scalar(lambda w: float(qlike(w * mean + (1 - w) * e, c[tr]).mean()),
                                           bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-3})
            for w, v in ((res.x, res.fun), (0.0, float(qlike(e, c[tr]).mean()))):
                if best is None or v < best[0]:
                    best = (float(v), g, float(w))
        _, g, w = best
        out = np.full((1,) + c.shape, np.nan)
        out[0, 1:] = restore(w * mean + (1 - w) * paths[g, 1:], slot[1:end])
        lam = EWMA_GRID[g]
        return out, [{"decay_b": lam, "weight_long_run": w, "a": (1 - w) * (1 - lam), "train_qlike": best[0]}]

    def text(self, ctx: Ctx) -> str:
        return ("Scalar-BEKK-type recursion on realized matrices with targeting (scalar CAW): H[t] = (1-a-b) M + a cov[t-1] + b H[t-1], "
                "M the training mean; parameters by Wishart quasi-likelihood (mean Stein loss) on the training rows, b over the EWMA "
                "grid, a continuous") + centre_text(self.centre, ctx)


class DccCore:
    """DCC(1,1)-GARCH(1,1) on k-minute returns (see `dcc_fit`, `dcc_path`), with the daily component (mc) and
    the centre `profile` of the time-of-day profile. Parameters fitted on the days of the training rows."""
    grid = (None,)

    def __init__(self, k: int = 1, mc: bool = True, profile: str = "arith"):
        self.k, self.mc, self.profile = k, mc, profile

    def tasks(self, ctx: Ctx, scale: str) -> list[tuple]:
        """The fits `run_core` will ask for, so that they can be made in parallel beforehand."""
        out = []
        for fold in ctx.folds:
            d = int(ctx.series.day[fold.train].max()) + 1
            out.append((self.k, self.mc, d, self.profile))
            if scale == "online":
                out.append((self.k, self.mc, d - ctx.val_days, self.profile))
        return out

    def paths(self, ctx: Ctx, rows: np.ndarray, end: int, grid) -> tuple[np.ndarray, list]:
        s = ctx.series
        d = int(s.day[rows].max()) + 1
        p = _dcc_fit_cached(ctx.panel.ret, s.roots, self.k, self.mc, d, ctx.dcc_method, ctx.cache_dir, self.profile)
        key = ("dcc_path", self.k, self.mc, d, self.profile)
        if key not in ctx.memo:
            ctx.memo[key] = to_series_scale(dcc_path(ctx.panel.ret, p, s.window)[dcc_positions(ctx)], s)
        f = ctx.to_target(ctx.memo[key][:end], rows)
        return f[None], [{"a": p["a"], "b": p["b"], "garch_persistence_median": float(np.median(np.add(p["alpha"], p["beta"]))),
                          "nll": p["nll"], "nll_ccc": p["nll_ccc"], "n_obs": p["n_obs"]}]

    def text(self, ctx: Ctx) -> str:
        prof = "the arithmetic mean" if self.profile == "arith" else f"the centre `{self.profile}`"
        return (f"DCC(1,1)-GARCH(1,1) on {self.k}-minute returns inside the session, deseasonalised by a time-of-day volatility "
                f"profile ({prof} over the training days of the mean squared return of each 5-minute block)"
                + (", after dividing each day by a daily volatility level (RiskMetrics EWMA of the asset's realized variance on "
                   "previous days; Engle-Sokalska component model)" if self.mc else "")
                + f". Two-step Gaussian QML on the training days ({ctx.dcc_method} likelihood, correlation targeting). The forecast "
                "of a window aggregates the multi-step forecasts of its bins."
                + (f" The series' shrinkage {s_shrink(ctx):g} is applied to the forecast." if s_shrink(ctx) else "") + ctx.inputs_note)


def s_shrink(ctx: Ctx) -> float:
    return float(ctx.series.shrink)


def centre_text(kind: str | None, ctx: Ctx) -> str:
    if kind is None:
        return ""
    if ctx.per_day == 1:
        return ". One window per day: there is no time-of-day pattern to remove"
    what = {"arith": "the arithmetic mean", "diag": "the arithmetic mean", "geo": "the geometric mean", "median": "the median",
            "wins95": "the arithmetic mean after capping at the 95% quantile", "wins99": "the arithmetic mean after capping at the 99% quantile"}
    if kind in what:
        return (f". Time of day: each matrix is divided by per-asset slot volatility factors (D_k^-1 C D_k^-1; d_k,i^2 is {what[kind]} of the "
                "training variances of asset i in slot k), the model is run on the result and the forecast is mapped back with the "
                "factors of the slot of its target")
    if kind == "matrix":
        return (". Time of day: each matrix of slot k is mapped by A_k C A_k' with A_k = M^(1/2) M_k^(-1/2), M_k the arithmetic mean of "
                "the training matrices of the slot and M their average; the forecast is mapped back with the inverse map of its slot")
    return (". Time of day: each matrix of slot k is mapped by A_k C A_k' with A_k = M^(1/2) M_k^(-1/2), M_k = D_k R_k D_k with D_k the "
            "geometric means of the training volatilities of the slot and R_k the mean of the correlation matrices of its training "
            "windows, M the average of the M_k; the forecast is mapped back with the inverse map of its slot")


def run_core(ctx: Ctx, core, scale: str = "none", half_lives=HALF_LIVES) -> tuple[np.ndarray, dict]:
    """Forecasts of `core` on the test indices of every fold, with the Stein scale factor `scale`.

    Per fold, with (fit, val) the split of the training rows:
      1. inner hyperparameter (if the core has a grid): the value with the lowest mean Stein loss on val of the
         forecasts with parameters from `fit`; with a scale factor, of those forecasts multiplied by the mean of
         rho over the fit rows;
      2. "online": the half-life with the lowest mean Stein loss on val of kappa_t F_t, kappa from rho over the
         fit rows and then every window before the target;
      3. the core is refitted on all training rows; "static" multiplies its forecasts by the mean of rho over the
         training rows, "online" by kappa_t started from the training rows and updated through the test block.
    """
    if scale not in SCALES:
        raise ValueError(scale)
    cov, n = ctx.cov, ctx.cov.shape[-1]
    f = ctx.empty()
    per_fold = []
    for fold in ctx.folds:
        fit, val = ctx.split(fold.train)
        v_end, t_end = int(val.max()) + 1, int(fold.test.max()) + 1
        info, g, pv = {}, 0, None
        if len(core.grid) > 1 or scale == "online":
            pvs, _ = core.paths(ctx, fit, v_end, core.grid)
            if len(core.grid) > 1:
                curve = []
                for j in range(len(core.grid)):
                    k = 1.0
                    if scale != "none":
                        r = fit[np.isfinite(pvs[j, fit]).all((1, 2))]
                        k = float(stein_ratio(pvs[j, r], cov[r]).mean())
                    curve.append(float(qlike(k * pvs[j, val], cov[val]).mean()))
                g = int(np.argmin(curve))
                info["hyper"] = core.grid[g]
            pv = pvs[g]
        pt, meta = core.paths(ctx, fold.train, t_end, (core.grid[g],))
        pt = pt[0]
        info.update(meta[0])
        if scale == "none":
            f[fold.test] = pt[fold.test]
        else:
            rows = fold.train[np.isfinite(pt[fold.train]).all((1, 2))]
            rho = np.full(t_end, np.nan)
            rho[rows] = stein_ratio(pt[rows], cov[rows])
            info["rho_train_mean"] = float(rho[rows].mean())
            if scale == "static":
                kappa = np.full(len(fold.test), info["rho_train_mean"])
            else:
                rows_v = fit[np.isfinite(pv[fit]).all((1, 2))]
                rho_v = np.full(v_end, np.nan)
                rho_v[rows_v] = stein_ratio(pv[rows_v], cov[rows_v])
                rho_v[val] = stein_ratio(pv[val], cov[val])
                curve = [float(qlike(online_kappa(rho_v, rows_v, val, h * ctx.per_day)[:, None, None] * pv[val], cov[val]).mean())
                         for h in half_lives]
                h = half_lives[int(np.argmin(curve))]
                rho[fold.test] = stein_ratio(pt[fold.test], cov[fold.test])
                kappa = online_kappa(rho, rows, fold.test, h * ctx.per_day)
                info["half_life_days"], info["half_life_val_stein"] = h, curve
            f[fold.test] = kappa[:, None, None] * pt[fold.test]
            info["kappa_test_mean"] = float(kappa.mean())
        per_fold.append(info)
    scale_txt = {"none": "",
                 "static": " Stein scale factor: the forecast is multiplied by the mean of tr(F^-1 S)/n over the training rows.",
                 "online": " Stein scale factor: the forecast is multiplied by an exponentially weighted mean of tr(F_u^-1 S_u)/n over "
                           f"all windows u before the target (in-sample on the training rows), half-life in {list(half_lives)} days by "
                           "Stein loss on the validation block."}[scale]
    hyper_txt = ""
    if len(core.grid) > 1:
        hyper_txt = (f" Inner hyperparameter over {len(core.grid)} values by mean Stein loss on the validation block (the last "
                     f"{ctx.val_days} training days; parameters from the days before it), then refitted on all training rows.")
    return f, {"description": core.text(ctx) + "." + hyper_txt + scale_txt, "scale": scale, "per_fold": per_fold,
               "val_days": ctx.val_days, "variants_tried": len(core.grid) * (len(half_lives) if scale == "online" else 1)}


# ---------------------------------------------------------------- combination and driver

def combo(done: dict, ctx: Ctx) -> dict:
    parts = [done[m][0] for m in COMBO]
    f = np.mean(parts, 0)
    return {"combo_all": (f, {"description": "Equal-weight average of the forecasts " + ", ".join(COMBO) + " (no fitted weights)",
                              "variants_tried": 1})}


GROUPS = {"persistence": persistence, "seasonal_persistence": seasonal_persistence, "ewma": ewma, "ewma_slot": ewma_slot,
          "har": har, "realized_bekk": realized_bekk, "ledoit_wolf": ledoit_wolf, "dcc_garch": dcc_garch}


def run(ctx: Ctx, groups: list[str] | None = None, log=None) -> dict:
    """Run the model groups and return name -> (F, meta); every F is checked on the test indices."""
    import time
    idx = _test_idx(ctx)
    done = {}
    for g in (list(GROUPS) if groups is None else groups):
        t0 = time.time()
        res = GROUPS[g](ctx)
        for name, (f, meta) in res.items():
            done[name] = (check_spd(f, idx, name), meta)
        if log:
            log(f"  {g}: {', '.join(res)}  ({time.time() - t0:.1f}s)")
    if all(m in done for m in COMBO):
        for name, (f, meta) in combo(done, ctx).items():
            done[name] = (check_spd(f, idx, name), meta)
    return done
