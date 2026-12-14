"""Realized covariance matrices from tick data.

Every estimator returns an array (days, windows, n, n) for non-overlapping windows of `window_min` minutes
inside the session (the same layout as `spdcov.rcov.realized_cov`).

    calendar_cov      previous-tick prices on a one-second grid, returns over `interval_s` seconds, averaged
                      over the grid offsets (subsampling). Used with mid-quotes (and with trades for the
                      signature and Epps curves).
    refresh_estimates one pass over the trades of each day giving, on refresh-time data,
        rc   plain realized covariance
        rk   multivariate realized kernel of Barndorff-Nielsen, Hansen, Lunde and Shephard (2011), Parzen
             weights, positive semidefinite by construction
        pa   pre-averaged (modulated) realized covariance of Christensen, Kinnebrock and Podolskij (2010)
      and, on request, the two half-sample versions of each (for the split-sample noise floor).
    hy_cov            Hayashi-Yoshida pairwise covariances (not positive semidefinite; a reference for the
                      Epps check only).

Refresh time (inside one window [a, b)): tau_1 is the first moment at which every asset has traded after a,
tau_{k+1} the first moment at which every asset has traded after tau_k. The sample is the last trade price of
every asset at a, tau_1, ..., tau_N and b, so that the windows tile the session and the piece between the
last refresh time and b is not lost (one return per window is therefore not a refresh return).

Bandwidth of the kernel (their rule, simplified as stated): H = mean_i c0 (omega_i^2 / IV_i)^(2/5) m^(3/5),
c0 = 3.5134, m the number of returns in the window, IV_i the integrated variance of asset i in the window
(the day's five-minute subsampled realized variance times window / session) and omega_i^2 the noise variance
of asset i on that day, estimated as max(RV_tick - IV, 0) / (2 trades) from all its trades. They use
RV_dense / (2 n) on thinned trades, which is biased upward on purpose, and 20-minute returns for IV. The
weights are k(h / (H + 1)) for |h| < H + 1, so H = 0 gives the plain realized covariance. End points are
not averaged unless `jitter` > 1.

`simulate_ticks` produces data with a known integrated covariance (correlated Brownian motion, Poisson trade
times, additive noise, rounding to the tick, one-tick-wide quotes sampled every second).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit

from spdcov.data import CovSeries, tick_period
from spdcov.rcov import realized_cov, shrink_to_diagonal, to_corr

ROOT = Path(__file__).resolve().parents[1]
# "" = first period (2024-11 to 2026-11, v2 panel, data/ticks/); "hold" = second period (2022-11 to 2024-11,
# holdout panel, data/ticks/hold/); "pre" and "pre17" = third period (2021-02 / 2020-11 to 2022-10, data/ticks/pre/
# and data/ticks/pre17/). Set with the environment variable so that worker processes agree (spdcov.data.TICK_PERIODS).
PERIOD, PREFIX, PANEL, TICKS = tick_period()
COV = ROOT / "data" / "cov"
SESSION_S = 16800
SEED_S = 300
C0_PARZEN = (12.0 ** 2 / 0.269) ** 0.2  # 3.5134


# ------------------------------------------------------------------ data containers


@dataclass
class TickPanel:
    """Trades of several assets. Asset i on day d is rows start[i][d]:start[i][d+1] of t[i] (seconds after the
    session start, increasing; rows with t <= 0 seed the first price) and px[i] (price)."""
    t: list
    px: list
    start: list
    roots: list[str]
    dates: np.ndarray
    session: float = float(SESSION_S)
    path: str | None = None  # set when the arrays are memory maps of data/ticks/trades/<root>/

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def day(self, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Times and log prices of day d, assets concatenated, and the offsets (n + 1,)."""
        ts = [np.asarray(self.t[i][self.start[i][d]:self.start[i][d + 1]], float) for i in range(len(self.roots))]
        xs = [np.log(np.asarray(self.px[i][self.start[i][d]:self.start[i][d + 1]], float)) for i in range(len(self.roots))]
        off = np.r_[0, np.cumsum([len(a) for a in ts])].astype(np.int64)
        return np.concatenate(ts), np.concatenate(xs), off

    def have(self) -> np.ndarray:
        """(days, n) whether the asset has any trade that day."""
        return np.stack([np.diff(np.asarray(s)) > 0 for s in self.start], axis=1)

    def select(self, roots: list[str]) -> "TickPanel":
        idx = [self.roots.index(r) for r in roots]
        return TickPanel([self.t[i] for i in idx], [self.px[i] for i in idx], [self.start[i] for i in idx],
                         list(roots), self.dates, self.session, self.path)

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.path is not None:  # workers reopen the memory maps instead of receiving copies
            state["t"] = state["px"] = state["start"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.path is not None and self.t is None:
            self.t, self.px, self.start = _open_trades(Path(self.path), self.roots)


def _open_trades(base: Path, roots: list[str]):
    t = [np.load(base / r / "t.npy", mmap_mode="r") for r in roots]
    px = [np.load(base / r / "px.npy", mmap_mode="r") for r in roots]
    start = [np.load(base / r / "start.npy") for r in roots]
    return t, px, start


def load_ticks(roots: list[str] | None = None, base: Path | str = TICKS / "trades", panel: Path | str | None = None) -> TickPanel:
    """Trades written by `pipeline.ticks consolidate`, memory mapped. Days are those of the bar panel."""
    z = np.load(panel or PANEL)
    roots = [str(r) for r in z["roots"]] if roots is None else list(roots)
    t, px, start = _open_trades(Path(base), roots)
    return TickPanel(t, px, start, roots, z["dates"], float(SESSION_S), str(base))


def trade_grid(ticks: TickPanel) -> np.ndarray:
    """(days, session + 1, n) log of the last trade price at each whole second 0..session (previous tick; the
    first trade of the day is used backwards when nothing traded before the session start). NaN for an
    asset with no trade that day."""
    sec = np.arange(int(ticks.session) + 1, dtype=float)
    out = np.full((ticks.n_days, len(sec), len(ticks.roots)), np.nan)
    for i in range(len(ticks.roots)):
        s = ticks.start[i]
        for d in range(ticks.n_days):
            a, b = s[d], s[d + 1]
            if b > a:
                t = np.asarray(ticks.t[i][a:b])
                idx = np.maximum(np.searchsorted(t, sec, "right") - 1, 0)
                out[d, :, i] = np.log(np.asarray(ticks.px[i][a:b])[idx])
    return out


def ffill_rows(x: np.ndarray) -> np.ndarray:
    """Forward fill NaN along axis 1, then fill leading NaN with the first valid value."""
    ok = np.isfinite(x)
    idx = np.where(ok, np.arange(x.shape[1])[None], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = np.take_along_axis(x, idx, axis=1)
    first = ok.argmax(axis=1)
    lead = np.arange(x.shape[1])[None] < first[:, None]
    return np.where(lead, x[np.arange(len(x)), first][:, None], out)


def quote_grid(roots: list[str], base: Path | str = TICKS / "quotes") -> tuple[np.ndarray, np.ndarray]:
    """(days, session + 1, n) log mid-quote at each whole second 0..session (last valid sample at or before
    it, from 08:30:00 on) and (days, n) the share of session seconds with a fresh valid sample."""
    mids, fresh = [], []
    for r in roots:
        z = np.load(Path(base) / f"{r}.npz")
        m = z["mid"]
        fresh.append(np.isfinite(m[:, SEED_S:]).mean(1))
        mids.append(np.log(ffill_rows(m)[:, SEED_S:]))
    return np.stack(mids, axis=-1), np.stack(fresh, axis=-1)


# ------------------------------------------------------------------ calendar time


def calendar_cov(grid: np.ndarray, window_min: int, interval_s: int, subsample: bool = True) -> np.ndarray:
    """Realized covariance of `interval_s`-second returns of a one-second price grid (days, S + 1, n)."""
    return realized_cov(np.diff(grid, axis=1), window_min * 60, interval_s, subsample)


def calendar_halves(grid: np.ndarray, window_min: int, interval_s: int) -> tuple[np.ndarray, np.ndarray]:
    """The estimator on the odd and on the even `interval_s`-second returns of each window (grid offset 0, no
    subsampling), each rescaled to the full window."""
    days, s1, n = grid.shape
    w = window_min * 60
    k = (s1 - 1) // w
    m = w // interval_s
    pts = grid[:, : k * w + 1: interval_s]                      # (days, k * m + 1, n) when interval divides w
    if w % interval_s:
        raise ValueError("interval must divide the window")
    r = np.diff(pts, axis=1).reshape(days, k, m, n)
    h = m // 2
    ra, rb = r[:, :, 0:2 * h:2], r[:, :, 1:2 * h:2]
    scale = m / h
    return scale * np.einsum("dkti,dktj->dkij", ra, ra), scale * np.einsum("dkti,dktj->dkij", rb, rb)


def subsampled_rv(grid: np.ndarray, interval_s: int) -> np.ndarray:
    """(days, n) realized variance over the whole grid from all overlapping `interval_s`-second returns."""
    s = grid.shape[1] - 1
    d = grid[:, interval_s:] - grid[:, :-interval_s]
    return (d ** 2).sum(1) * (s / (d.shape[1] * interval_s))


def overlap_cov(grid: np.ndarray, interval_s: int) -> np.ndarray:
    """(days, n, n) realized covariance over the whole grid from all overlapping returns (full subsampling)."""
    s = grid.shape[1] - 1
    d = grid[:, interval_s:] - grid[:, :-interval_s]
    return np.einsum("dti,dtj->dij", d, d) * (s / (d.shape[1] * interval_s))


# ------------------------------------------------------------------ refresh time


@njit(cache=True)
def refresh_sample(t: np.ndarray, x: np.ndarray, off: np.ndarray, a: float, b: float):
    """Refresh-time sample of one window [a, b). t, x: times and log prices of the assets concatenated,
    asset i in off[i]:off[i+1]. Returns (times (N + 2,), prices (N + 2, n), slowest (N,)): row 0 is the last
    price at or before a, rows 1..N the refresh times, the last row the last price before b; slowest[k] is
    the asset whose trade completed refresh time k + 1. N = -1 (empty arrays) if an asset has no trade."""
    n = len(off) - 1
    p = np.empty(n, np.int64)
    cap = 2 ** 62
    for i in range(n):
        lo, hi = off[i], off[i + 1]
        if hi == lo:
            return np.empty(0), np.empty((0, n)), np.empty(0, np.int64)
        j = lo + np.searchsorted(t[lo:hi], a, side="right")  # first trade after a
        p[i] = j
        k = hi - j
        if k < cap:
            cap = k
    times = np.empty(cap + 2)
    out = np.empty((cap + 2, n))
    slow = np.empty(cap, np.int64)
    times[0] = a
    for i in range(n):
        out[0, i] = x[p[i] - 1] if p[i] > off[i] else x[off[i]]
    m = 0
    while True:
        tau = -np.inf
        who = 0
        done = False
        for i in range(n):
            if p[i] >= off[i + 1] or t[p[i]] >= b:
                done = True
                break
            if t[p[i]] > tau:
                tau = t[p[i]]
                who = i
        if done:
            break
        m += 1
        times[m] = tau
        slow[m - 1] = who
        for i in range(n):
            j = p[i]
            hi = off[i + 1]
            while j < hi and t[j] <= tau:
                j += 1
            p[i] = j
            out[m, i] = x[j - 1]
    times[m + 1] = b
    for i in range(n):
        j = p[i]
        hi = off[i + 1]
        while j < hi and t[j] < b:
            j += 1
        out[m + 1, i] = x[j - 1] if j > off[i] else x[off[i]]
    return times[: m + 2], out[: m + 2], slow[:m]


def parzen(x: np.ndarray | float) -> np.ndarray:
    x = np.abs(np.asarray(x, float))
    return np.where(x <= 0.5, 1 - 6 * x ** 2 + 6 * x ** 3, np.where(x <= 1.0, 2 * (1 - x) ** 3, 0.0))


def kernel_from_returns(r: np.ndarray, h: float) -> np.ndarray:
    """sum_{|l| < h + 1} k(l / (h + 1)) Gamma_l with Gamma_l = sum_j r_j r_{j-l}'. Equal to R' W R with W
    the Toeplitz matrix of a positive definite function, hence positive semidefinite. h = 0 is the plain
    realized covariance."""
    k = r.T @ r
    for lag in range(1, min(int(np.ceil(h + 1.0)) - 1, len(r) - 1) + 1):
        g = r[lag:].T @ r[:-lag]
        k += float(parzen(lag / (h + 1.0))) * (g + g.T)
    return k


def realized_kernel(x: np.ndarray, h: float, jitter: int = 1) -> np.ndarray:
    """Parzen realized kernel of the prices x (m + 1, n). jitter = j averages the first j and the last j
    prices (the end-point treatment of the paper); 1 leaves the end points as they are."""
    if jitter > 1 and len(x) >= 2 * jitter + 1:
        x = np.vstack([x[:jitter].mean(0), x[jitter:-jitter], x[-jitter:].mean(0)])
    return kernel_from_returns(np.diff(x, axis=0), h)


def bnhls_bandwidth(omega2: np.ndarray, iv: np.ndarray, m: int) -> float:
    """mean_i c0 (omega_i^2 / IV_i)^(2/5) m^(3/5)."""
    xi2 = np.maximum(omega2, 0.0) / np.maximum(iv, 1e-300)
    return float(np.mean(C0_PARZEN * xi2 ** 0.4) * m ** 0.6)


def preavg_from_returns(r: np.ndarray, theta: float = 1.0, correct: bool = False) -> np.ndarray:
    """Pre-averaged realized covariance with weights g(u) = min(u, 1 - u) over K = ceil(theta sqrt(m)) returns.

    correct=False  N/(N-K+2) / (psi2 K) sum_i Ybar_i Ybar_i': positive semidefinite, biased upward by the noise term
    correct=True   minus psi1 / (theta^2 psi2) times RC / (2m) (and the matching finite-sample rescaling): not
                   guaranteed positive semidefinite
    """
    m = len(r)
    k = max(2, int(np.ceil(theta * np.sqrt(m))))
    if m - k + 2 < 1:
        return r.T @ r
    j = np.arange(1, k)
    g = np.minimum(j / k, 1 - j / k)
    ybar = np.einsum("tnj,j->tn", np.lib.stride_tricks.sliding_window_view(r, k - 1, axis=0), g)
    psi2 = (g ** 2).sum() / k
    c = (m / (m - k + 2)) / (psi2 * k) * (ybar.T @ ybar)
    if correct:
        psi1 = k * (np.diff(np.r_[0.0, g, 0.0]) ** 2).sum()
        b = psi1 / ((k / np.sqrt(m)) ** 2 * psi2) / (2 * m)
        if b < 0.5:  # K = 2 gives b = 1: the pre-averaged estimator is then the plain one and nothing can be removed
            c = (c - b * (r.T @ r)) / (1 - b)
    return c


def _block_halves(r: np.ndarray, block: int, fn) -> tuple[np.ndarray, np.ndarray]:
    """fn on alternating blocks of `block` consecutive returns, summed within each half and rescaled to the
    whole window by the number of returns."""
    m, n = r.shape
    out = [np.zeros((n, n)), np.zeros((n, n))]
    cnt = [0, 0]
    for b, lo in enumerate(range(0, m, block)):
        seg = r[lo:lo + block]
        out[b % 2] += fn(seg)
        cnt[b % 2] += len(seg)
    return (out[0] * (m / max(cnt[0], 1)), out[1] * (m / max(cnt[1], 1)))


def _day_estimates(t, x, off, session, window_min, which, omega2, iv, h_fixed, h_scale, jitter, theta, halves):
    w = window_min * 60.0
    k = int(session // w)
    n = len(off) - 1
    res = {name: np.full((k, n, n), np.nan) for name in which}
    if halves:
        for name in which:
            res[name + "_a"] = np.full((k, n, n), np.nan)
            res[name + "_b"] = np.full((k, n, n), np.nan)
    n_ref = np.zeros(k, np.int64)
    hs = np.full(k, np.nan)
    slow = np.zeros(n, np.int64)
    for j in range(k):
        times, px, who = refresh_sample(t, x, off, j * w, (j + 1) * w)
        if len(times) == 0:
            continue
        r = np.diff(px, axis=0)
        m = len(r)
        n_ref[j] = len(who)
        slow += np.bincount(who, minlength=n)
        if h_fixed is not None:
            h = float(h_fixed)
        elif omega2 is not None:
            h = h_scale * bnhls_bandwidth(omega2, iv * (w / session), m)
        else:
            h = 0.0
        h = min(h, max(m - 1, 0))
        hs[j] = h
        fns = {"rc": lambda q: q.T @ q, "rk": lambda q: kernel_from_returns(q, h),
               "pa": lambda q: preavg_from_returns(q, theta, False), "pac": lambda q: preavg_from_returns(q, theta, True)}
        for name in which:
            if name == "rk" and jitter > 1:
                res[name][j] = realized_kernel(px, h, jitter)
            else:
                res[name][j] = fns[name](r)
            if halves:
                if name == "rc":
                    block = 1
                elif name == "rk":
                    block = 2 * (int(np.floor(h)) + 1)
                else:
                    block = 2 * max(2, int(np.ceil(theta * np.sqrt(m))))
                res[name + "_a"][j], res[name + "_b"][j] = _block_halves(r, block, fns[name])
    return res, n_ref, hs, slow


class _Days:
    """The days of a chunk as plain arrays, for panels that are not memory mapped (simulations)."""

    def __init__(self, ticks: "TickPanel", days):
        self.session = ticks.session
        self.roots = ticks.roots
        self.data = {int(d): ticks.day(int(d)) for d in days}

    def day(self, d):
        return self.data[int(d)]


def _payload(ticks: "TickPanel", days):
    return ticks if ticks.path is not None else _Days(ticks, days)


def _chunk_estimates(ticks, days, kwargs, omega2, iv):
    out = []
    for d in days:
        t, x, off = ticks.day(d)
        out.append(_day_estimates(t, x, off, ticks.session, omega2=None if omega2 is None else omega2[d],
                                  iv=None if iv is None else iv[d], **kwargs))
    return out


def refresh_estimates(ticks: TickPanel, window_min: int, which=("rc", "rk"), omega2: np.ndarray | None = None,
                      iv: np.ndarray | None = None, h_fixed: float | None = None, h_scale: float = 1.0, jitter: int = 1,
                      theta: float = 1.0, halves: bool = False, n_jobs: int = 1) -> dict:
    """Estimators on refresh-time data for every window of every day.

    which    any of "rc", "rk", "pa" (pre-averaging, positive semidefinite), "pac" (bias corrected)
    omega2, iv  (days, n) noise variance and session integrated variance per asset (from `noise_stats`); the
             kernel bandwidth follows the rule in the module docstring unless h_fixed is given
    halves   also return name_a, name_b: the estimator on alternating blocks of returns (single returns for
             rc, blocks of 2 (floor(H) + 1) returns for rk, of 2 K for pa), each rescaled to the window
    Returns the arrays (days, windows, n, n) by name, plus n_refresh (days, windows), h (days, windows) and
    slowest (days, n): how many refresh times each asset completed.
    """
    kwargs = dict(window_min=window_min, which=tuple(which), h_fixed=h_fixed, h_scale=h_scale, jitter=jitter,
                  theta=theta, halves=halves)
    days = np.arange(ticks.n_days)
    if n_jobs == 1:
        parts = [_chunk_estimates(ticks, days, kwargs, omega2, iv)]
    else:
        from joblib import Parallel, delayed
        chunks = np.array_split(days, min(len(days), 4 * n_jobs))
        parts = Parallel(n_jobs=n_jobs)(delayed(_chunk_estimates)(_payload(ticks, c), c, kwargs, omega2, iv) for c in chunks)
    flat = [r for p in parts for r in p]
    out = {name: np.stack([r[0][name] for r in flat]) for name in flat[0][0]}
    out["n_refresh"] = np.stack([r[1] for r in flat])
    out["h"] = np.stack([r[2] for r in flat])
    out["slowest"] = np.stack([r[3] for r in flat])
    return out


def refresh_cov(ticks: TickPanel, window_min: int, **kw) -> np.ndarray:
    return refresh_estimates(ticks, window_min, which=("rc",), **kw)["rc"]


def kernel_cov(ticks: TickPanel, window_min: int, omega2: np.ndarray, iv: np.ndarray, **kw) -> np.ndarray:
    return refresh_estimates(ticks, window_min, which=("rk",), omega2=omega2, iv=iv, **kw)["rk"]


def preavg_cov(ticks: TickPanel, window_min: int, **kw) -> np.ndarray:
    return refresh_estimates(ticks, window_min, which=("pa",), **kw)["pa"]


def noise_stats(ticks: TickPanel, grid: np.ndarray, sparse_s: int = 300) -> dict:
    """Per day and asset: trades in the session, tick-return realized variance, integrated variance from
    `sparse_s`-second subsampled returns of the trade grid, and omega^2 = max(RV_tick - IV, 0) / (2 trades)."""
    days, n = ticks.n_days, len(ticks.roots)
    n_tr = np.zeros((days, n))
    rv_tick = np.zeros((days, n))
    gamma1 = np.zeros((days, n))
    for i in range(n):
        s = ticks.start[i]
        for d in range(days):
            t = np.asarray(ticks.t[i][s[d]:s[d + 1]])
            x = np.log(np.asarray(ticks.px[i][s[d]:s[d + 1]]))[t > 0]
            n_tr[d, i] = len(x)
            if len(x) > 2:
                r = np.diff(x)
                rv_tick[d, i] = (r ** 2).sum()
                gamma1[d, i] = (r[1:] * r[:-1]).sum()
    iv = subsampled_rv(grid, sparse_s)
    omega2 = np.maximum(rv_tick - iv, 0.0) / (2 * np.maximum(n_tr, 1))
    return {"trades": n_tr, "rv_tick": rv_tick, "iv": iv, "omega2": omega2, "omega2_acov": -gamma1 / np.maximum(n_tr, 1)}


# ------------------------------------------------------------------ Hayashi-Yoshida


def hayashi_yoshida(ta: np.ndarray, xa: np.ndarray, tb: np.ndarray, xb: np.ndarray) -> float:
    """sum over pairs of returns of a and b whose time intervals overlap."""
    if len(ta) < 2 or len(tb) < 2:
        return np.nan
    hi = np.minimum(np.searchsorted(tb, ta[1:], "left"), len(tb) - 1)   # first b time at or after the end
    lo = np.maximum(np.searchsorted(tb, ta[:-1], "right") - 1, 0)       # last b time at or before the start
    return float((np.diff(xa) * (xb[np.maximum(hi, lo)] - xb[lo])).sum())


def thin_last(t: np.ndarray, x: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Last observation of each bin of `step` seconds, with its own time."""
    if step <= 0 or len(t) == 0:
        return t, x
    b = np.floor(t / step)
    last = np.r_[b[1:] != b[:-1], True]
    return t[last], x[last]


def _hy_days(ticks, days, thin):
    n = len(ticks.roots)
    out = np.full((len(days), n, n), np.nan)
    for q, d in enumerate(days):
        t, x, off = ticks.day(d)
        obs = []
        for i in range(n):
            ti, xi = t[off[i]:off[i + 1]], x[off[i]:off[i + 1]]
            if len(ti) == 0:
                obs.append((ti, xi))
                continue
            # last price at or before the session start, then the session
            j = max(np.searchsorted(ti, 0.0, "right") - 1, 0)
            ti, xi = np.r_[0.0, ti[j + 1:]], np.r_[xi[j], xi[j + 1:]]
            obs.append(thin_last(ti, xi, thin))
        for i in range(n):
            out[q, i, i] = (np.diff(obs[i][1]) ** 2).sum() if len(obs[i][0]) > 1 else np.nan
            for j in range(i + 1, n):
                out[q, i, j] = out[q, j, i] = hayashi_yoshida(obs[i][0], obs[i][1], obs[j][0], obs[j][1])
    return out


def hy_cov(ticks: TickPanel, thin: float = 1.0, n_jobs: int = 1) -> np.ndarray:
    """Hayashi-Yoshida covariances over the session, (days, 1, n, n). Trades are first thinned to the last
    one in each `thin`-second bin (0 = all trades). The diagonal is the realized variance of the thinned
    trades, which contains the noise; take variances from another estimator when forming correlations."""
    days = np.arange(ticks.n_days)
    if n_jobs == 1:
        return _hy_days(ticks, days, thin)[:, None]
    from joblib import Parallel, delayed
    chunks = np.array_split(days, min(len(days), 4 * n_jobs))
    return np.concatenate(Parallel(n_jobs=n_jobs)(delayed(_hy_days)(_payload(ticks, c), c, thin) for c in chunks))[:, None]


# ------------------------------------------------------------------ conditioning


def corr_condition(c: np.ndarray) -> np.ndarray:
    """Condition number of the correlation matrix of each covariance matrix (scale free; inf when an asset
    has zero variance or the smallest eigenvalue is not positive)."""
    v = np.diagonal(c, axis1=-2, axis2=-1)
    ok = (v > 0).all(-1) & np.isfinite(c).all((-1, -2))
    out = np.full(c.shape[:-2], np.inf)
    if ok.any():
        w = np.linalg.eigvalsh(to_corr(c[ok]))
        out[ok] = np.where(w[:, 0] > 0, w[:, -1] / np.where(w[:, 0] > 0, w[:, 0], 1.0), np.inf)
    return out


def conditioning(c: np.ndarray, singular_at: float = 1e8) -> dict:
    """Summary of a stack of covariance matrices: share numerically singular (correlation condition number above
    `singular_at`, zero variance, or not finite), and quantiles of the correlation condition number."""
    k = corr_condition(c).ravel()
    fin = k[np.isfinite(k)]
    q = (lambda p: float(np.quantile(fin, p))) if len(fin) else (lambda p: float("nan"))
    return {"matrices": int(len(k)), "share_singular": float((k > singular_at).mean()), "cond_median": q(0.5),
            "cond_p90": q(0.9), "cond_p99": q(0.99), "cond_max": float(k.max())}


def needed_shrink(c: np.ndarray, max_cond: float = 1e3, grid=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2)) -> float:
    """Smallest weight on the diagonal in `grid` for which every matrix has a correlation condition number of at
    most max_cond."""
    for a in grid:
        if corr_condition(shrink_to_diagonal(c, a) if a else c).max() <= max_cond:
            return float(a)
    return float(grid[-1])


# ------------------------------------------------------------------ series for the rest of the project


@dataclass
class TickCovSeries(CovSeries):
    estimator: str = ""
    label: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.label or super().name


def save_cov_series(name: str, cov: np.ndarray, dates: np.ndarray, roots: list[str], window: int, step: float,
                    shrink: float, estimator: str, extra: dict | None = None, base: Path | str = COV) -> Path:
    """cov (days, windows, n, n), already shrunk -> data/cov/<name>.npz in the layout of CovSeries."""
    days, k, n, _ = cov.shape
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{name}.npz"
    np.savez_compressed(path, cov=cov.reshape(days * k, n, n), day=np.repeat(np.arange(days), k), slot=np.tile(np.arange(k), days),
                        dates=dates, roots=np.array(roots), window=window, step=step, shrink=shrink, estimator=estimator,
                        extra=json.dumps(extra or {}, default=float))
    return path


def load_cov_series(name: str, base: Path | str = COV) -> TickCovSeries:
    """A tick-based series written by experiments.t04_series, as a CovSeries (plus `estimator`, `extra`)."""
    z = np.load(Path(base) / f"{name}.npz")
    step = float(z["step"])
    return TickCovSeries(z["cov"], z["day"], z["slot"], z["dates"], [str(r) for r in z["roots"]], int(z["window"]),
                         int(step) if step == int(step) else step, float(z["shrink"]), label=name, estimator=str(z["estimator"]),
                         extra=json.loads(str(z["extra"])))


# ------------------------------------------------------------------ simulation with a known answer


def diurnal_u(u: np.ndarray, depth: float = 0.5) -> np.ndarray:
    """Variance multiplier over the session, u in [0, 1]: high at the start, lowest near two thirds, mean one."""
    raw = 1.0 + depth * np.cos(2 * np.pi * (u - 0.1) / 1.2)
    grid = (np.arange(4096) + 0.5) / 4096
    return raw / (1.0 + depth * np.cos(2 * np.pi * (grid - 0.1) / 1.2)).mean()


@dataclass
class SimTicks:
    ticks: TickPanel
    mid: np.ndarray        # (days, session + 1, n) log mid-quote at whole seconds
    sigma: np.ndarray      # (n, n) integrated covariance of a session
    cum: np.ndarray        # (session / dt + 1,) cumulative share of the session variance on the fine grid
    dt: float

    def true_cov(self, window_min: int) -> np.ndarray:
        """(windows, n, n) integrated covariance of each window (the same every day)."""
        w = window_min * 60
        k = int(self.ticks.session // w)
        edges = (np.arange(k + 1) * w / self.dt).round().astype(int)
        return np.diff(self.cum[edges])[:, None, None] * self.sigma[None]


def simulate_ticks(sigma: np.ndarray, days: int, rate: np.ndarray, noise_sd: np.ndarray, tick: np.ndarray, seed: int = 0,
                   dt: float = 0.25, session: int = SESSION_S, seed_s: int = SEED_S, diurnal: float = 0.5) -> SimTicks:
    """Correlated Brownian motion with session covariance sigma and a deterministic intraday variance pattern.

    rate      (n,) trades per second: trade times are Poisson, independent across assets
    noise_sd  (n,) standard deviation of the additive noise in the log trade price
    tick      (n,) tick size relative to the price: the trade price is rounded to it; the quote is the one-tick
              interval containing the efficient price and the mid-quote is its centre, read every second
    The efficient price lives on a grid of dt seconds.
    """
    rng = np.random.default_rng(seed)
    n = len(sigma)
    chol = np.linalg.cholesky(sigma)
    steps = int(round((session + seed_s) / dt))
    u = (np.arange(steps) * dt - seed_s + dt / 2) / session
    mult = diurnal_u(np.clip(u, 0, 1), diurnal) if diurnal else np.ones(steps)
    var_share = mult * dt / session
    i0 = int(round(seed_s / dt))
    cum = np.r_[0.0, np.cumsum(var_share[i0:])]
    cum_scale = cum[-1]
    var_share, cum = var_share / cum_scale, cum / cum_scale  # the session integrates to sigma exactly
    t_list, p_list, start = [[] for _ in range(n)], [[] for _ in range(n)], np.zeros((n, days + 1), np.int64)
    mid = np.empty((days, session + 1, n))
    sec_idx = i0 + (np.arange(session + 1) / dt).round().astype(int)
    for d in range(days):
        z = rng.standard_normal((steps, n)) * np.sqrt(var_share)[:, None]
        x = np.vstack([np.zeros((1, n)), np.cumsum(z @ chol.T, axis=0)])  # x[j] at time -seed_s + j dt
        for i in range(n):
            m = rng.poisson(rate[i] * (session + seed_s))
            t = np.sort(rng.uniform(-seed_s, session, m))
            t = t[np.r_[True, np.diff(t) > 0]] if m else t
            eff = x[np.floor((t + seed_s) / dt).astype(int), i]
            obs = np.exp(eff + noise_sd[i] * rng.standard_normal(len(t)))
            t_list[i].append(t)
            p_list[i].append(np.maximum(np.rint(obs / tick[i]), 1.0) * tick[i])
            start[i, d + 1] = start[i, d] + len(t)
            mid[d, :, i] = np.log((np.floor(np.exp(x[sec_idx, i]) / tick[i]) + 0.5) * tick[i])
    ticks = TickPanel([np.concatenate(a) for a in t_list], [np.concatenate(a) for a in p_list], [s for s in start],
                      [f"A{i}" for i in range(n)], np.arange(days).astype("datetime64[D]"), float(session))
    return SimTicks(ticks, mid, sigma, cum, dt)
