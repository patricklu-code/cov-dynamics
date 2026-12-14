"""Sustained moves of the covariance structure ("breaks"): measurement, events, an oracle and a detector
(round three, amendment A5 of results/CONFIRMATION_PLAN_2.md; a measurement, not a model family).

Surprise of a measurement S against a causal forecast F, split in three parts (surprise_parts):

    level   mean log-eigenvalue of F^-1 S = log det(F^-1 S) / n
    var     own variances with their level removed: r_i = log(S_ii / F_ii), u = r - mean(r), statistic rms(u)
    corr    correlations: the affine-invariant distance between the correlation matrices of F and of S. It equals
            the distance between F and S after the variances of S are matched to those of F, because both are
            congruences by a diagonal matrix.

"No change" is calibrated in two ways: from the simulated distribution of the three parts when S is a Wishart
measurement of F with the effective number of returns of the series (null_parts; the level part is pivotal, the
other two depend on the correlations of F only, so F itself is used in the simulation), and from the trailing
values of the statistic itself, per time of day (running_baseline).

An event is a sustained excess: a one-sided CUSUM (cusum) of the statistic's causal normal score within its own
trailing distribution (running_rank_z), with the threshold set for a chosen rate of false alarms (cusum_h).

Also here: the concentration of the movement of a path (path_shares) with its surrogate paths, the oracle that
knows the time of an event (oracle_losses), and a level / shape filter whose gain reacts to the CUSUM of its own
innovations (detector_filter). Imports from spdcov.robust are read-only.
"""
from __future__ import annotations

import numpy as np

from spdcov import robust as rb
from spdcov.rcov import shrink_to_diagonal, to_corr

__all__ = ["surprise_parts", "null_parts", "match_m", "running_baseline", "running_rank_z", "cusum_h", "cusum", "merge_onsets", "k_of_m", "path_shares",
           "fisher_z", "smooth_path", "path_steps", "corr_path_steps", "kernel_smooth", "epoch_means", "Surrogate", "block_permutation", "PARTS",
           "whiten", "stein_whitened", "oracle_losses", "ORACLE_CS", "ORACLE_KINDS", "wishart_stat_moments", "detector_filter", "DetectorModel",
           "STREAMS"]

PARTS = ("level", "var", "corr")
TINY = 1e-300


def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


# ---------------------------------------------------------------------------------------------- the surprise and its null

def surprise_parts(f: np.ndarray, s: np.ndarray) -> dict:
    """Level, variance and correlation parts of the surprise of s against the forecast f (batched (..., n, n)).
    Also `vlevel` (mean log variance ratio) and `shape` (norm of the log-eigenvalues of f^-1 s around their mean:
    everything that is not level)."""
    ell = rb.whitened_logeig(f, s)
    level = ell.mean(-1)
    r = np.log(np.maximum(np.einsum("...ii->...i", s), TINY) / np.einsum("...ii->...i", f))
    vlevel = r.mean(-1)
    u = r - vlevel[..., None]
    c = rb.whitened_logeig(to_corr(f), to_corr(s))
    x = ell - level[..., None]
    return {"level": level, "var": np.sqrt((u * u).mean(-1)), "corr": np.sqrt((c * c).sum(-1)), "vlevel": vlevel,
            "shape": np.sqrt((x * x).sum(-1))}


def null_parts(f: np.ndarray, m: int, shrink: float = 0.0, reps: int = 4000, seed: int = 0) -> dict:
    """The parts of the surprise when the measurement is the realized covariance of m Gaussian returns with
    covariance f (n, n), shrunk to its diagonal as the series is. Arrays (reps,)."""
    rng = np.random.default_rng(seed)
    n = f.shape[-1]
    s = rb.simulate_measurements(np.broadcast_to(f, (reps, n, n)), int(m), rng)
    if shrink:
        s = shrink_to_diagonal(s, shrink)
    return surprise_parts(f, s)


def match_m(d2_halves_median: float, n: int, shrink: float = 0.0, reps: int = 1500, seed: int = 0, lo: int = 4, hi: int = 1200) -> float:
    """Effective number of returns of a window: the m for which two half-sample matrices of m / 2 Gaussian returns
    each (shrunk like the series) have the observed median squared affine-invariant distance. A simulation
    instead of the first-order formula of robust.effective_m, which is off when m / 2 is close to n. Bisection in
    log m on a fixed seed (common random numbers are not needed: the function is monotone and steep)."""
    rng_seed = seed

    def med(m_half: int) -> float:
        rng = np.random.default_rng(rng_seed)
        eye = np.broadcast_to(np.eye(n), (reps, n, n))
        a = rb.simulate_measurements(eye, m_half, rng)
        b = rb.simulate_measurements(eye, m_half, rng)
        if shrink:
            a, b = shrink_to_diagonal(a, shrink), shrink_to_diagonal(b, shrink)
        elif m_half < n:
            return np.inf
        return float(np.median((rb.whitened_logeig(a, b) ** 2).sum(-1)))

    a, b = max(lo // 2, 1), hi // 2
    if med(a) < d2_halves_median:
        return float(2 * a)
    if med(b) > d2_halves_median:
        return float(2 * b)
    while b - a > 1:
        c = int(round(np.sqrt(a * b)))
        c = min(max(c, a + 1), b - 1)
        if med(c) > d2_halves_median:
            a = c
        else:
            b = c
    da, db = med(a), med(b)                           # interpolate in log m between the two neighbours
    if not np.isfinite(da):
        return float(2 * b)
    w = (np.log(da) - np.log(d2_halves_median)) / max(np.log(da) - np.log(db), 1e-12)
    return float(2 * np.exp(np.log(a) + w * (np.log(b) - np.log(a))))


def running_baseline(x: np.ndarray, slot: np.ndarray, win_days: int = 60, min_days: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Causal centre and scale of x (T,) per time of day: for row t, the median and half the distance between the
    84% and 16% quantiles of the values of the same slot on the `win_days` days before (rows of the slot strictly
    before t; NaN values of x are skipped). NaN where fewer than `min_days` values exist."""
    x = np.asarray(x, float)
    med, sc = np.full(len(x), np.nan), np.full(len(x), np.nan)
    for j in np.unique(slot):
        rows = np.flatnonzero((slot == j) & np.isfinite(x))
        v = x[rows]
        for i in range(min_days, len(rows)):
            w = v[max(0, i - win_days): i]
            q16, q50, q84 = np.quantile(w, [0.16, 0.5, 0.84])
            med[rows[i]], sc[rows[i]] = q50, 0.5 * (q84 - q16)
    return med, sc


def running_rank_z(x: np.ndarray, slot: np.ndarray, win_days: int = 60, min_days: int = 20) -> np.ndarray:
    """Causal normal score of x (T,) per time of day: z_t = Phi^-1((r + 0.5) / (N + 1)) with r the number of the N
    values of the same slot on the `win_days` days before that lie below x_t (ties count one half). NaN where
    N < min_days. If x_t and the values before it are exchangeable (no change), z_t is a discretised standard
    normal whatever the distribution of x; it is bounded by Phi^-1((N + 0.5) / (N + 1)) (2.40 for N = 60), so the
    size of one extreme window carries no weight beyond its rank."""
    from scipy.stats import norm
    x = np.asarray(x, float)
    z = np.full(len(x), np.nan)
    for j in np.unique(slot):
        rows = np.flatnonzero((slot == j) & np.isfinite(x))
        v = x[rows]
        for i in range(min_days, len(rows)):
            w = v[max(0, i - win_days): i]
            r = (w < v[i]).sum() + 0.5 * (w == v[i]).sum()
            z[rows[i]] = norm.ppf((r + 0.5) / (len(w) + 1.0))
    return z


def cusum_h(arl: float, k: float = 0.5) -> float:
    """Threshold h of the one-sided CUSUM with allowance k whose average run length between false alarms is `arl`
    windows for independent standard normal z (Siegmund's approximation: ARL = (exp(2 k b) - 2 k b - 1) / (2 k^2),
    b = h + 1.166)."""
    lo, hi = 0.0, 60.0
    for _ in range(80):
        b = 0.5 * (lo + hi)
        if (np.exp(2 * k * b) - 2 * k * b - 1) / (2 * k * k) < arl:
            lo = b
        else:
            hi = b
    return float(max(0.5 * (lo + hi) - 1.166, 0.1))


# ---------------------------------------------------------------------------------------------- events

def cusum(z: np.ndarray, k: float = 0.5, h: float = 5.0, zcap: float = np.inf) -> dict:
    """One-sided CUSUM with capped increments: g_t = max(0, g_{t-1} + min(z_t, zcap) - k), alarm when g_t >= h,
    then g is set back to 0. A NaN z leaves g unchanged. With zcap - k < h / 2 no alarm is possible from fewer than
    three windows: one extreme window is not an event. Returns g (T,) (the value before the reset at an alarm),
    alarms (rows) and onsets (the first row of the run that led to each alarm: the row after the last g = 0).
    Causal: g_t and the alarm at t use z[: t + 1] only."""
    z = np.asarray(z, float)
    g = np.zeros(len(z))
    alarms, onsets = [], []
    cur, start = 0.0, -1
    for t in range(len(z)):
        if np.isfinite(z[t]):
            new = cur + min(z[t], zcap) - k
            if new <= 0.0:
                cur, start = 0.0, -1
            else:
                if cur == 0.0:
                    start = t
                cur = new
        g[t] = cur
        if cur >= h:
            alarms.append(t)
            onsets.append(start)
            cur, start = 0.0, -1
    return {"g": g, "alarms": np.array(alarms, int), "onsets": np.array(onsets, int)}


def k_of_m(exceed: np.ndarray, k: int = 3, m: int = 5) -> np.ndarray:
    """Rows t at which at least k of the windows t - m + 1 .. t exceed and row t - 1 did not already qualify
    (the first row of each run of qualifying rows)."""
    e = np.asarray(exceed, float)
    c = np.convolve(e, np.ones(m), mode="full")[: len(e)]
    q = c >= k
    return np.flatnonzero(q & ~np.concatenate([[False], q[:-1]]))


def merge_onsets(onsets: np.ndarray, alarms: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Alarms whose onset lies fewer than `gap` rows after the onset of the event before are part of that event
    (kept: the first onset and its alarm)."""
    order = np.argsort(onsets, kind="stable")
    on, al = np.asarray(onsets)[order], np.asarray(alarms)[order]
    keep_on, keep_al = [], []
    for o, a in zip(on, al):
        if keep_on and o - keep_on[-1] < gap:
            continue
        keep_on.append(int(o))
        keep_al.append(int(a))
    return np.array(keep_on, int), np.array(keep_al, int)


# ---------------------------------------------------------------------------------------------- concentration of a path

def path_shares(steps: np.ndarray, qs=(0.01, 0.05, 0.10)) -> dict:
    """Share of the total length sum(steps) that falls in the largest ceil(q len) steps, for every q; and the
    largest step over the median step."""
    s = np.sort(np.asarray(steps, float))[::-1]
    tot = s.sum()
    out = {f"top{int(round(100 * q))}": float(s[: int(np.ceil(q * len(s)))].sum() / tot) for q in qs}
    out["max_over_median"] = float(s[0] / np.median(s))
    return out


def fisher_z(r: np.ndarray) -> np.ndarray:
    """Fisher z of the entries above the diagonal of correlation matrices (..., n, n) -> (..., n (n - 1) / 2)."""
    i, j = np.triu_indices(r.shape[-1], 1)
    return np.arctanh(np.clip(r[..., i, j], -0.999999, 0.999999))


def smooth_path(cov: np.ndarray, kind: str = "ewma", span: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Noise-reduced path of the daily matrices cov (D, n, n) and the day index of each of its points.
    kind "ewma": the exponentially weighted mean with half-life `span` days (the mean at day d includes day d; the
    first ceil(3 span) days are dropped); kind "block": the means over consecutive blocks of `span` days (day
    index: the first day of the block)."""
    cov = np.asarray(cov, float)
    if kind == "ewma":
        lam = 0.5 ** (1.0 / span)
        m = np.empty_like(cov)
        acc, wsum = np.zeros_like(cov[0]), 0.0
        for d in range(len(cov)):
            acc = lam * acc + cov[d]
            wsum = lam * wsum + 1.0
            m[d] = acc / wsum
        k = int(np.ceil(3 * span))
        return m[k:], np.arange(k, len(cov))
    if kind == "block":
        b = int(span)
        k = len(cov) // b
        return cov[: k * b].reshape(k, b, *cov.shape[1:]).mean(1), np.arange(k) * b
    raise ValueError(kind)


def path_steps(m: np.ndarray, metric: str = "corr_airm") -> np.ndarray:
    """Lengths of the steps between consecutive matrices of a path m (K, n, n).
    "corr_airm": affine-invariant distance between the correlation matrices; "corr_fz": Euclidean distance of
    their Fisher z; "var": Euclidean distance of the log variances centred over the assets; "level": absolute
    change of log det / n."""
    if metric == "corr_airm":
        r = to_corr(m)
        c = rb.whitened_logeig(r[:-1], r[1:])
        return np.sqrt((c * c).sum(-1))
    if metric == "corr_fz":
        z = fisher_z(to_corr(m))
        return np.sqrt(((z[1:] - z[:-1]) ** 2).sum(-1))
    if metric == "var":
        u = np.log(np.einsum("tii->ti", m))
        u = u - u.mean(1, keepdims=True)
        return np.sqrt(((u[1:] - u[:-1]) ** 2).sum(-1))
    if metric == "level":
        lev = np.linalg.slogdet(m)[1] / m.shape[-1]
        return np.abs(np.diff(lev))
    raise ValueError(metric)


def corr_path_steps(cov: np.ndarray, kind: str = "ewma", span: float = 3.0, metric: str = "airm") -> np.ndarray:
    """Steps of the noise-reduced correlation path of daily matrices (metric "airm" or "fz")."""
    return path_steps(smooth_path(cov, kind, span)[0], "corr_" + metric)


def kernel_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Two-sided Gaussian kernel mean of x along its first axis (weights renormalised at the ends)."""
    d = np.arange(len(x))
    w = np.exp(-0.5 * ((d[:, None] - d[None, :]) / sigma) ** 2)
    w /= w.sum(1, keepdims=True)
    return np.tensordot(w, x, axes=(1, 0))


def epoch_means(x: np.ndarray, cuts) -> np.ndarray:
    """x (D, ...) replaced by its mean within each of the epochs delimited by the day indices `cuts`."""
    out = np.empty_like(x)
    edges = [0] + [int(c) for c in cuts] + [len(x)]
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            out[a:b] = x[a:b].mean(0)
    return out


class Surrogate:
    """Paths with a given slow part and the noise of the data in another order. `truth_log` (D, n, n): the matrix
    logarithm of the slow part ("truth") of the daily matrices cov. The residual of day d is
    E_d = logm(T_d^-1/2 S_d T_d^-1/2). draw(perm) returns T_d^1/2 expm(E_perm(d)) T_d^1/2: the same slow part, the
    same collection of residuals (their sizes, tails, outlier days), no relation between a residual and its day."""

    def __init__(self, cov: np.ndarray, truth_log: np.ndarray):
        w, q = np.linalg.eigh(truth_log)
        self.r = (q * np.exp(0.5 * w)[:, None, :]) @ _t(q)
        ir = (q * np.exp(-0.5 * w)[:, None, :]) @ _t(q)
        x = ir @ cov @ ir
        lw, lq = np.linalg.eigh(0.5 * (x + _t(x)))
        self.e = (lq * np.log(np.maximum(lw, TINY))[:, None, :]) @ _t(lq)

    def draw(self, perm: np.ndarray) -> np.ndarray:
        w, q = np.linalg.eigh(self.e[perm])
        x = (q * np.exp(w)[:, None, :]) @ _t(q)
        s = self.r @ x @ self.r
        return 0.5 * (s + _t(s))


def block_permutation(d: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """A permutation of range(d) that keeps consecutive blocks of `block` days together (block 1: any order)."""
    if block <= 1:
        return rng.permutation(d)
    starts = np.arange(0, d, block)
    return np.concatenate([np.arange(s, min(s + block, d)) for s in rng.permutation(starts)])


# ---------------------------------------------------------------------------------------------- the oracle

def whiten(f: np.ndarray, s: np.ndarray) -> np.ndarray:
    """W = F^-1/2 S F^-1/2 (batched)."""
    w, q = np.linalg.eigh(f)
    ir = (q / np.sqrt(w)[..., None, :]) @ _t(q)
    x = ir @ s @ ir
    return 0.5 * (x + _t(x))


def stein_whitened(m: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Stein loss of the forecast F^1/2 M F^1/2 against S, from M and W = F^-1/2 S F^-1/2."""
    x = np.linalg.solve(m, w)
    return np.trace(x, axis1=-2, axis2=-1) - np.linalg.slogdet(x)[1] - w.shape[-1]


ORACLE_CS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, np.inf)
ORACLE_KINDS = ("arith", "log", "level")


def oracle_losses(f: np.ndarray, s: np.ndarray, onsets, horizon: int, cs=ORACLE_CS, kind: str = "arith") -> dict:
    """Per-window Stein loss of a forecaster that knows the time of every event, for each prior weight c.

    f, s (T, n, n): a reference forecast and the measurements; onsets: rows at which an event starts; horizon: the
    number of rows from the onset on which the oracle acts (cut at the next onset and at T). At row t = o + j,
    j >= 1, the oracle has the j measurements o .. t - 1 made since the onset, whitened by the reference forecast
    of their own row (W_u = F_u^-1/2 S_u F_u^-1/2, which removes what the reference already tracks, the time of
    day included), and forecasts F_t^1/2 M F_t^1/2 with weight w = j / (j + c) on the post-event measurements:

        kind "arith"   M = (1 - w) I + w mean(W_u)            (the mean that minimises the Stein loss)
             "log"     M = expm(w mean(logm W_u))             (the Frechet mean of commuting matrices, on the geodesic from I)
             "level"   M = ((1 - w) + w mean(tr W_u / n)) I   (only the scalar level is restarted)

    c = inf is the reference itself (w = 0), c = 0 uses the post-event measurements alone. At the onset row (j = 0)
    and outside the post-event rows the oracle is the reference. Nothing after t - 1 enters the forecast of t; the
    hindsight is in the onsets and in the choice of c afterwards.
    Returns ref (T,), loss (len(cs), T), mask (T,) (the post-event rows, onset rows included), episode (T,) (index
    of the episode of each post-event row, -1 elsewhere)."""
    if kind not in ORACLE_KINDS:
        raise ValueError(kind)
    T, n = s.shape[:2]
    w_all = whiten(f, s)
    eye = np.eye(n)
    ref = stein_whitened(np.broadcast_to(eye, w_all.shape), w_all)
    loss = np.broadcast_to(ref, (len(cs), T)).copy()
    mask = np.zeros(T, bool)
    episode = np.full(T, -1)
    on = sorted(int(o) for o in onsets if 0 <= int(o) < T)
    for i, o in enumerate(on):
        end = min(o + horizon, T, on[i + 1] if i + 1 < len(on) else T)
        mask[o:end] = True
        episode[o:end] = i
        if end - o < 2:
            continue
        W = w_all[o:end]
        j = np.arange(1, end - o)                                    # number of post-event measurements before row o + j
        if kind == "arith":
            K = np.cumsum(W[:-1], 0) / j[:, None, None]
        elif kind == "log":
            lw, lq = np.linalg.eigh(W[:-1])
            L = np.cumsum((lq * np.log(np.maximum(lw, TINY))[:, None, :]) @ _t(lq), 0) / j[:, None, None]
            ew, eq = np.linalg.eigh(L)
        else:
            g = np.cumsum(np.trace(W[:-1], axis1=-2, axis2=-1) / n) / j
        for ci, c in enumerate(cs):
            wt = np.zeros(len(j)) if not np.isfinite(c) else j / (j + c)
            if kind == "arith":
                M = (1.0 - wt)[:, None, None] * eye + wt[:, None, None] * K
            elif kind == "log":
                M = (eq * np.exp(wt[:, None] * ew)[:, None, :]) @ _t(eq)
            else:
                M = ((1.0 - wt) + wt * g)[:, None, None] * eye
            loss[ci, o + 1:end] = stein_whitened(M, W[1:])
    return {"ref": ref, "loss": loss, "mask": mask, "episode": episode}


# ---------------------------------------------------------------------------------------------- the detector

def wishart_stat_moments(n: int, m: float, reps: int = 4000, seed: int = 0) -> tuple[float, float, float, float]:
    """Mean and standard deviation of the level (mean log-eigenvalue) and of the shape norm (norm of the
    log-eigenvalues around their mean) of W / m, W Wishart(I_n, m): the pivotal distribution of the innovation of a
    filter whose state is the truth."""
    rng = np.random.default_rng(seed)
    m = int(round(m))
    x = rng.standard_normal((reps, m, n))
    ell = np.log(np.maximum(np.linalg.eigvalsh(_t(x) @ x / m), TINY))
    lev = ell.mean(1)
    sh = np.sqrt(((ell - lev[:, None]) ** 2).sum(1))
    return float(lev.mean()), float(lev.std()), float(sh.mean()), float(sh.std())


STREAMS = ("level_up", "level_down", "shape")


def detector_filter(z: np.ndarray, aL: float, aS: float, det: dict | None = None, *, slot: np.ndarray | None = None,
                    init: np.ndarray | None = None, gain_cap: float = 0.98) -> dict:
    """The level / shape geodesic filter of spdcov.robust (spectral_filter with p = 0 and no clipping) with gains
    that react to a CUSUM of its own innovations. With det = None it is that filter (tests/test_breaks.py).

    Step t: Sigma_t is the state before z[t]; ell_t = log-eigenvalues of Sigma_t^-1 z_t; level m_t = mean(ell_t),
    shape x_t = ell_t - m_t; the state moves along the geodesic towards z_t by aL on the level and aS on the shape.

    det (all statistics use z[: t + 1] only; an action at t changes the update that produces Sigma_{t+1}):
        calib   "ref": z = (statistic - mean) / sd with det["ref"] = (mean level, sd level, mean shape norm, sd shape
                norm) (the pivotal moments, or the moments of the fixed filter on the training rows);
                "rank": the normal score of the statistic within its last det["win"] values at the same time of day
                (at least det["min"]; as running_rank_z)
        k, h    allowance and threshold of the three one-sided CUSUMs: level up, level down, shape norm up
                (det["streams"] to use fewer). After an alarm all three start again from zero.
        action  "gain": both gains times det["mult"] (capped at gain_cap) for the update of the alarm row and the
                det["hold"] - 1 rows after it;
                "level": the same for the level gain only, on alarms of the two level streams only;
                "restart": Sigma_{t+1} = the point at det["rho"] (1 = all the way) of the geodesic from the updated
                state to the arithmetic mean of the j0 measurements of the CUSUM run that raised the alarm
                (z[onset .. t]); the rows after it use the gains max(a, 1 / (j0 + j)), the running-mean schedule,
                until it falls below the fitted gains.
    Returns ell (T, n), sigma (T, n, n), sigma_next, alarms [(row, stream, onset)], boost (T,) (rows whose update
    used changed gains), level (T,), shape (T,), zL, zS (T,)."""
    from scipy.special import ndtri
    z = np.asarray(z, float)
    T, n = z.shape[:2]
    s0 = np.eye(n) if init is None else np.asarray(init, float)
    w0, q0 = np.linalg.eigh(s0)
    B = (q0 / np.sqrt(w0)).T                                        # B Sigma B' = I
    A = q0 * np.sqrt(w0)                                            # Sigma = A A'
    ell_out, sigma = np.empty((T, n)), np.empty((T, n, n))
    level, shape = np.empty(T), np.empty(T)
    zL, zS = np.full(T, np.nan), np.full(T, np.nan)
    boost = np.zeros(T, bool)
    alarms = []
    if det is not None:
        calib, k, h = det["calib"], det.get("k", 0.5), det["h"]
        streams = tuple(det.get("streams", STREAMS))
        action = det["action"]
        if calib == "rank":
            win, mn = int(det.get("win", 60)), int(det.get("min", 20))
            slot = np.zeros(T, int) if slot is None else np.asarray(slot)
            hist = {}
        else:
            muL, sdL, muS, sdS = det["ref"]
        g = dict.fromkeys(STREAMS, 0.0)
        start = dict.fromkeys(STREAMS, -1)
        hold_until, sched = -1, None                                # gain boost; (j0, j) of the running-mean schedule
    for t in range(T):
        sigma[t] = A @ A.T
        W = B @ z[t] @ B.T
        lam, Q = np.linalg.eigh(0.5 * (W + W.T))
        ell = np.log(np.maximum(lam, TINY))
        ell_out[t] = ell
        m = ell.mean()
        x = ell - m
        level[t], shape[t] = m, np.sqrt((x * x).sum())
        aLt, aSt = aL, aS
        fired = None
        if det is not None:
            if calib == "rank":
                hl, hs = hist.setdefault(int(slot[t]), ([], []))
                if len(hl) >= mn:
                    a, b = np.asarray(hl[-win:]), np.asarray(hs[-win:])
                    zL[t] = ndtri(((a < m).sum() + 0.5 * (a == m).sum() + 0.5) / (len(a) + 1.0))
                    zS[t] = ndtri(((b < shape[t]).sum() + 0.5 * (b == shape[t]).sum() + 0.5) / (len(b) + 1.0))
                hl.append(m)
                hs.append(shape[t])
                if len(hl) > 2 * win:
                    del hl[:-win], hs[:-win]
            else:
                zL[t], zS[t] = (m - muL) / sdL, (shape[t] - muS) / sdS
            if np.isfinite(zL[t]):
                for name, v in (("level_up", zL[t]), ("level_down", -zL[t]), ("shape", zS[t])):
                    if name not in streams:
                        continue
                    new = g[name] + v - k
                    if new <= 0.0:
                        g[name], start[name] = 0.0, -1
                    else:
                        if g[name] == 0.0:
                            start[name] = t
                        g[name] = new
                    if fired is None and g[name] >= h:
                        fired = (name, start[name])
            if fired is not None:
                alarms.append((t, fired[0], fired[1]))
                for name in STREAMS:
                    g[name], start[name] = 0.0, -1
                if action in ("gain", "level"):
                    hold_until = t + int(det.get("hold", 1)) - 1
                    sched = None
            if action in ("gain", "level") and t <= hold_until:
                aLt = aL * det["mult"]
                aSt = aS * det["mult"] if action == "gain" else aS
                boost[t] = True
            elif action == "restart" and sched is not None and fired is None:
                j0, j = sched
                gg = 1.0 / (j0 + j)
                if gg > min(aL, aS):
                    aLt, aSt = max(aL, gg), max(aS, gg)
                    sched = (j0, j + 1)
                    boost[t] = True
                else:
                    sched = None
        aLt, aSt = min(max(aLt, 0.0), gain_cap), min(max(aSt, 0.0), gain_cap)
        logr = aLt * m + aSt * x
        B = (np.exp(-0.5 * logr)[:, None] * Q.T) @ B
        A = A @ (Q * np.exp(0.5 * logr)[None, :])
        if fired is not None and action == "restart":
            o = fired[1]
            K = z[o: t + 1].mean(0)
            rho = float(det.get("rho", 1.0))
            Wk = B @ K @ B.T                                        # K in the frame of the updated state
            lk, Qk = np.linalg.eigh(0.5 * (Wk + Wk.T))
            step = rho * np.log(np.maximum(lk, TINY))
            B = (np.exp(-0.5 * step)[:, None] * Qk.T) @ B
            A = A @ (Qk * np.exp(0.5 * step)[None, :])
            sched = (t - o + 1, 1)
            boost[t] = True
    return {"ell": ell_out, "sigma": sigma, "sigma_next": A @ A.T, "alarms": alarms, "boost": boost, "level": level, "shape": shape,
            "zL": zL, "zS": zS}


class DetectorModel:
    """A fitted rb.FilterModel (level / shape gains and the half-life of the Stein scale factor chosen on the
    training rows exactly as there) run through detector_filter: the fixed filter with det = None, the same filter
    with a detector otherwise. Nothing else changes: the gains, the scale factor and the alignment are those of the
    fixed filter. Interface of spdcov.riem_models (run it through riem_round2.Aligned).

    det["calib"]: "P" (pivotal moments for n and `m_eff`), "T" (moments of the fixed filter's statistics on the
    training rows after the burn-in) or "R" (running rank); det["h"] is the CUSUM threshold; the rest as in
    detector_filter."""

    def __init__(self, base: rb.FilterModel, det: dict | None = None, m_eff: float | None = None, tag: str = "fixed"):
        if base.caps != (np.inf,) or base.spec.get("p", 0.0) != 0.0 or base.rnoise is not None or base.init != "identity":
            raise ValueError("DetectorModel needs the plain level / shape filter")
        self.base, self.det, self.m_eff, self.tag = base, det, m_eff, tag

    def warm(self, ctx) -> int:
        return 1

    def fit(self, ctx, train: np.ndarray) -> dict:
        train = np.asarray(train)
        p = self.base.fit(ctx, train)
        return {"base": p, "train_end": int(train[-1]) + 1}

    def _det(self, ctx, params: dict) -> dict | None:
        if self.det is None:
            return None
        d = dict(self.det)
        mem = params["base"]["member"]
        if d["calib"] == "P":
            d.update(calib="ref", ref=ctx.get(("brk_piv", ctx.n, round(self.m_eff)), lambda: wishart_stat_moments(ctx.n, self.m_eff)))
        elif d["calib"] == "T":
            def build():
                end = params["train_end"]
                r = detector_filter(ctx.cov[:end], mem["aL"], mem["aS"], None)
                b = min(self.base.burn_days * ctx.per_day, end // 3)
                return (float(r["level"][b:].mean()), float(r["level"][b:].std()), float(r["shape"][b:].mean()), float(r["shape"][b:].std()))
            d.update(calib="ref", ref=ctx.get(("brk_train", self.base.key, params["base"]["g"], params["train_end"]), build, fold=True))
        elif d["calib"] == "R":
            d.update(calib="rank")
        else:
            raise ValueError(d["calib"])
        return d

    def run(self, ctx, params: dict, end: int) -> dict:
        def build():
            mem = params["base"]["member"]
            res = detector_filter(ctx.cov[:end], mem["aL"], mem["aS"], self._det(ctx, params), slot=ctx.slot[:end])
            rho = np.exp(res["ell"]).mean(-1)
            res["kappa"] = rb.online_mean(rho, params["base"]["hl"] * ctx.per_day) if self.base.kappa else np.ones(end)
            return res
        return ctx.get(("brk_run", self.tag, self.base.key, params["base"]["g"], params["base"]["hl"], params["train_end"], end), build, fold=True)

    def predict(self, ctx, params: dict, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        res = self.run(ctx, params, int(idx.max()) + 1)
        return res["kappa"][idx, None, None] * res["sigma"][idx]

    def describe(self, params: dict) -> dict:
        return self.base.describe(params["base"])

    def diagnostics(self, ctx, params: dict, idx: np.ndarray) -> dict:
        idx = np.asarray(idx)
        res = self.run(ctx, params, int(idx.max()) + 1)
        lo, hi = int(idx.min()), int(idx.max())
        al = [(int(t), name, int(o)) for t, name, o in res["alarms"] if lo <= t <= hi]
        return {"alarms": al, "boost_share": float(res["boost"][idx].mean()), "alarms_train": int(sum(t < lo for t, _, _ in res["alarms"]))}
