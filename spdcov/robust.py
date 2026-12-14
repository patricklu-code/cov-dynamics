"""Robust, congruence-equivariant filters on SPD(n) (round three, idea 1: `r3_rob_*`).

The filter
----------
State Sigma_t: the forecast of S_t from S_{<t}. It is kept as a whitening factor B_t with B_t Sigma_t B_t' = I.
The whitened measurement W_t = B_t S_t B_t' = Q diag(lam) Q' has the eigenvalues of Sigma_t^-1 S_t, which do not
change under S -> A S A', Sigma -> A Sigma A'. The update is a spectral function of W_t,

    Sigma_{t+1} = B_t^-1 Q diag(r(lam)) Q' B_t^-T,        i.e.   B_{t+1} = diag(r^-1/2) Q' B_t,

and does not depend on which whitening factor is used (B and O B, O orthogonal, give the same Sigma_{t+1}), so the
map (S_1..S_t) -> Sigma_{t+1} is equivariant: F(A S A') = A F(S) A'. One eigendecomposition per step, no inverse.

With ell = log lam (the eigenvalues of the whitened log-innovation Log_Sigma(S) in the metric at Sigma):

    psi      what the update is allowed to see of ell
             "none"  ell
             "clip"  the deviations e = ell - median(ell) are clipped to [-c s, c s] (one_sided: from above only);
                     s is a running scale of e, s^2 = exp(exponentially weighted mean of log mean_k e_k^2) over
                     the windows before t, so the threshold is in units of the typical size of an innovation
                     eigenvalue. The median (the level of the innovation) is never clipped: one extreme
                     generalised eigenvalue (one asset's spike) is cut, a move of the whole matrix is not.
             "norm"  the whole deviation is scaled by min(1, c s sqrt(n) / ||e||): the classical Huber weight
                     on the length of the innovation (a comparator: it shrinks every direction)
             "F"     lam -> (1 + c) lam / (1 + c lam): the weight of the scaled score of a matrix-F measurement
                     density (Opschoor, Janus, Lucas, van Dijk 2018), written as a spectral function; it saturates
                     at 1 + 1/c
             "t"     lam -> w lam with the scalar w = (1 + c n) / (1 + c sum lam): the weight of a Wishart scale
                     mixture (matrix-t type), a comparator that down-weights the whole matrix
    gains    level m = mean(ell~), shape x = ell~ - m; gain aL on the level and aS on the shape
    p        retraction. p = 0: log r = aL m + aS x (a geodesic step, Exp_Sigma(...)).
             p != 0, split: log r = aL m + log(1 + aS (exp(p x) - 1)) / p;
             p != 0, not split: r = (1 + aS (lam~^p - 1))^(1/p); p = 1 is the additive update
             Sigma + aS (S~ - Sigma), the retraction of the score-driven models (exactly the arithmetic EWMA
             when psi = "none").
             (p = 0 only) aE, tau: log r gains aE * sign(x) * max(|x| - tau s, 0): an extra gain on the part of a
             shape eigenvalue that lies beyond tau running scales, where sampling noise does not reach.
    memory   b, beta: the step is Exp_Sigma(gains . psi(V_t) + b gains . M_{t-1}), M the exponentially weighted
             memory (weight beta on the newest) of the earlier innovations psi(V_u), u < t, parallel-transported
             along the path of the state (the same memory as the adaptive gain below). The response of the state
             to one innovation is the gain at once and (1 + b) times the gain in the long run: with -1 < b < 0
             part of every step is taken back at rate beta (the innovations form of a level plus a transient
             component; in a chart, an ARIMA(1,1,2) forecast function instead of the ARIMA(0,1,1) of the plain
             filter). b = 0: the plain filter. The step is no longer diagonal in the eigenbasis of the
             innovation: one more eigendecomposition per step.
    adapt    "cos": the gains are multiplied by exp(h_t), h_t = clip(leak h_{t-1} + eta g_t, -hmax, hmax) with
             g_t the cosine, in the metric at Sigma_t, between the current whitened log-innovation and an
             exponentially weighted memory (weight beta on the newest) of the earlier ones, parallel-transported
             along the path of the state. In the factor coordinates that transport is the rotation V -> Q' V Q,
             and the innovation itself becomes diag(ell). Innovations of a filter with the right gain are
             uncorrelated; a positive g says the state is behind.
             "cusum": the same statistic, one-sided: h_t = min(hmax, max(0, leak h_{t-1} + eta (g_t - k0))).
    rnoise   relative measurement-noise variance of each window (1 = typical); a gain a becomes
             a / (a + (1 - a) rnoise^gam), the steady-state Kalman gain with that measurement variance.

The filter returns ell for every step: tr(Sigma_t^-1 S_t) = sum exp(ell), log det = sum ell, so the Stein loss of
kappa Sigma_t and the Stein scale factor are by-products.

Also here: the pivotal noise distribution of ell (simulation), the effective number of returns from half-sample
matrices, the online (robust) Stein scale factor, the model class used by the experiments (interface of
spdcov.riem_models, so that it can be wrapped by riem_round2.Aligned), and a mixture of a fast and a slow filter.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.signal import lfilter

__all__ = [
    "spectral_filter", "stein_from_ell", "rho_from_ell", "online_mean", "whitened_logeig", "wishart_null",
    "effective_m", "relative_noise", "FilterModel", "MixModel", "simulate_measurements", "spectral_mean",
    "bank_features", "combo_loss", "fit_combo", "combine", "BankModel", "RobustAligned", "spectral_dispersion",
]

TINY = 1e-300


def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


# ---------------------------------------------------------------------------------------------- the filter

def spectral_filter(z: np.ndarray, par: dict, *, p: float = 0.0, split: bool = True, psi: str = "clip",
                    one_sided: bool = False, scale_hl: float = 50.0, adapt: str | None = None, hmax: float = 1.6,
                    rnoise: np.ndarray | None = None, init: np.ndarray | None = None, states: bool = False,
                    gain_cap: float = 0.98, start: dict | None = None, clean: bool = False) -> dict:
    """Run the filter over z (T, n, n) for G parameter settings at once.

    par: arrays broadcastable to (G,). aL, aS (gains; without `split` and p != 0 only aS is used), c (threshold of
    psi; inf or 0 switches a psi off), aE, tau (edge gain), b, beta (memory), eta, leak, beta, k0 (adaptive gain),
    gam (exponent of rnoise).
    init: Sigma_0 (default z[0]; then ell[:, 0] = 0). Step t first measures z[t] against Sigma_t (ell[:, t] uses
    z[:t] and z[t]), then updates. Returns
        ell (G, T, n)   log-eigenvalues of Sigma_t^-1 z_t, ascending
        s (G, T)        running scale of the deviations used for the threshold at t (from windows before t)
        mult (G, T)     multiplier of the gains at t (adaptive gain; 1 otherwise)
        nclip (G, T)    number of eigenvalues changed by psi at t ("clip": outside the band)
        g (G, T)        the agreement statistic (adaptive gain; 0 otherwise)
        sigma (T, n, n) Sigma_t, only with states=True ((G, T, n, n) when G > 1); sigma_next: the state after z[T-1]
        cleaned (T, n, n) with clean=True (G = 1): the measurement with psi applied, z~_t = A_t Q diag(lam~) Q' A_t'
                        (equal to z_t wherever psi changes nothing): a congruence-equivariant winsorised series
        state           what is needed to continue the run (`start=`) from T on
    """
    z = np.asarray(z, float)
    T, n = z.shape[:2]
    P = {k: np.atleast_1d(np.asarray(v, float)) for k, v in par.items()}
    G = max(len(v) for v in P.values())

    def get(k, default):
        return np.broadcast_to(P[k] if k in P else np.array([default], float), (G,)).astype(float).copy()

    aS = get("aS", np.nan)
    aL = get("aL", np.nan)
    aL = np.where(np.isfinite(aL), aL, aS)
    c = get("c", np.inf)
    eta, leak, beta, k0, gam = get("eta", 0.0), get("leak", 1.0), get("beta", 1.0), get("k0", 0.0), get("gam", 0.0)
    aE, tau = get("aE", 0.0), get("tau", 2.5)
    edge = bool((aE != 0).any())
    bm = get("b", 0.0)
    mem = bool((bm != 0).any())
    if not np.isfinite(aS).all():
        raise ValueError("gain aS missing")
    if psi not in ("none", "clip", "norm", "F", "t"):
        raise ValueError(psi)
    if adapt not in (None, "cos", "cusum"):
        raise ValueError(adapt)
    states = states or clean
    if clean and G != 1:
        raise ValueError("clean=True needs one parameter setting")
    decay = 0.5 ** (1.0 / max(scale_hl, 1e-9))

    if start is None:
        s0 = z[0] if init is None else np.asarray(init, float)
        w0, q0 = np.linalg.eigh(s0)
        B = np.broadcast_to((q0 / np.sqrt(w0)).T, (G, n, n)).copy()         # B Sigma B' = I
        A = np.broadcast_to(q0 * np.sqrt(w0), (G, n, n)).copy() if states else None   # Sigma = A A'
        D = np.zeros((G, n, n)) if (adapt or mem) else None
        h = np.zeros(G)
        ls_num, ls_den = np.zeros(G), np.zeros(G)
    else:
        B, A, D, h = (None if v is None else v.copy() for v in (start["B"], start["A"], start["D"], start["h"]))
        ls_num, ls_den = start["ls_num"].copy(), start["ls_den"].copy()
        if states and A is None:
            A = np.linalg.inv(B)

    ell_out = np.empty((G, T, n))
    cleaned = np.empty((T, n, n)) if clean else None
    s_out = np.empty((G, T))
    mult_out = np.ones((G, T))
    nclip_out = np.zeros((G, T), dtype=np.int32)
    g_out = np.zeros((G, T))
    sigma = np.empty((G, T, n, n)) if states else None
    ii = np.arange(n)
    use_c = np.isfinite(c) & (c > 0)

    for t in range(T):
        if states:
            sigma[:, t] = A @ _t(A)
        W = B @ z[t] @ _t(B)
        lam, Q = np.linalg.eigh(0.5 * (W + _t(W)))
        ell = np.log(np.maximum(lam, TINY))
        ell_out[:, t] = ell
        med = np.median(ell, axis=1)
        e = ell - med[:, None]
        q = np.maximum((e * e).mean(1), TINY)
        s = np.where(ls_den > 0, np.exp(0.5 * ls_num / np.maximum(ls_den, TINY)), np.sqrt(q))
        s_out[:, t] = s
        # ---- what the update sees
        if psi == "clip":
            hi = np.where(use_c, c * s, np.inf)[:, None]
            lo = -np.inf if one_sided else -hi
            et = np.clip(e, lo, hi)
            nclip_out[:, t] = (et != e).sum(1)
            ellt = med[:, None] + et
        elif psi == "norm":
            w = np.where(use_c, np.minimum(1.0, c * s / np.sqrt(q)), 1.0)
            nclip_out[:, t] = (w < 1.0) * n
            ellt = med[:, None] + w[:, None] * e
        elif psi == "F":
            cc = np.where(use_c, c, 0.0)[:, None]
            ellt = ell + np.log1p(cc) - np.log1p(cc * np.exp(ell))
            nclip_out[:, t] = (ell - ellt > 0.25).sum(1)
        elif psi == "t":
            cc = np.where(use_c, c, 0.0)
            w = (1.0 + cc * n) / (1.0 + cc * np.exp(ell).sum(1))
            ellt = ell + np.log(w)[:, None]
            nclip_out[:, t] = (w < 0.8) * n
        else:
            ellt = ell
        if clean:                                       # the measurement as the update sees it, back in the data's frame
            AQ = A[0] @ Q[0]
            cleaned[t] = (AQ * np.exp(ellt[0])) @ AQ.T
        ok = q > 1e-12                                  # (the first step from init = z[0] has e = 0 up to rounding)
        ls_num = np.where(ok, decay * ls_num + np.log(q), ls_num)
        ls_den = np.where(ok, decay * ls_den + 1.0, ls_den)
        # ---- gains
        if adapt or mem:
            Dq = _t(Q) @ D @ Q                          # the memory in the frame in which the innovation is diag(ell)
            dg = np.einsum("gii->gi", Dq)
        if adapt:
            den = np.sqrt((ellt * ellt).sum(1) * (Dq * Dq).sum((1, 2)))
            g = np.where(den > 1e-10, (ellt * dg).sum(1) / np.maximum(den, TINY), 0.0)   # (no memory yet: 0)
            g_out[:, t] = g
            if adapt == "cos":
                h = np.clip(leak * h + eta * g, -hmax, hmax)
            else:
                h = np.minimum(hmax, np.maximum(0.0, leak * h + eta * (g - k0)))
            mult = np.exp(h)
            mult_out[:, t] = mult
            aLt, aSt = aL * mult, aS * mult
        else:
            aLt, aSt = aL, aS
        if rnoise is not None:
            rn = rnoise[t] ** gam
            aLt = aLt / (aLt + (1.0 - aLt) * rn)
            aSt = aSt / (aSt + (1.0 - aSt) * rn)
        aLt, aSt = np.clip(aLt, 0.0, gain_cap), np.clip(aSt, 0.0, gain_cap)
        # ---- retraction
        if p == 0.0:
            m = ellt.mean(1)
            x = ellt - m[:, None]
            logr = aLt[:, None] * m[:, None] + aSt[:, None] * x
            if edge:                                    # extra gain on the part of the shape beyond tau scales
                logr = logr + aE[:, None] * np.sign(x) * np.maximum(np.abs(x) - (tau * s)[:, None], 0.0)
        elif split:
            m = ellt.mean(1)
            logr = aLt[:, None] * m[:, None] + np.log1p(aSt[:, None] * np.expm1(p * (ellt - m[:, None]))) / p
        else:
            logr = np.log1p(aSt[:, None] * np.expm1(p * ellt)) / p
        if mem:                                         # step = diag(logr) + b (aS shape(M) + aL level(M))
            md = dg.mean(1)
            U = (bm * aSt)[:, None, None] * Dq
            U[:, ii, ii] += logr + (bm * (aLt - aSt) * md)[:, None]
            u, R = np.linalg.eigh(U)
            QR = Q @ R
            B = (np.exp(-0.5 * u)[:, :, None] * _t(QR)) @ B
            if states:
                A = A @ (QR * np.exp(0.5 * u)[:, None, :])
        else:
            B = (np.exp(-0.5 * logr)[:, :, None] * _t(Q)) @ B
            if states:
                A = A @ (Q * np.exp(0.5 * logr)[:, None, :])
        if adapt or mem:                                # the memory takes the new innovation and moves to Sigma_{t+1}
            D = (1.0 - beta)[:, None, None] * Dq
            D[:, ii, ii] += beta[:, None] * ellt
            if mem:
                D = _t(R) @ D @ R
    out = {"ell": ell_out, "s": s_out, "mult": mult_out, "nclip": nclip_out, "g": g_out,
           "state": {"B": B, "A": A, "D": D, "h": h, "ls_num": ls_num, "ls_den": ls_den}}
    if states:
        nxt = A @ _t(A)
        out["sigma"], out["sigma_next"] = (sigma[0], nxt[0]) if G == 1 else (sigma, nxt)
    if clean:
        out["cleaned"] = 0.5 * (cleaned + _t(cleaned))
    return out


def state_sigma(state: dict) -> np.ndarray:
    """Sigma (G, n, n) of a filter state: (B' B)^-1."""
    b = state["B"]
    return np.linalg.inv(_t(b) @ b)


# ---------------------------------------------------------------------------------------------- loss and scale

def stein_from_ell(ell: np.ndarray, kappa: np.ndarray | float = 1.0) -> np.ndarray:
    """Stein loss of kappa Sigma against S from the log-eigenvalues of Sigma^-1 S (last axis)."""
    n = ell.shape[-1]
    return np.exp(ell).sum(-1) / kappa - ell.sum(-1) + n * np.log(kappa) - n


def rho_from_ell(ell: np.ndarray, s: np.ndarray | None = None, cap: float = np.inf) -> np.ndarray:
    """rho = tr(Sigma^-1 S) / n = mean exp(ell). With a finite `cap` the eigenvalues are capped at
    exp(median(ell) + cap s): the part of a window that the clipped filter calls an outlier does not enter the
    scale factor either."""
    if not np.isfinite(cap):
        return np.exp(ell).mean(-1)
    lim = np.median(ell, axis=-1) + cap * s
    return np.exp(np.minimum(ell, lim[..., None])).mean(-1)


def online_mean(x: np.ndarray, half_life: float, x0: float = 1.0) -> np.ndarray:
    """out[..., t] = exponentially weighted mean of x[..., :t] (weights 0.5^((t-1-u)/half_life)); out[..., 0] = x0.
    Causal: out[t] does not use x[t]."""
    x = np.asarray(x, float)
    lam = 0.5 ** (1.0 / half_life)
    num = lfilter([1.0], [1.0, -lam], x, axis=-1)
    T = x.shape[-1]
    den = (1.0 - lam ** np.arange(1, T + 1)) / (1.0 - lam)
    out = np.empty_like(x)
    out[..., 0] = x0
    out[..., 1:] = (num / den)[..., :-1]
    return out


# ---------------------------------------------------------------------------------------------- noise calibration

def simulate_measurements(sigma: np.ndarray, m: int, rng: np.random.Generator, df: float | None = None,
                          return_normals: bool = False):
    """Realized covariances S_t = X_t' X_t / m of m returns with covariance sigma[t] (T, n, n) or (n, n) -> one.
    Gaussian returns, or multivariate Student t with `df` degrees of freedom scaled to covariance sigma."""
    sigma = np.asarray(sigma, float)
    single = sigma.ndim == 2
    sig = sigma[None] if single else sigma
    T, n = sig.shape[:2]
    g = rng.standard_normal((T, m, n))
    if df is not None:
        g = g * np.sqrt((df - 2.0) / rng.chisquare(df, (T, m, 1)))
    w, q = np.linalg.eigh(sig)
    root = (q * np.sqrt(w)[:, None, :]) @ _t(q)
    x = g @ root
    s = _t(x) @ x / m
    s = s[0] if single else s
    return (s, g) if return_normals else s


def whitened_logeig(sigma: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Ascending log-eigenvalues of sigma^-1 s (batched)."""
    w, q = np.linalg.eigh(sigma)
    b = _t(q) / np.sqrt(w)[..., :, None]
    lam = np.linalg.eigvalsh(b @ s @ _t(b))
    return np.log(np.maximum(lam, TINY))


def clip_stat(ell: np.ndarray) -> dict:
    """The statistics the "clip" psi looks at: e = ell - median, its rms, max e / rms and -min e / rms."""
    e = ell - np.median(ell, axis=-1, keepdims=True)
    rms = np.sqrt((e * e).mean(-1))
    return {"rms": rms, "up": e.max(-1) / rms, "down": -e.min(-1) / rms}


def wishart_null(n: int, m: int, reps: int = 4000, seed: int = 0, sigma: np.ndarray | None = None,
                 shrink: float = 0.0, halves: bool = False) -> dict:
    """Simulated distribution of ell for a measurement of m Gaussian returns against the truth (pivotal: it does
    not depend on the truth when shrink = 0; `sigma` is there to check that). halves=True: against an independent
    second measurement of m returns (the half-sample situation; pivotal as well).
    Returns the mean ordered ell, mean d2 = sum ell^2, the mean and median rms of e, quantiles of the two clip
    statistics, and the exceedance probabilities P(up > c), P(down > c) for c = 2, 2.5, 3, 4, 5, 6."""
    rng = np.random.default_rng(seed)
    sig = np.eye(n) if sigma is None else np.asarray(sigma, float)
    s = simulate_measurements(np.broadcast_to(sig, (reps, n, n)), m, rng)
    ref = simulate_measurements(np.broadcast_to(sig, (reps, n, n)), m, rng) if halves else np.broadcast_to(sig, (reps, n, n))
    if shrink:
        from spdcov.rcov import shrink_to_diagonal
        s = shrink_to_diagonal(s, shrink)
        ref = shrink_to_diagonal(ref, shrink) if halves else ref
    ell = whitened_logeig(ref, s)
    st = clip_stat(ell)
    cs = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
    return {"n": n, "m": m, "reps": reps, "ell_mean": ell.mean(0), "d2_mean": float((ell ** 2).sum(1).mean()),
            "rms_mean": float(st["rms"].mean()), "rms_median": float(np.median(st["rms"])),
            "up_q": {q: float(np.quantile(st["up"], q)) for q in (0.5, 0.99, 0.999)},
            "down_q": {q: float(np.quantile(st["down"], q)) for q in (0.5, 0.99, 0.999)},
            "p_up": {c: float((st["up"] > c).mean()) for c in cs}, "p_down": {c: float((st["down"] > c).mean()) for c in cs},
            "stein_mean": float(stein_from_ell(ell).mean())}


def effective_m(d2_halves: np.ndarray | float, n: int) -> np.ndarray | float:
    """Effective number of returns of the full window from the squared affine-invariant distance between its two
    half-sample matrices (each built from half of the returns and rescaled). To first order
    E d2(A, B) = 2 n (n + 1) / (m / 2), so m = 4 n (n + 1) / d2."""
    return 4.0 * n * (n + 1) / np.asarray(d2_halves, float)


def relative_noise(a: np.ndarray, b: np.ndarray, smooth: int = 0) -> np.ndarray:
    """Relative measurement-noise variance per window from the two half-sample matrices a, b (T, n, n):
    d2(a_t, b_t) divided by its median over the series. smooth > 1: the geometric mean with the `smooth - 1`
    windows before (a single d2 is itself noisy). Uses the returns of window t only (not of later windows)."""
    d2 = (whitened_logeig(a, b) ** 2).sum(-1)
    lr = np.log(np.maximum(d2, TINY))
    if smooth > 1:
        c = np.concatenate([[0.0], np.cumsum(lr)])
        t = np.arange(len(lr)) + 1
        lo = np.maximum(t - smooth, 0)
        lr = (c[t] - c[lo]) / (t - lo)
    return np.exp(lr - np.median(lr))


def spectral_mean(x: np.ndarray, c: float = np.inf, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Frechet mean with spectrally clipped residuals: the fixed point of M <- Exp_M(mean_i psi(Log_M x_i)), psi
    clipping the deviations of the whitened log-eigenvalues from their median at c times the median rms deviation
    of the sample (recomputed at every iteration). c = inf is the Frechet mean. Equivariant under congruence."""
    from spdcov import airm
    m = airm.frechet_mean(x)
    if not np.isfinite(c):
        return m
    step, best, stall = 1.0, np.inf, 0
    for _ in range(max_iter):
        w, q = np.linalg.eigh(m)
        r, ir = (q * np.sqrt(w)) @ q.T, (q / np.sqrt(w)) @ q.T
        lam, Q = np.linalg.eigh(airm.sym(ir @ x @ ir))
        ell = np.log(lam)
        med = np.median(ell, 1, keepdims=True)
        e = ell - med
        s = np.sqrt(np.median((e * e).mean(1)))
        et = med + np.clip(e, -c * s, c * s)
        g = ((Q * et[:, None, :]) @ _t(Q)).mean(0)
        nrm = np.sqrt((g * g).sum())
        if nrm < tol:
            return m
        if nrm < best:
            best, stall = nrm, 0
        else:
            stall += 1
            step = max(step * 0.5, 1.0 / 64)
            if stall >= 20 and best < 1e-6:
                return m
        m = airm.sym(r @ airm.expm(step * g) @ r)
    raise RuntimeError("spectral mean did not converge")


# ---------------------------------------------------------------------------------------------- model class

def _grid_arrays(grid: dict) -> tuple[dict, list[dict]]:
    """Product of the lists in `grid` -> (arrays by parameter, list of member dicts). The key "a" sets aL = aS."""
    keys = list(grid)
    members = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        d = {}
        for k, v in zip(keys, combo):
            if k == "a":
                d["aL"], d["aS"] = float(v), float(v)
            else:
                d[k] = float(v)
        members.append(d)
    names = sorted({k for d in members for k in d})
    return {k: np.array([d[k] for d in members]) for k in names}, members


def trimmed_mean(loss: np.ndarray, trim: float, weights: np.ndarray | None = None) -> np.ndarray:
    """(Weighted) mean over the windows (last axis) of loss (C, R) after dropping, for every candidate alike, the
    ceil(trim R) windows in which the median loss over the candidates is largest."""
    R = loss.shape[-1]
    w = np.ones(R) if weights is None else np.asarray(weights, float)
    if trim > 0:
        k = int(np.ceil(trim * R))
        ref = np.median(loss, axis=0)
        keep = np.sort(np.argsort(ref, kind="stable")[: R - k])
        loss, w = loss[:, keep], w[keep]
    return (loss * w).sum(-1) / w.sum()


class FilterModel:
    """A spectral filter with its parameters chosen by Stein loss, with the fit / predict interface of
    spdcov.riem_models (run it on an aligned series through riem_round2.Aligned).

    spec       keyword arguments of `spectral_filter` (p, split, psi, one_sided, adapt, hmax)
    grid       {parameter: values}; the product is the set of candidates ("a": one gain for level and shape)
    hl_days    half-lives (days) of the online Stein scale factor kappa_t, the exponentially weighted mean of
               rho_u = tr(Sigma_u^-1 S_u) / n over the windows u < t; chosen with the candidate
    caps       thresholds of the robust rho (see rho_from_ell); inf = the plain mean
    select     "val": mean Stein loss on the last val_days training days; "train": on all training rows after
               burn_days (the filter has no fitted coefficients, so every one of its training forecasts is
               one step ahead); "disc": the same with weights 0.5^(age / val_days)
    trim       share of the windows left out of the selection loss (those with the largest median loss over the
               candidates): a single extreme window otherwise decides the choice
    init       "identity" (the series is whitened at its training Frechet mean) or "first" (z[0])
    rnoise     (T,) relative noise variance per window, or None
    """

    def __init__(self, spec: dict | None = None, grid: dict | None = None, hl_days=(5, 10, 20, 40, 80), caps=(np.inf,),
                 select: str = "val", val_days: int = 40, trim: float = 0.0, burn_days: int = 22, init: str = "identity",
                 rnoise: np.ndarray | None = None, scale_hl_days: float = 10.0, kappa: bool = True):
        self.spec = dict(spec or {})
        self.grid = dict(grid or {"a": (0.1, 0.2, 0.4)})
        self.hl_days, self.caps = tuple(hl_days), tuple(caps)
        self.select, self.val_days, self.trim, self.burn_days = select, val_days, trim, burn_days
        self.init, self.rnoise, self.scale_hl_days, self.kappa = init, rnoise, scale_hl_days, kappa
        self.arrays, self.members = _grid_arrays(self.grid)
        self.key = repr((sorted(self.spec.items()), sorted((k, tuple(v)) for k, v in self.grid.items()), init, scale_hl_days,
                         None if rnoise is None else float(np.sum(rnoise))))

    def warm(self, ctx) -> int:
        return 1

    def _filter(self, ctx, end: int, par: dict, states: bool = False) -> dict:
        init = np.eye(ctx.n) if self.init == "identity" else None
        rn = None if self.rnoise is None else np.asarray(self.rnoise)[:end]
        return spectral_filter(ctx.cov[:end], par, init=init, scale_hl=self.scale_hl_days * ctx.per_day, rnoise=rn,
                               states=states, **self.spec)

    def _kappa(self, ell, s, per_day, hl, cap):
        if not self.kappa:
            return np.ones(ell.shape[:-1])
        return online_mean(rho_from_ell(ell, s, cap), hl * per_day)

    def rows(self, ctx, train: np.ndarray) -> np.ndarray:
        train = np.asarray(train)
        if self.select == "val":
            nv = min(self.val_days * ctx.per_day, len(train) // 3)
            return train[-nv:]
        return train[train >= min(self.burn_days * ctx.per_day, len(train) // 3)]

    def weights(self, ctx, rows: np.ndarray) -> np.ndarray | None:
        """select "disc": the training rows weighted by 0.5^(age / (val_days days))."""
        if self.select != "disc":
            return None
        age = (rows[-1] - rows) / (self.val_days * ctx.per_day)
        return 0.5 ** age

    def fit(self, ctx, train: np.ndarray) -> dict:
        train = np.asarray(train)
        end = int(train[-1]) + 1
        res = ctx.get(("rob_grid", self.key, end), lambda: self._filter(ctx, end, self.arrays), fold=True)
        rows = self.rows(ctx, train)
        G = len(self.members)
        combos = [(hl, cap) for hl in (self.hl_days if self.kappa else self.hl_days[:1]) for cap in self.caps]
        loss = np.empty((len(combos), G, len(rows)))
        for j, (hl, cap) in enumerate(combos):
            k = self._kappa(res["ell"], res["s"], ctx.per_day, hl, cap)
            loss[j] = stein_from_ell(res["ell"][:, rows], k[:, rows])
        table = trimmed_mean(loss.reshape(len(combos) * G, len(rows)), self.trim, self.weights(ctx, rows)).reshape(len(combos), G)
        j, g = np.unravel_index(int(np.argmin(table)), table.shape)
        return {"member": self.members[g], "g": int(g), "hl": combos[j][0], "cap": combos[j][1], "val_loss": float(table[j, g]),
                "val_by_member": table.min(0), "n_rows": len(rows), "end": end}

    def run_member(self, ctx, params: dict, end: int) -> dict:
        def build():
            par = {k: np.array([v]) for k, v in params["member"].items()}
            res = self._filter(ctx, end, par, states=True)
            res["kappa"] = self._kappa(res["ell"], res["s"], ctx.per_day, params["hl"], params["cap"])[0]
            return res
        return ctx.get(("rob_member", self.key, params["g"], params["hl"], params["cap"], end), build, fold=True)

    def predict(self, ctx, params: dict, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        res = self.run_member(ctx, params, int(idx.max()) + 1)
        return res["kappa"][idx, None, None] * res["sigma"][idx]

    def describe(self, params: dict) -> dict:
        return {"member": params["member"], "kappa_half_life_days": params["hl"], "kappa_cap": params["cap"],
                "selection_loss": params["val_loss"], "selection_rows": params["n_rows"],
                "selection_by_member": np.asarray(params["val_by_member"]).round(5).tolist()}

    def diagnostics(self, ctx, params: dict, idx: np.ndarray) -> dict:
        idx = np.asarray(idx)
        res = self.run_member(ctx, params, int(idx.max()) + 1)
        return {"clipped_windows_test": int((res["nclip"][0, idx] > 0).sum()), "clipped_eigs_test": int(res["nclip"][0, idx].sum()),
                "gain_mult_mean_test": float(res["mult"][0, idx].mean()), "gain_mult_max_test": float(res["mult"][0, idx].max()),
                "kappa_mean_test": float(res["kappa"][idx].mean()), "rho_mean_test": float(np.exp(res["ell"][0, idx]).mean())}


class MixModel:
    """Two filters, a slow and a fast one (FilterModel objects with one candidate each, or with grids: each is
    then chosen on its own first), mixed along the geodesic between their states:

        Sigma_t = Sigma_slow #_w Sigma_fast,   w_t = w0 fixed ("fixed"), or
        w_t = 1 / (1 + exp(-tau (d_t - bias)))  ("switch"), d_t the exponentially weighted mean (half-life hl_sw
        windows) over u < t of (Stein loss of slow - Stein loss of fast) / n: the weight moves to the fast
        filter when it has been forecasting better (the invariant Stein loss decides, so the mixture is
        equivariant).

    The candidates (w0 or (tau, bias)), the half-life and the scale factor are chosen by Stein loss like the
    parameters of FilterModel."""

    def __init__(self, slow: FilterModel, fast: FilterModel, mode: str = "fixed", w0=(0.0, 0.25, 0.5, 0.75, 1.0),
                 taus=(2.0, 5.0, 10.0), biases=(0.0, 0.05), hl_sw_days=(2.0,), hl_days=(5, 10, 20, 40, 80), select: str = "val",
                 val_days: int = 40, trim: float = 0.0, burn_days: int = 22):
        self.slow, self.fast, self.mode = slow, fast, mode
        self.w0, self.taus, self.biases, self.hl_sw_days = tuple(w0), tuple(taus), tuple(biases), tuple(hl_sw_days)
        self.hl_days, self.select, self.val_days, self.trim, self.burn_days = tuple(hl_days), select, val_days, trim, burn_days

    def warm(self, ctx) -> int:
        return 1

    def _cands(self):
        if self.mode == "fixed":
            return [{"w0": w} for w in self.w0]
        return [{"tau": a, "bias": b, "hl_sw": h} for a in self.taus for b in self.biases for h in self.hl_sw_days]

    def _weights(self, ctx, cand, ls, lf):
        n = ctx.n
        if self.mode == "fixed":
            return np.full(len(ls), cand["w0"])
        d = online_mean((ls - lf) / n, cand["hl_sw"] * ctx.per_day, x0=0.0)
        return 1.0 / (1.0 + np.exp(np.clip(-cand["tau"] * (d - cand["bias"]) * n, -50.0, 50.0)))

    def _mix(self, ctx, ps, pf, end, cands):
        """ell (C, end, n) of the mixtures against the series, and the mixed states (C, end, n, n)."""
        rs, rf = self.slow.run_member(ctx, ps, end), self.fast.run_member(ctx, pf, end)
        ss, sf = rs["sigma"], rf["sigma"]
        ls, lf = stein_from_ell(rs["ell"][0]), stein_from_ell(rf["ell"][0])
        w, q = np.linalg.eigh(ss)
        r, ir = (q * np.sqrt(w)[:, None, :]) @ _t(q), (q / np.sqrt(w)[:, None, :]) @ _t(q)
        lam, Q = np.linalg.eigh(0.5 * (ir @ sf @ ir + _t(ir @ sf @ ir)))
        RQ = r @ Q
        out_s, out_ell = [], []
        for cand in cands:
            wt = self._weights(ctx, cand, ls, lf)
            sig = (RQ * (lam ** wt[:, None])[:, None, :]) @ _t(RQ)
            out_s.append(sig)
            out_ell.append(whitened_logeig(sig, ctx.cov[:end]))
        return np.stack(out_ell), np.stack(out_s)

    def fit(self, ctx, train: np.ndarray) -> dict:
        train = np.asarray(train)
        end = int(train[-1]) + 1
        ps, pf = self.slow.fit(ctx, train), self.fast.fit(ctx, train)
        cands = self._cands()
        ell, _ = self._mix(ctx, ps, pf, end, cands)
        helper = FilterModel(select=self.select, val_days=self.val_days, burn_days=self.burn_days)
        rows = helper.rows(ctx, train)
        rho = np.exp(ell).mean(-1)
        loss = np.stack([stein_from_ell(ell[:, rows], online_mean(rho, hl * ctx.per_day)[:, rows]) for hl in self.hl_days])
        table = trimmed_mean(loss.reshape(-1, len(rows)), self.trim).reshape(len(self.hl_days), len(cands))
        j, g = np.unravel_index(int(np.argmin(table)), table.shape)
        return {"slow": ps, "fast": pf, "cand": cands[g], "hl": self.hl_days[j], "val_loss": float(table[j, g]), "end": end}

    def predict(self, ctx, params: dict, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        end = int(idx.max()) + 1
        ell, sig = self._mix(ctx, params["slow"], params["fast"], end, [params["cand"]])
        kappa = online_mean(np.exp(ell[0]).mean(-1), params["hl"] * ctx.per_day)
        return kappa[idx, None, None] * sig[0][idx]

    def describe(self, params: dict) -> dict:
        return {"slow": self.slow.describe(params["slow"]), "fast": self.fast.describe(params["fast"]), "mix": params["cand"],
                "kappa_half_life_days": params["hl"], "selection_loss": params["val_loss"]}

    def diagnostics(self, ctx, params: dict, idx: np.ndarray) -> dict:
        return {}


# ---------------------------------------------------------------------------------------------- a bank of rates

def _sym_roots(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, q = np.linalg.eigh(m)
    return (q * np.sqrt(w)[..., None, :]) @ _t(q), (q / np.sqrt(w)[..., None, :]) @ _t(q)


def _logm_spd(m: np.ndarray) -> np.ndarray:
    w, q = np.linalg.eigh(0.5 * (m + _t(m)))
    return (q * np.log(np.maximum(w, TINY))[..., None, :]) @ _t(q)


def bank_features(z: np.ndarray, rates, *, c: float = np.inf, ref: dict | None = None, scale_hl: float = 50.0,
                  init: np.ndarray | None = None, identity: bool = False, one_sided: bool = False,
                  c_target: float | None = None, p: float = 0.0, agree: dict | None = None, signals=()) -> dict:
    """The states of a bank of geodesic filters with the gains `rates` (descending; a rate of 1 is the last
    measurement itself), all driven by the same cleaned measurement, and their coordinates around the slowest.

    1. Reference filter (level / shape gains `ref`, spectral clip at c running scales): its innovation decides what
       is cut, z~_t = the measurement as its update sees it (z~ = z where nothing is clipped; c = inf: z~ = z).
    2. Sigma^(j)_{t+1} = Sigma^(j)_t #_{a_j} z~_t for every rate a_j < 1; for a_j = 1, Sigma_{t+1} = z~_t.
       (p = 1: the arithmetic update (1 - a_j) Sigma^(j)_t + a_j z~_t instead of the geodesic one; p = 0.5: the
       power mean in between. All three are equivariant.)
    3. Base R_t R_t = the slowest state. X_j[t] = trace-free part of log(R_t^-1 Sigma^(j)_t R_t^-1), tau_j[t] =
       its trace / n (identity=True adds the coordinates of the identity, the centre of an aligned series, as a
       last regressor), W[t] = R_t^-1 z_t R_t^-1 (the raw measurement) and Wc[t] the same for the measurement
       clipped at c_target (default c) by the reference filter run on the raw series: a target for a robust fit.
    4. Interactions (weights that move with a signal known before the window): for every (j, sig) in `signals`,
       sig (T,) with sig[t] a function of the past of t, the regressors sig[t] X_j[t] and sig[t] tau_j[t] are
       appended. `agree = {"beta": b, "hl": h, "on": (j, ...)}` builds such a signal from the reference filter:
       g_u = cosine, in the metric at the reference state, between the innovation at u and the transported
       memory (weight b on the newest) of the earlier ones; sig[t] = exponentially weighted mean (half-life h
       windows) of g_u, u < t. Positive when recent innovations point the same way (the state is behind).
    Everything at index t is a function of z[:t], except W[t] and Wc[t], which also use z[t] (the target).
    Each piece is equivariant: under z -> A z A' the states become A Sigma A' and the spectra of X, tau, W in the
    base frame are unchanged (the frame turns by an orthogonal matrix).
    Returns X (J, T, n, n), tau (J, T), W, Wc (T, n, n), R (T, n, n), ell_ref (T, n), s (T,), nclip (T,), cleaned."""
    z = np.asarray(z, float)
    T, n = z.shape[:2]
    rates = np.asarray(rates, float)
    if (np.diff(rates) >= 0).any() or rates[-1] >= 1 or rates[-1] <= 0:
        raise ValueError("rates must be descending, the last one in (0, 1)")
    ref = {"aL": 0.5, "aS": 0.15} if ref is None else ref
    s0 = z[0] if init is None else np.asarray(init, float)
    rpar = {"aL": [ref["aL"]], "aS": [ref["aS"]], "c": [c]}
    if agree:
        rpar.update(eta=[0.0], beta=[agree.get("beta", 0.3)])
    r = spectral_filter(z, rpar, p=0.0, psi="clip", one_sided=one_sided, scale_hl=scale_hl, init=s0, clean=bool(np.isfinite(c)),
                        adapt="cos" if agree else None)
    zc = r["cleaned"] if np.isfinite(c) else z
    signals = list(signals)
    if agree:
        h = online_mean(r["g"][0], agree.get("hl", 3.0), x0=0.0)
        signals += [(j, h) for j in agree.get("on", (0,))]
    slow = rates[rates < 1]
    sig = spectral_filter(zc, {"aL": slow, "aS": slow}, p=p, split=False, psi="none", init=s0, states=True, gain_cap=1.0)["sigma"]
    sig = sig[None] if len(slow) == 1 else sig
    if rates[0] >= 1:
        last = np.concatenate([s0[None], zc[:-1]])
        sig = np.concatenate([last[None], sig])
    R, iR = _sym_roots(sig[-1])
    J = len(sig) - 1 + int(identity)
    X = np.empty((J + len(signals), T, n, n))
    tau = np.empty((J + len(signals), T))
    eye = np.eye(n)
    for j in range(J):
        v = _logm_spd(iR @ sig[j] @ iR) if j < len(sig) - 1 else _logm_spd(iR @ iR)
        tau[j] = np.einsum("tii->t", v) / n
        X[j] = v - tau[j][:, None, None] * eye
    for i, (j, sg) in enumerate(signals):
        sg = np.asarray(sg, float)[:T]
        X[J + i] = sg[:, None, None] * X[j]
        tau[J + i] = sg * tau[j]
    W = iR @ z @ iR
    ct = c if c_target is None else c_target
    if ct == c:
        zt, ntarget = zc, r["nclip"][0]
    elif np.isfinite(ct):
        rt = spectral_filter(z, {"aL": [ref["aL"]], "aS": [ref["aS"]], "c": [ct]}, p=0.0, psi="clip", one_sided=one_sided,
                             scale_hl=scale_hl, init=s0, clean=True)
        zt, ntarget = rt["cleaned"], rt["nclip"][0]
    else:
        zt, ntarget = z, np.zeros(T, dtype=np.int32)
    Wc = iR @ zt @ iR if zt is not z else W
    return {"X": X, "tau": tau, "W": 0.5 * (W + _t(W)), "Wc": 0.5 * (Wc + _t(Wc)), "R": R, "ell_ref": r["ell"][0], "s": r["s"][0],
            "nclip": r["nclip"][0], "nclip_target": ntarget, "cleaned": zc, "g": r["g"][0], "signals": [sg for _, sg in signals],
            "z": z, "zt": zt}


def clipped_series(z: np.ndarray, c: float, *, ref: dict | None = None, scale_hl: float = 50.0, init: np.ndarray | None = None,
                   one_sided: bool = False) -> np.ndarray:
    """The measurements as the reference filter clipped at c running scales sees them (the series `zt` of
    bank_features with c = inf and c_target = c, without building the bank). c = inf: z itself."""
    z = np.asarray(z, float)
    if not np.isfinite(c):
        return z
    ref = {"aL": 0.5, "aS": 0.15} if ref is None else ref
    s0 = z[0] if init is None else np.asarray(init, float)
    return spectral_filter(z, {"aL": [ref["aL"]], "aS": [ref["aS"]], "c": [c]}, p=0.0, psi="clip", one_sided=one_sided,
                           scale_hl=scale_hl, init=s0, clean=True)["cleaned"]


def _expand(w: np.ndarray, J: int, split: bool) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(w, float)
    return (w[:J], w[J:]) if split else (w, w)


def combo_loss(w: np.ndarray, X: np.ndarray, tau: np.ndarray, W: np.ndarray, omega: np.ndarray | None = None,
               split: bool = True, grad: bool = True, l2: float = 0.0, w_ref: np.ndarray | None = None):
    """Stein loss, concentrated over a constant scale factor, of the forecasts F_t = R_t expm(U_t) R_t,
    U_t = sum_j wS_j X_j[t] + (sum_j wL_j tau_j[t]) I, against the measurements (W in the base frame):

        L(w) = n log(sum_t omega_t rho_t) + n sum_t omega_t lev_t,  rho_t = tr(expm(-U_t) W_t) / n,  lev_t = sum_j wL_j tau_j[t]

    (the mean Stein loss of kappa F with the best constant kappa, up to a constant that does not depend on w).
    omega: row weights summing to one (default equal). split=False: one weight per regressor (wL = wS).
    l2: ridge penalty l2 * |w - w_ref|^2. Returns L, or (L, gradient) from the derivative of the matrix exponential
    (Daleckii-Krein)."""
    J, T, n = X.shape[0], X.shape[1], X.shape[-1]
    wS, wL = _expand(w, J, split)
    om = np.full(T, 1.0 / T) if omega is None else omega
    U = np.einsum("j,jtab->tab", wS, X)
    u, P = np.linalg.eigh(U)
    Wt = _t(P) @ W @ P
    eu = np.exp(-u)
    lev = wL @ tau
    el = np.exp(-lev)
    rho = el * np.einsum("ta,taa->t", eu, Wt) / n
    rbar = om @ rho
    pen = 0.0
    if l2:
        d = np.asarray(w, float) - (0.0 if w_ref is None else w_ref)
        pen = l2 * float(d @ d)
    L = n * np.log(rbar) + n * (om @ lev) + pen
    if not grad:
        return float(L)
    du = u[:, :, None] - u[:, None, :]
    de = eu[:, :, None] - eu[:, None, :]
    close = np.abs(du) < 1e-9
    phi = np.where(close, -0.5 * (eu[:, :, None] + eu[:, None, :]), de / np.where(close, 1.0, du))
    Gm = P @ (phi * Wt) @ _t(P)
    gS = np.einsum("t,tab,jtab->j", om * el / n, Gm, X) * n / rbar
    gL = n * (-(tau * (om * rho)).sum(1) / rbar + tau @ om)
    g = np.concatenate([gS, gL]) if split else gS + gL
    if l2:
        g = g + 2.0 * l2 * d
    return float(L), g


def fit_combo(X: np.ndarray, tau: np.ndarray, W: np.ndarray, omega: np.ndarray | None = None, split: bool = True,
              w0: np.ndarray | None = None, l2: float = 0.0, max_iter: int = 200) -> dict:
    """Weights minimising combo_loss (L-BFGS-B, exact gradient). Start: equal weights 1 / (J + 1) (the slowest state,
    the base, has the rest), or w0. Deterministic."""
    from scipy.optimize import minimize
    J = X.shape[0]
    start = np.full(J * (2 if split else 1), 1.0 / (J + 1)) if w0 is None else np.asarray(w0, float)
    ref = start.copy() if l2 else None
    res = minimize(combo_loss, start, args=(X, tau, W, omega, split, True, l2, ref), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "ftol": 1e-9, "gtol": 1e-6})
    return {"w": res.x, "loss": float(res.fun), "iterations": int(res.nit), "ok": bool(res.success)}


def fit_combo_ls(X: np.ndarray, tau: np.ndarray, W: np.ndarray, omega: np.ndarray | None = None, split: bool = True,
                 l2: float = 0.0) -> dict:
    """Weights by least squares in the tangent space at the base (the affine-invariant norm there):
    minimise sum_t omega_t |log(W_t) - U_t|^2. Closed form; the log makes it insensitive to a spike in W."""
    J, T, n = X.shape[0], X.shape[1], X.shape[-1]
    om = np.full(T, 1.0 / T) if omega is None else omega
    Y = _logm_spd(W)
    ty = np.einsum("tii->t", Y) / n
    AS = np.einsum("t,jtab,ktab->jk", om, X, X)
    bS = np.einsum("t,jtab,tab->j", om, X, Y)                  # X is trace-free: the level of Y drops out
    AL = n * (tau * om) @ tau.T
    bL = n * (tau * om) @ ty
    ridge = l2 * np.eye(J)
    solve = lambda a, b: np.linalg.lstsq(a, b, rcond=1e-10)[0]      # a regressor that is identically zero gets weight 0
    if split:
        w = np.concatenate([solve(AS + ridge, bS), solve(AL + ridge, bL)])
    else:
        w = solve(AS + AL + ridge, bS + bL)
    return {"w": w, "loss": float("nan"), "iterations": 0, "ok": True}


def combine(w: np.ndarray, X: np.ndarray, tau: np.ndarray, R: np.ndarray, split: bool = True) -> np.ndarray:
    """F_t = R_t expm(sum_j wS_j X_j[t] + sum_j wL_j tau_j[t] I) R_t."""
    wS, wL = _expand(w, X.shape[0], split)
    u, P = np.linalg.eigh(np.einsum("j,jtab->tab", wS, X))
    RP = R @ P
    f = (RP * np.exp(u + (wL @ tau)[:, None])[:, None, :]) @ _t(RP)
    return 0.5 * (f + _t(f))


def combo_ell(w: np.ndarray, X: np.ndarray, tau: np.ndarray, W: np.ndarray, split: bool = True) -> np.ndarray:
    """Ascending log-eigenvalues of F_t^-1 z_t for the combination w (from the base-frame quantities only)."""
    wS, wL = _expand(w, X.shape[0], split)
    u, P = np.linalg.eigh(np.einsum("j,jtab->tab", wS, X))
    h = np.exp(-0.5 * u)[:, :, None] * _t(P)
    lam = np.linalg.eigvalsh(h @ W @ _t(h))
    return np.log(np.maximum(lam, TINY)) - (wL @ tau)[:, None]


def online_mean0(x: np.ndarray, half_life: float, x0: np.ndarray, prior: float = 0.0) -> np.ndarray:
    """online_mean along the first axis: out[t] = (prior x0 + sum_u w_u x[u]) / (prior + sum_u w_u) over u < t,
    w_u = 0.5^((t-1-u)/half_life) (half_life = inf: all weights one); out[0] = x0."""
    T = x.shape[0]
    if T == 0:
        return x.copy()
    if np.isfinite(half_life):
        lam = 0.5 ** (1.0 / half_life)
        num = lfilter([1.0], [1.0, -lam], x, axis=0)
        den = (1.0 - lam ** np.arange(1, T + 1)) / (1.0 - lam)
    else:
        num = np.cumsum(x, axis=0)
        den = np.arange(1, T + 1, dtype=float)
    shape = (-1,) + (1,) * (x.ndim - 1)
    out = np.empty_like(x)
    out[0] = x0
    out[1:] = (prior * x0 + num[:-1]) / (prior + den[:-1]).reshape(shape)
    return out


def shape_factor(f: np.ndarray, z: np.ndarray, half_life: float, slot: np.ndarray | None = None, prior: float = 0.0,
                 normalise: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Stein scale factor as a matrix. With F_u^(1/2) the symmetric root of the forecast, the whitened
    measurement N_u = F_u^(-1/2) z_u F_u^(-1/2) has mean I when F is the conditional mean of z. K_t = exponentially
    weighted mean of N_u over u < t (with `prior` pseudo-observations of I), divided, with `normalise`, by
    tr(K_t) / n (its level is then the scalar factor's job): the forecast's multiplicative bias, direction by
    direction. With `slot` (T,): the mean runs over the earlier windows of the same slot only (half_life then
    counts those windows, i.e. days): the bias by time of day, e.g. a window in which one asset has a scheduled
    announcement on some days, where the mean of the measurement is far above its geometric centre.
    Returns (K, F^(1/2), N). Corrected forecast: F^(1/2) ((1 - theta) I + theta K) F^(1/2). In coordinates that turn
    by a fixed orthogonal matrix (an aligned series under a congruence of the data) K turns with them: the
    correction is equivariant."""
    r, ir = _sym_roots(f)
    N = ir @ z @ ir
    N = 0.5 * (N + _t(N))
    n = f.shape[-1]
    eye = np.eye(n)
    if slot is None:
        K = online_mean0(N, half_life, eye, prior)
    else:
        K = np.empty_like(N)
        for j in np.unique(slot):
            m = np.flatnonzero(slot == j)
            K[m] = online_mean0(N[m], half_life, eye, prior)
    if normalise:
        K = K / (np.einsum("tii->t", K) / n)[:, None, None]
    return K, r, N


def leader_factor(f: np.ndarray, zs: list, z_raw: np.ndarray, half_life: float, slot: np.ndarray | None = None,
                  prior: float = 0.0, normalise: bool = False, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Several matrix scale factors K^(i) (shape_factor of the same forecast with the measurement series zs[i],
    e.g. clipped at different thresholds, the most clipped first) and, for every window, the one that would have
    forecast the raw measurements of the earlier windows (of the same slot, with `slot`) best: the past Stein losses
    of F^(1/2) K^(i) F^(1/2) against z_raw, exponentially weighted with the same half-life, decide. A factor
    learned from unclipped measurements is used where the large values have recurred (it then had the lower
    loss) and not where they were single events (it then over-forecast the windows that followed). Candidate
    i > 0 replaces candidate 0 only when its mean past loss is lower by more than `margin`.
    Causal, and equivariant like shape_factor (the losses are invariant). Returns (K, F^(1/2), choice (T,))."""
    r, ir = _sym_roots(f)
    Nr = ir @ z_raw @ ir
    Nr = 0.5 * (Nr + _t(Nr))
    T = len(f)
    groups = [np.arange(T)] if slot is None else [np.flatnonzero(slot == j) for j in np.unique(slot)]
    Ks, L = [], np.empty((len(zs), T))
    for i, z in enumerate(zs):
        K = shape_factor(f, z, half_life, slot, prior, normalise)[0]
        loss = stein_from_ell(whitened_logeig(K, Nr))
        for m in groups:
            L[i, m] = online_mean0(loss[m], half_life, np.zeros(()), 0.0)
        Ks.append(K)
    L[1:] += margin + 1e-9 * (1.0 + np.abs(L[0]))     # ties (no difference yet between the series) go to the first
    choice = np.argmin(L, axis=0)
    K = np.stack(Ks)[choice, np.arange(T)]
    return K, r, choice


class BankModel:
    """Forecast = a combination, in the tangent space at the slowest state, of the states of a bank of geodesic
    filters with fixed gains, all fed with the spectrally clipped measurement (see bank_features), times an online
    Stein scale factor. Interface of spdcov.riem_models (run on an aligned series through riem_round2.Aligned).

    rates      gains of the bank, descending (1 = the last cleaned measurement)
    c          clip thresholds (in running scales of the reference filter's innovation); several: chosen per fold
    split      separate weights for the level (trace) and the shape (trace-free part) of each state's coordinates
    identity   add the centre of the aligned series as a state (reversion to the mean)
    disc_days  half-lives (days) of the row weights of the fit (inf: all rows equal); several: chosen per fold
    target     "raw": the fit scores against the measurements; "clean": against the measurements clipped at
               c_fit running scales by the reference filter (a few extreme windows then cannot decide the weights:
               the Stein loss is linear in the measurement); "ls": least squares in the tangent space at the base
               instead of the Stein loss (a comparator)
    c_fit      thresholds for target "clean"; several: chosen per fold
    p          retraction of the states of the bank (0 geodesic, 1 arithmetic)
    caps, bias_days   the scale factor: see _kappa
    agree      interaction of chosen states with the agreement of recent innovations (see bank_features)
    precision  interaction of chosen states with the measurement noise of the last window (see _precision_signals)
    first_window  states whose weight may differ for the first window of a day (an interaction with that indicator)
    kshape     candidates theta of the matrix scale factor (see shape_factor; 0 = the scalar factor only), chosen on
               the validation days with the half-life and the cap; kshape_hl_days its half-life; kshape_clean the
               clip (in running scales) of the measurements that enter its mean; kshape_slot: one factor per
               window slot; kshape_prior: pseudo-observations of the identity. The scalar factor is computed
               after the matrix one (from the eigenvalues of the corrected forecast against the measurement).
    Choice of (c, disc): weights fitted on the training rows before the last val_days days, mean Stein loss of
    the forecast (times its fitted constant scale) on those days, against the raw measurements. Then the weights
    are refitted on all training rows (after burn_days) with the chosen settings, and the half-life and the cap
    of the scale factor are chosen on the last val_days days as in FilterModel."""

    def __init__(self, rates=(1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015), c=(np.inf,), split: bool = True, identity: bool = False,
                 disc_days=(np.inf,), target: str = "raw", ref: dict | None = None, hl_days=(5, 10, 20, 40, 80), caps=(np.inf,),
                 val_days: int = 40, burn_days: int = 22, scale_hl_days: float = 10.0, l2: float = 0.0, one_sided: bool = False,
                 kappa: bool = True, c_fit=(4.0,), p: float = 0.0, bias_days: float | None = None, agree: dict | None = None,
                 precision: dict | None = None, kshape=(0.0,), kshape_hl_days: float = 40.0, kshape_clean: float = np.inf,
                 first_window: tuple = (), kshape_slot: bool = False, kshape_prior: float = 0.0, kshape_margin: float = 0.0):
        self.kshape, self.kshape_hl_days, self.kshape_clean, self.first_window = tuple(kshape), kshape_hl_days, kshape_clean, tuple(first_window)
        self.kshape_margin = kshape_margin
        # kshape_clean: a number, a tuple (follow the leader among these thresholds), or a list of such candidates,
        # one of which is chosen on the validation days with theta, the half-life and the cap
        self.kshape_cands = list(kshape_clean) if isinstance(kshape_clean, list) else [kshape_clean]
        self.kshape_slot, self.kshape_prior = kshape_slot, kshape_prior
        self.c_fit = tuple(c_fit) if target == "clean" else (np.inf,)
        self.p, self.bias_days, self.agree, self.precision = p, bias_days, agree, precision
        self.rates, self.c, self.split, self.identity = tuple(rates), tuple(c), split, identity
        self.disc_days, self.target, self.ref = tuple(disc_days), target, ref
        self.hl_days, self.caps, self.val_days, self.burn_days = tuple(hl_days), tuple(caps), val_days, burn_days
        self.scale_hl_days, self.l2, self.one_sided, self.kappa = scale_hl_days, l2, one_sided, kappa
        self.key = repr((self.rates, identity, sorted((ref or {}).items()), scale_hl_days, one_sided, p, sorted((agree or {}).items()),
                         None if precision is None else (tuple(precision.get("on", (0,))), float(np.sum(precision["rnoise"]))),
                         self.first_window))

    def warm(self, ctx) -> int:
        return 1

    def _signals(self, ctx, end: int) -> list:
        out = self._precision_signals(end)
        if self.first_window and ctx.per_day > 1:     # the weight of a state may differ for the first window of a day
            sg = (ctx.slot[:end] == 0).astype(float)
            out += [(j, sg) for j in self.first_window]
        return out

    def _precision_signals(self, end: int) -> list:
        """precision = {"rnoise": (T,) relative noise variance of each window, "on": (j, ...)}: the signal at t is
        the log of the relative noise of the window before t (clipped to [-2, 2]), so the weight of the last
        measurement (j = 0) can fall when that measurement was a noisy one."""
        if self.precision is None:
            return []
        lr = np.clip(np.log(np.asarray(self.precision["rnoise"], float)), -2.0, 2.0)
        sg = np.concatenate([[0.0], lr[:-1]])[:end]
        return [(j, sg) for j in self.precision.get("on", (0,))]

    def feats(self, ctx, c: float, end: int, c_fit: float = np.inf) -> dict:
        return ctx.get(("rob_bank", self.key, float(c), float(c_fit), end),
                       lambda: bank_features(ctx.cov[:end], self.rates, c=c, ref=self.ref, scale_hl=self.scale_hl_days * ctx.per_day,
                                             init=np.eye(ctx.n), identity=self.identity, one_sided=self.one_sided, c_target=c_fit,
                                             p=self.p, agree=self.agree, signals=self._signals(ctx, end)), fold=True)

    def _omega(self, ctx, rows: np.ndarray, disc: float) -> np.ndarray:
        om = np.ones(len(rows)) if not np.isfinite(disc) else 0.5 ** ((rows[-1] - rows) / (disc * ctx.per_day))
        return om / om.sum()

    def _fit_rows(self, ctx, fe: dict, rows: np.ndarray, disc: float, w0=None) -> dict:
        om = self._omega(ctx, rows, disc)
        if self.target == "ls":
            return fit_combo_ls(fe["X"][:, rows], fe["tau"][:, rows], fe["W"][rows], om, self.split, self.l2)
        tgt = fe["Wc"] if self.target == "clean" else fe["W"]
        return fit_combo(fe["X"][:, rows], fe["tau"][:, rows], tgt[rows], om, self.split, w0, self.l2)

    def fit(self, ctx, train: np.ndarray) -> dict:
        train = np.asarray(train)
        end = int(train[-1]) + 1
        rows = train[train >= min(self.burn_days * ctx.per_day, len(train) // 3)]
        nv = min(self.val_days * ctx.per_day, len(train) // 3)
        val = train[-nv:]
        pre = rows[rows < val[0]]
        cands = [(c, d, cf) for c in self.c for d in self.disc_days for cf in self.c_fit]
        table, start = {}, None
        if len(cands) > 1:
            for c, d, cf in cands:
                fe = self.feats(ctx, c, end, cf)
                fw = self._fit_rows(ctx, fe, pre, d)
                ell = combo_ell(fw["w"], fe["X"][:, val], fe["tau"][:, val], fe["W"][val], self.split)
                ell_pre = combo_ell(fw["w"], fe["X"][:, pre], fe["tau"][:, pre], fe["W"][pre], self.split)
                k = float(self._omega(ctx, pre, d) @ np.exp(ell_pre).mean(-1))
                table[(c, d, cf)] = (float(stein_from_ell(ell, k).mean()), fw["w"])
            c, d, cf = min(table, key=lambda key: table[key][0])
            start = table[(c, d, cf)][1]
        else:
            c, d, cf = cands[0]
        fe = self.feats(ctx, c, end, cf)
        fw = self._fit_rows(ctx, fe, rows, d, start)
        ells = {(0.0, None): combo_ell(fw["w"], fe["X"], fe["tau"], fe["W"], self.split)}
        eye = np.eye(ctx.n)
        for kc in (self.kshape_cands if any(th > 0 for th in self.kshape) else ()):
            K, _, N = self._shape(ctx, fe, fw["w"], kc)
            for th in self.kshape:
                if th > 0:
                    ells[(th, kc)] = whitened_logeig((1 - th) * eye + th * K, N)
        best = None
        for key, ell in ells.items():
            if key[0] not in self.kshape:
                continue
            for hl in (self.hl_days if self.kappa else self.hl_days[:1]):
                for cap in self.caps:
                    k = self._kappa(ell, fe["s"], ctx.per_day, hl, cap)
                    loss = float(stein_from_ell(ell[val], k[val]).mean())
                    if best is None or loss < best[0]:
                        best = (loss, hl, cap, key[0], key[1])
        return {"w": fw["w"], "c": float(c), "disc": float(d), "c_fit": float(cf), "hl": best[1], "cap": best[2], "theta": best[3],
                "kclean": best[4], "val_loss": best[0],
                "fit_loss": fw["loss"], "iterations": fw["iterations"], "converged": fw["ok"],
                "table": {f"c={a},disc={b},c_fit={e}": v[0] for (a, b, e), v in table.items()}, "n_rows": len(rows), "end": end}

    def _kappa(self, ell, s, per_day, hl, cap):
        """Online scale factor. cap = inf: the exponentially weighted mean of rho. Finite cap: of the capped rho
        (eigenvalues beyond cap running scales do not enter); with bias_days, times the ratio of the means of
        rho and of the capped rho over a long half-life (bias_days): the level follows the capped series, the
        size of what the cap removes on average is learned slowly."""
        if not self.kappa:
            return np.ones(len(ell))
        k = online_mean(rho_from_ell(ell, s, cap), hl * per_day)
        if np.isfinite(cap) and self.bias_days:
            H = self.bias_days * per_day
            k = k * online_mean(rho_from_ell(ell), H) / online_mean(rho_from_ell(ell, s, cap), H)
        return k

    def _clipped(self, ctx, c: float, end: int) -> np.ndarray:
        """The first `end` measurements clipped at c running scales by the reference filter (cached per fold)."""
        key = repr((sorted((self.ref or {}).items()), self.scale_hl_days, self.one_sided))
        return ctx.get(("rob_clip", key, float(c), end),
                       lambda: clipped_series(ctx.cov[:end], c, ref=self.ref, scale_hl=self.scale_hl_days * ctx.per_day,
                                              init=np.eye(ctx.n), one_sided=self.one_sided), fold=True)

    def _shape(self, ctx, fe: dict, w: np.ndarray, clean=None):
        """(K, F^(1/2), N) of shape_factor for the unscaled combination; the mean is taken over the measurements
        clipped at kshape_clean running scales (inf: the raw ones); N is the raw whitened measurement.
        kshape_slot: one factor per window slot (not normalised: it carries the slot's level as well), half-life
        in days; otherwise one factor, normalised to trace n, half-life in days * windows per day."""
        f = combine(w, fe["X"], fe["tau"], fe["R"], self.split)
        clean = self.kshape_cands[0] if clean is None else clean
        if isinstance(clean, tuple):                  # several thresholds: follow the leader (see leader_factor)
            zs = [self._clipped(ctx, c, len(f)) for c in clean]
            hl = self.kshape_hl_days * (1 if self.kshape_slot else ctx.per_day)
            K, r, _ = leader_factor(f, zs, fe["z"], hl, ctx.slot[: len(f)] if self.kshape_slot else None, self.kshape_prior,
                                    normalise=not self.kshape_slot, margin=self.kshape_margin)
            ir = np.linalg.inv(r)
            N = ir @ fe["z"] @ _t(ir)
            return K, r, 0.5 * (N + _t(N))
        zt = self._clipped(ctx, clean, len(f))
        if self.kshape_slot:
            K, r, _ = shape_factor(f, zt, self.kshape_hl_days, ctx.slot[: len(f)], self.kshape_prior, normalise=False)
        else:
            K, r, _ = shape_factor(f, zt, self.kshape_hl_days * ctx.per_day, None, self.kshape_prior)
        ir = np.linalg.inv(r)
        N = ir @ fe["z"] @ _t(ir)
        return K, r, 0.5 * (N + _t(N))

    def predict(self, ctx, params: dict, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        fe = self.feats(ctx, params["c"], int(idx.max()) + 1)
        th = params.get("theta", 0.0)
        if th > 0:
            K, r, N = self._shape(ctx, fe, params["w"], params.get("kclean"))
            mid = (1 - th) * np.eye(ctx.n) + th * K
            ell = whitened_logeig(mid, N)
            f = r[idx] @ mid[idx] @ r[idx]
            f = 0.5 * (f + _t(f))
        else:
            ell = combo_ell(params["w"], fe["X"], fe["tau"], fe["W"], self.split)
            f = combine(params["w"], fe["X"][:, idx], fe["tau"][:, idx], fe["R"][idx], self.split)
        k = self._kappa(ell, fe["s"], ctx.per_day, params["hl"], params["cap"])
        return k[idx, None, None] * f

    def describe(self, params: dict) -> dict:
        J = len(params["w"]) // (2 if self.split else 1)
        wS, wL = _expand(params["w"], J, self.split)
        return {"rates": list(self.rates), "weights_shape": np.round(wS, 4).tolist(), "weights_level": np.round(wL, 4).tolist(),
                "weight_slowest_shape": float(1 - wS[: len(self.rates) - 1].sum()), "weight_slowest_level": float(1 - wL[: len(self.rates) - 1].sum()),
                "clip": params["c"], "disc_days": params["disc"], "clip_fit": params["c_fit"], "kappa_half_life_days": params["hl"],
                "kappa_cap": params["cap"], "shape_theta": params["theta"], "shape_clean": params.get("kclean"),
                "selection_loss": params["val_loss"], "selection_table": params["table"], "fit_iterations": params["iterations"],
                "fit_converged": params["converged"], "fit_rows": params["n_rows"]}

    def diagnostics(self, ctx, params: dict, idx: np.ndarray) -> dict:
        idx = np.asarray(idx)
        fe = self.feats(ctx, params["c"], int(idx.max()) + 1)
        return {"clipped_windows_test": int((fe["nclip"][idx] > 0).sum()), "clipped_eigs_test": int(fe["nclip"][idx].sum())}


# ---------------------------------------------------------------------------------------------- robust time-of-day centres

def spectral_dispersion(x: np.ndarray, mean: np.ndarray, c: float = np.inf) -> float:
    """Frechet variance of x around `mean` with spectrally clipped residuals: mean_i sum_k psi(ell_ik)^2, psi as in
    spectral_mean (deviations from the median clipped at c times the median rms deviation). c = inf: the mean
    squared affine-invariant distance."""
    ell = whitened_logeig(mean, x)
    if np.isfinite(c):
        med = np.median(ell, 1, keepdims=True)
        e = ell - med
        s = np.sqrt(np.median((e * e).mean(1)))
        ell = med + np.clip(e, -c * s, c * s)
    return float((ell * ell).sum(1).mean())


class RobustAligned:
    """riem_round2.Aligned(base, make_labels_slot(min_count), "frtw", stretch=True) with the slot centres, the
    common centre and the dispersions computed robustly: spectral_mean and spectral_dispersion with threshold c
    (c = inf reproduces Aligned exactly). The maps are the same: transport of each slot's centre to the common
    centre, whitening, power to equalise the dispersions; the forecast goes back through the inverse maps."""

    def __init__(self, base, c: float = 4.0, min_count: int = 20, stretch: bool = True):
        self.base, self.c, self.min_count, self.stretch = base, c, min_count, stretch

    def _tf(self, ctx, train):
        from spdcov.riem_models import Ctx, _rowkey
        from spdcov.riem_round2 import Align, make_labels_slot

        def build():
            cov = ctx.cov
            labels = make_labels_slot(self.min_count)(ctx, train)
            al = object.__new__(Align)
            al.mode, al.stretch = "frtw", self.stretch
            lab_tr = labels[train]
            keys = np.unique(lab_tr)
            pos = np.clip(np.searchsorted(keys, labels), 0, len(keys) - 1)
            if not np.array_equal(keys[pos], labels):
                raise ValueError("a label outside the training labels")
            al.keys, al.pos = keys, pos
            part = [train[lab_tr == k] for k in keys]
            m = spectral_mean(cov[train], self.c)
            al.mean = m
            al.means = np.stack([spectral_mean(cov[p], self.c) for p in part])
            r, ir = _sym_roots(al.means)
            mid = _sym_roots(ir @ m @ ir)[0]
            a = _sym_roots(m)[1] @ (r @ mid @ ir)
            al.a, al.ainv, al.power = a, np.linalg.inv(a), None
            z = a[pos] @ cov @ _t(a[pos])
            z = 0.5 * (z + _t(z))
            if self.stretch:
                v = np.array([spectral_dispersion(cov[p], mj, self.c) for p, mj in zip(part, al.means)])
                cnt = np.array([len(p) for p in part])
                al.var = v
                al.power = np.sqrt((v * cnt).sum() / cnt.sum() / v)
                w, q = np.linalg.eigh(z)
                z = (q * (w ** al.power[pos][:, None])[:, None, :]) @ _t(q)
                z = 0.5 * (z + _t(z))
            al.z = z
            al.ctx = Ctx(z, ctx.slot)
            return al
        return ctx.get(("rob_aligned", self.c, self.min_count, self.stretch, _rowkey(train)), build, fold=True)

    def fit(self, ctx, train):
        train = np.asarray(train)
        tf = self._tf(ctx, train)
        return {"tf": tf, "base": self.base.fit(tf.ctx, train)}

    def predict(self, ctx, params, idx):
        idx = np.asarray(idx)
        return params["tf"].inverse(self.base.predict(params["tf"].ctx, params["base"], idx), idx)

    def describe(self, params):
        return self.base.describe(params["base"])

    def diagnostics(self, ctx, params, idx):
        return self.base.diagnostics(params["tf"].ctx, params["base"], idx)
