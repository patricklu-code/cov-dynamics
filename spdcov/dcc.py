"""DCC(1,1)-GARCH(1,1) (Engle 2002): filters, quasi-likelihoods, two-step estimation, simulation.

Model for a vector of (deseasonalised, zero-mean) returns z_t:

    z_{t,i} = sqrt(h_{t,i}) eps_{t,i},      h_{t+1,i} = omega_i + alpha_i z_{t,i}^2 + beta_i h_{t,i}
    Q_{t+1} = (1 - a - b) Qbar + a eps_t eps_t' + b Q_t,      R_t = diag(Q_t)^(-1/2) Q_t diag(Q_t)^(-1/2)
    eps_t | past ~ (0, R_t)

Index convention used everywhere: h[t] and Q[t] are the conditional variance and correlation state
of observation t and are functions of observations 0..t-1 only.

Estimation is the usual two-step Gaussian quasi-likelihood: univariate GARCH(1,1) for each series
(own variance-targeted fit; `arch` optional, see fit_garch), then (a, b) from the correlation part of
the likelihood with correlation targeting, Qbar = sample correlation of the standardised residuals.
The correlation step is available as the full n-dimensional likelihood (`method="full"`) or as the
composite likelihood over all pairs (`method="composite"`, Pakel, Shephard, Sheppard and Engle 2021).
The recursions and likelihoods are written out in numba.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import optimize

BIG = 1e300


# ---------------------------------------------------------------- univariate GARCH(1,1)

@njit(cache=True)
def garch_filter(z: np.ndarray, omega: float, alpha: float, beta: float, h0: float) -> np.ndarray:
    """h of length len(z) + 1: h[t] is the variance of z[t] given z[:t]; h[len(z)] is the next forecast."""
    t_n = len(z)
    h = np.empty(t_n + 1)
    h[0] = h0
    for t in range(t_n):
        h[t + 1] = omega + alpha * z[t] * z[t] + beta * h[t]
    return h


@njit(cache=True)
def garch_nll(z: np.ndarray, omega: float, alpha: float, beta: float, h0: float) -> float:
    """Mean Gaussian negative log quasi-likelihood (constant dropped)."""
    h = h0
    s = 0.0
    for t in range(len(z)):
        if h <= 0.0:
            return BIG
        s += np.log(h) + z[t] * z[t] / h
        h = omega + alpha * z[t] * z[t] + beta * h
    return 0.5 * s / len(z)


def fit_garch_targeted(z: np.ndarray) -> dict:
    """GARCH(1,1) by Gaussian QML with variance targeting, omega = (1 - alpha - beta) var(z)."""
    z = np.ascontiguousarray(z, float)
    v = float((z * z).mean())

    def unpack(x):
        pers = 1.0 / (1.0 + np.exp(-x[0])) * 0.9999
        share = 1.0 / (1.0 + np.exp(-x[1]))
        return pers * share, pers * (1.0 - share)

    def fun(x):
        al, be = unpack(x)
        return garch_nll(z, (1.0 - al - be) * v, al, be, v)

    best = None
    for pers in (0.9, 0.98, 0.995):
        for share in (0.03, 0.1, 0.3):
            x0 = np.array([np.log(pers / 0.9999 / (1 - pers / 0.9999)), np.log(share / (1 - share))])
            f0 = fun(x0)
            if best is None or f0 < best[0]:
                best = (f0, x0)
    res = optimize.minimize(fun, best[1], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 600})
    al, be = unpack(res.x)
    return {"omega": float((1.0 - al - be) * v), "alpha": float(al), "beta": float(be), "h0": v, "source": "own_targeted",
            "nll": float(res.fun)}


def fit_garch(z: np.ndarray, use_arch: bool = False) -> dict:
    """GARCH(1,1) parameters of a zero-mean series by Gaussian QML. z should have variance near one.

    Default: the variance-targeted fit above. With use_arch the `arch` package is tried first (free
    omega) and kept only if it converged to a stationary solution whose likelihood is not below the
    variance-targeted one. `arch` is not the default because on the one-minute returns of this panel
    its SLSQP optimiser returned its starting values with convergence flag 0 for 6 of 18 assets; where
    it moved it agreed with the fit above to the third decimal (tests/test_base_models.py compares the
    two on simulated data).
    """
    z = np.ascontiguousarray(z, float)
    v = float((z * z).mean())
    if use_arch:
        try:
            from arch import arch_model
            res = arch_model(z, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off", show_warning=False)
            om, al, be = (float(res.params[k]) for k in ("omega", "alpha[1]", "beta[1]"))
            ok = res.convergence_flag == 0 and om > 0 and al >= 0 and be >= 0 and al + be < 0.99995 and np.isfinite(om + al + be)
            own = fit_garch_targeted(z)
            if ok and garch_nll(z, om, al, be, v) <= own["nll"]:
                return {"omega": om, "alpha": al, "beta": be, "h0": v, "source": "arch", "nll": float(garch_nll(z, om, al, be, v))}
            return own
        except Exception:  # noqa: BLE001  (any failure of the library fit goes to the fallback)
            pass
    return fit_garch_targeted(z)


# ---------------------------------------------------------------- DCC

@njit(cache=True)
def dcc_nll(eps: np.ndarray, a: float, b: float, qbar: np.ndarray) -> float:
    """Mean negative correlation log quasi-likelihood, full dimension:
    0.5 * mean_t (log det R_t + eps_t' R_t^-1 eps_t - eps_t' eps_t)."""
    t_n, n = eps.shape
    c = 1.0 - a - b
    q = qbar.copy()
    low = np.zeros((n, n))
    y = np.zeros(n)
    d = np.zeros(n)
    total = 0.0
    for t in range(t_n):
        for i in range(n):
            if q[i, i] <= 0.0:
                return BIG
            d[i] = 1.0 / np.sqrt(q[i, i])
        logdet = 0.0
        for j in range(n):  # Cholesky of R_t = d q d
            s = q[j, j] * d[j] * d[j]
            for k in range(j):
                s -= low[j, k] * low[j, k]
            if s <= 0.0:
                return BIG
            ljj = np.sqrt(s)
            low[j, j] = ljj
            logdet += np.log(s)
            for i in range(j + 1, n):
                s2 = q[i, j] * d[i] * d[j]
                for k in range(j):
                    s2 -= low[i, k] * low[j, k]
                low[i, j] = s2 / ljj
        quad = 0.0
        ee = 0.0
        for i in range(n):
            s = eps[t, i]
            for k in range(i):
                s -= low[i, k] * y[k]
            y[i] = s / low[i, i]
            quad += y[i] * y[i]
            ee += eps[t, i] * eps[t, i]
        total += 0.5 * (logdet + quad - ee)
        for i in range(n):
            for j in range(n):
                q[i, j] = c * qbar[i, j] + a * eps[t, i] * eps[t, j] + b * q[i, j]
    return total / t_n


@njit(cache=True)
def dcc_cl_nll(eps: np.ndarray, a: float, b: float, qbar: np.ndarray) -> float:
    """Mean negative composite log quasi-likelihood: the bivariate correlation likelihood summed over
    all pairs (i < j) and divided by the number of pairs. Every pair shares (a, b); the 2x2 blocks of
    the full Q recursion are exactly the bivariate recursions."""
    t_n, n = eps.shape
    c = 1.0 - a - b
    q = qbar.copy()
    total = 0.0
    for t in range(t_n):
        for i in range(n):
            if q[i, i] <= 0.0:
                return BIG
        for i in range(n):
            for j in range(i + 1, n):
                rho = q[i, j] / np.sqrt(q[i, i] * q[j, j])
                om = 1.0 - rho * rho
                if om <= 0.0:
                    return BIG
                ei, ej = eps[t, i], eps[t, j]
                total += 0.5 * (np.log(om) + (ei * ei + ej * ej - 2.0 * rho * ei * ej) / om - ei * ei - ej * ej)
        for i in range(n):
            for j in range(n):
                q[i, j] = c * qbar[i, j] + a * eps[t, i] * eps[t, j] + b * q[i, j]
    return total / (t_n * (n * (n - 1) / 2))


@njit(cache=True)
def dcc_filter(eps: np.ndarray, a: float, b: float, qbar: np.ndarray, out_idx: np.ndarray) -> np.ndarray:
    """Conditional correlation matrices R[t] for t in out_idx (increasing, each in 0..len(eps)).

    R[t] depends on eps[:t] only; R[0] = Qbar normalised, R[len(eps)] is the forecast after the sample.
    """
    t_n, n = eps.shape
    c = 1.0 - a - b
    q = qbar.copy()
    out = np.empty((len(out_idx), n, n))
    k = 0
    for t in range(t_n + 1):
        while k < len(out_idx) and out_idx[k] == t:
            for i in range(n):
                for j in range(n):
                    out[k, i, j] = q[i, j] / np.sqrt(q[i, i] * q[j, j])
            k += 1
        if k == len(out_idx) or t == t_n:
            break
        for i in range(n):
            for j in range(n):
                q[i, j] = c * qbar[i, j] + a * eps[t, i] * eps[t, j] + b * q[i, j]
    return out


def corr_target(eps: np.ndarray) -> np.ndarray:
    """Correlation targeting: second-moment matrix of the standardised residuals, scaled to unit diagonal."""
    s = eps.T @ eps / len(eps)
    d = 1.0 / np.sqrt(np.diag(s))
    r = s * d[:, None] * d[None, :]
    return 0.5 * (r + r.T)


def _ab(x: np.ndarray) -> tuple[float, float]:
    pers = 0.9999 / (1.0 + np.exp(-x[0]))
    share = 1.0 / (1.0 + np.exp(-x[1]))
    return pers * share, pers * (1.0 - share)


def fit_dcc(eps: np.ndarray, method: str = "full", qbar: np.ndarray | None = None) -> dict:
    """(a, b) of the DCC recursion by quasi-likelihood with correlation targeting.

    eps     (T, n) standardised residuals
    method  "full" (n-dimensional likelihood) or "composite" (all pairs)
    """
    eps = np.ascontiguousarray(eps, float)
    qbar = corr_target(eps) if qbar is None else np.ascontiguousarray(qbar, float)
    nll = dcc_nll if method == "full" else dcc_cl_nll
    if method not in ("full", "composite"):
        raise ValueError(method)

    def fun(x):
        a, b = _ab(x)
        return nll(eps, a, b, qbar)

    best = None
    n_eval = 0
    for pers in (0.9, 0.97, 0.99, 0.998):
        for share in (0.01, 0.03, 0.1):
            x0 = np.array([np.log(pers / (0.9999 - pers)), np.log(share / (1 - share))])
            f0 = fun(x0)
            n_eval += 1
            if best is None or f0 < best[0]:
                best = (f0, x0)
    res = optimize.minimize(fun, best[1], method="Nelder-Mead", options={"xatol": 2e-3, "fatol": 1e-11, "maxiter": 300})
    a, b = _ab(res.x)
    f_const = nll(eps, 0.0, 0.0, qbar)  # constant conditional correlation
    return {"a": float(a), "b": float(b), "qbar": qbar, "nll": float(res.fun), "nll_ccc": float(f_const),
            "method": method, "n_eval": int(n_eval + res.nfev), "n_obs": int(len(eps))}


# ---------------------------------------------------------------- simulation (for tests)

@njit(cache=True)
def _simulate(shocks: np.ndarray, qbar: np.ndarray, a: float, b: float, omega: np.ndarray, alpha: np.ndarray,
              beta: np.ndarray) -> tuple:
    t_n, n = shocks.shape
    z = np.empty((t_n, n))
    eps = np.empty((t_n, n))
    h = omega / (1.0 - alpha - beta)
    q = qbar.copy()
    r = np.empty((n, n))
    c = 1.0 - a - b
    for t in range(t_n):
        for i in range(n):
            for j in range(n):
                r[i, j] = q[i, j] / np.sqrt(q[i, i] * q[j, j])
        low = np.linalg.cholesky(r)
        e = low @ shocks[t]
        for i in range(n):
            eps[t, i] = e[i]
            z[t, i] = np.sqrt(h[i]) * e[i]
        for i in range(n):
            for j in range(n):
                q[i, j] = c * qbar[i, j] + a * e[i] * e[j] + b * q[i, j]
        h = omega + alpha * z[t] ** 2 + beta * h
    return z, eps


def simulate_dcc(t_n: int, qbar: np.ndarray, a: float, b: float, omega, alpha, beta, seed: int = 0, burn: int = 500) -> tuple:
    """Simulate a Gaussian DCC-GARCH path. Returns (z, eps) of shape (t_n, n)."""
    n = len(qbar)
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((t_n + burn, n))
    z, eps = _simulate(shocks, np.ascontiguousarray(qbar, float), a, b, np.broadcast_to(np.asarray(omega, float), (n,)).copy(),
                       np.broadcast_to(np.asarray(alpha, float), (n,)).copy(), np.broadcast_to(np.asarray(beta, float), (n,)).copy())
    return z[burn:], eps[burn:]
