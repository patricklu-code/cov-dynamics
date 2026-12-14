"""Round-two models. Same interface and conventions as spdcov.riem_models (F[t] may use cov[:t]; everything fitted
comes from the training indices; `bc=True` multiplies by the Stein scale factor kappa; `val` is the validation loss).

SteinHAR(chart)       HAR on averages over fixed horizons with non-negative weights that minimise the Stein loss on
                      the training rows, in the arithmetic chart ("euc") or the log chart ("le"): a matched pair
LevelShape(geom)      a smoother of the whole matrix with decay a_s, whose scalar level is replaced by a separate
                      smoother (decay a_l) or a HAR regression of the level; geom "le", "airm", "euc"
LocalLevel            a local-level state-space filter in log coordinates whose gain comes from the first two
                      autocovariances of the steps on the training rows: nothing is chosen on a validation block
DecayAR(geom)         the step autoregression with coefficients a_k = -c theta^(k+1) (one or two rates) instead of
                      free coefficients, optionally with a term for the step into the same slot on earlier days
Rescaled(base, ...)   replaces the training-mean scale factor by a rolling, shrunk, online or per-eigen-direction one
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from spdcov import airm
from spdcov.airm import expm, logm, sym
from spdcov.evaluate import LOSSES
from spdcov.riem_models import EWMA, Ctx, Model, _bounded, _lag, _solve, _t, _tr, ewma_levels, roots

__all__ = ["SteinHAR", "LevelShape", "LocalLevel", "DecayAR", "Rescaled", "stein_mean", "gain_from_moments"]


def stein_mean(f: np.ndarray, c: np.ndarray) -> float:
    m = np.linalg.solve(f, c)
    return float((_tr(m) - np.linalg.slogdet(m)[1]).mean() - f.shape[-1])


def _cummean_lagged(z: np.ndarray, h: int) -> np.ndarray:
    """A[t] = mean(z[t-h .. t-1]) (fewer terms at the start; A[0] = z[0] is a placeholder)."""
    c = np.concatenate([np.zeros_like(z[:1]), np.cumsum(z, 0)])
    t = np.arange(len(z))
    lo = np.maximum(t - h, 0)
    cnt = np.maximum(t - lo, 1).reshape((-1,) + (1,) * (z.ndim - 1))
    out = (c[t] - c[lo]) / cnt
    out[0] = z[0]
    return out


# ---------------------------------------------------------------------------------------------- Stein-fitted HAR

class SteinHAR(Model):
    """F = b_0 mu + sum_j b_j mean(Z[t-h_j .. t-1]),  b >= 0 minimising the mean Stein loss on the training rows.

    chart "euc": Z = S, mu the arithmetic mean of the training matrices, F used as it is.
    chart "le":  Z = logm(S), mu the mean of the training logs, forecast expm(F).
    Horizons 1, K, 5K, 22K windows (K windows per day; 1, 5, 22 for one window per day). Nothing is validated.
    The two charts differ only in where the averages are taken."""

    def __init__(self, chart: str, **kw):
        super().__init__(**kw)
        self.chart = chart
        self.own_loss = "qlike"

    def horizons(self, ctx):
        k = ctx.per_day
        return (1, 5, 22) if k == 1 else (1, k, 5 * k, 22 * k)

    def warm(self, ctx):
        return self.horizons(ctx)[-1] + 1

    def feats(self, ctx):
        def build():
            z = ctx.cov if self.chart == "euc" else ctx.logs
            return np.stack([_cummean_lagged(z, h) for h in self.horizons(ctx)], axis=1)       # (T, J, n, n)
        return ctx.get(("steinhar", self.chart), build)

    def _f(self, x, mu, b):
        g = b[0] * mu + np.einsum("j,mjik->mik", b[1:], x, optimize=True)
        return g if self.chart == "euc" else expm(g)

    def fit_core(self, ctx, rows, h):
        x = self.feats(ctx)[rows]
        z = ctx.cov if self.chart == "euc" else ctx.logs
        mu = z[rows].mean(0)
        c = ctx.cov[rows]
        J = x.shape[1]

        def loss(b):
            if self.chart == "euc" and b.sum() <= 1e-8:
                return 1e6
            return stein_mean(self._f(x, mu, b), c)

        best = None
        for b0 in (np.r_[0.1, np.full(J, 0.9 / J)], np.r_[0.0, 0.6, np.full(J - 1, 0.4 / (J - 1))]):
            res = minimize(loss, b0, method="L-BFGS-B", bounds=[(0.0, None)] * (J + 1), options={"maxiter": 200})
            if best is None or res.fun < best.fun:
                best = res
        return {"b": best.x, "mu": mu, "train_loss": float(best.fun)}

    def predict_core(self, ctx, params, idx):
        return self._f(self.feats(ctx)[idx], params["mu"], params["b"])

    def coef(self, params):
        return {"b": params["b"], "train_loss": params["train_loss"]}


# ---------------------------------------------------------------------------------------------- level and shape

class LevelShape(Model):
    """A smoother of the matrix with decay a_s whose scalar level is forecast separately.

    Level of a matrix: g = log det(S) / n (geom "le", "airm") or tr(S) / n (geom "euc"). With M_s the EWMA of the
    matrices with decay a_s in the geometry (its level is the EWMA of the levels with the same decay),

        F[t] = M_s[t-1] * exp(ghat[t] - g(M_s[t-1]))            ("le", "airm")
        F[t] = M_s[t-1] * ghat[t] / g(M_s[t-1])                 ("euc")

    level "ewma": ghat is the EWMA of the levels with its own decay a_l (a_l = a_s gives the joint EWMA);
          "har":  ghat[t] = c + sum_j b_j mean(g[t-h_j .. t-1]) by least squares on the training rows (log level).
    (a_l, a_s) or a_s are chosen on the validation block."""

    def __init__(self, geom: str, level: str = "ewma", alphas=None, **kw):
        super().__init__(**kw)
        self.geom, self.level = geom, level
        self.alphas = tuple(EWMA.ALPHAS if alphas is None else alphas)
        self.own_loss = {"airm": "airm", "euc": "frobenius", "le": "logeuclid"}[geom]

    def grid(self, ctx):
        if self.level == "har":
            return [{"a_s": a} for a in self.alphas]
        return [{"a_l": a, "a_s": b} for a in self.alphas for b in self.alphas]

    def horizons(self, ctx):
        k = ctx.per_day
        return (1, 5, 22) if k == 1 else (1, k, 5 * k, 22 * k)

    def warm(self, ctx):
        return self.horizons(ctx)[-1] + 1 if self.level == "har" else 1

    def _levels(self, ctx):
        return ctx.get(("ewma", self.geom, self.alphas), lambda: ewma_levels(ctx.cov, self.alphas, self.geom))

    def _g(self, ctx):
        """Level of every matrix and its EWMA for every decay (A, T), both in the model's level scale."""
        def build():
            if self.geom == "euc":
                g = _tr(ctx.cov) / ctx.n
            else:
                g = np.linalg.slogdet(ctx.cov)[1] / ctx.n
            a = np.asarray(self.alphas)
            e = np.empty((len(a), ctx.T))
            m = np.full(len(a), g[0])
            e[:, 0] = m
            for t in range(1, ctx.T):
                m = (1 - a) * m + a * g[t]
                e[:, t] = m
            return g, e
        return ctx.get(("lsg", self.geom, self.alphas), build)

    def _har_x(self, ctx):
        def build():
            g = self._g(ctx)[0]
            lg = np.log(g) if self.geom == "euc" else g
            return lg, np.column_stack([np.ones(ctx.T)] + [_cummean_lagged(lg, h) for h in self.horizons(ctx)])
        return ctx.get(("lshar", self.geom), build)

    def fit_core(self, ctx, rows, h):
        out = {"i_s": self.alphas.index(h["a_s"])}
        if self.level == "har":
            lg, x = self._har_x(ctx)
            out["b"] = np.linalg.lstsq(x[rows], lg[rows], rcond=None)[0]
        else:
            out["i_l"] = self.alphas.index(h["a_l"])
        return out

    def predict_core(self, ctx, params, idx):
        m = self._levels(ctx)[params["i_s"], idx - 1]
        g, e = self._g(ctx)
        base = e[params["i_s"], idx - 1]
        if self.level == "har":
            ghat = self._har_x(ctx)[1][idx] @ params["b"]
            fac = np.exp(ghat) / base if self.geom == "euc" else np.exp(ghat - base)
        else:
            ghat = e[params["i_l"], idx - 1]
            fac = ghat / base if self.geom == "euc" else np.exp(ghat - base)
        return m * fac[:, None, None]

    def coef(self, params):
        return {"b": params["b"]} if "b" in params else {}


# ---------------------------------------------------------------------------------------------- local-level filter

def gain_from_moments(g0: float, g1: float) -> dict:
    """Local-level model x_t = s_t + e_t, s_t = s_{t-1} + w_t with white e (variance r) and w (variance q):
    the steps x_t - x_{t-1} have variance g0 = q + 2 r and lag-one autocovariance g1 = -r. Returns r, q and the
    steady-state Kalman gain K, the root of K^2 / (1 - K) = q / r, which is the weight of an EWMA (the step is an
    MA(1) with theta = 1 - K)."""
    r = max(-g1, 1e-12 * g0)
    q = max(g0 - 2 * r, 1e-6 * g0)
    rho = q / r
    k = 0.5 * (-rho + np.sqrt(rho * rho + 4 * rho))
    return {"r": float(r), "q": float(q), "gain": float(min(k, 1.0)), "noise_share_of_step": float(2 * r / g0)}


class LocalLevel(Model):
    """Filter in log coordinates x_t = logm(S_t) (use it on a series whose time of day has been removed):

        x_t = s_t + e_t,   s_t = s_{t-1} + w_t,     F[t+1] = expm(s_{t|t})

    struct "scalar":  one gain for all coordinates, from the autocovariances of the steps summed over coordinates
           "ls":      one gain for the level (trace part) and one for the shape (trace-free part)
           "pc":      one gain per band of principal directions of the training logs (1, 2-5, 6-20, the rest)
    slot_q:           the signal variance q depends on the slot of the target (overnight step against the others);
                      the gain then follows the Kalman recursion with a time-varying q
    revert:           s_t = phi s_{t-1} + w_t around the training mean (phi from the autocovariances at lags 1, 2)
    Nothing is validated. With bc=True the scale factor is fitted as for the other models; `kappa_theory` in the
    description is exp(v / (2 n)) with v the mean squared innovation, the lognormal value."""
    own_loss = "logeuclid"

    def __init__(self, struct: str = "scalar", slot_q: bool = False, revert: bool = False, **kw):
        super().__init__(**kw)
        self.struct, self.slot_q, self.revert = struct, slot_q, revert

    def warm(self, ctx):
        return 3

    # -- coordinates: columns of an orthonormal basis of the symmetric matrices, grouped in blocks
    def _blocks(self, ctx, rows):
        n = ctx.n
        d = n * (n + 1) // 2
        e = airm.vech(np.eye(n)) / np.sqrt(n)
        if self.struct == "scalar":
            return np.eye(d), [np.arange(d)]
        if self.struct == "ls":
            q, _ = np.linalg.qr(np.column_stack([e, np.eye(d)]))
            q = q[:, :d]
            return q, [np.arange(1), np.arange(1, d)]
        x = airm.vech(ctx.logs[rows])
        w, v = np.linalg.eigh(np.cov(x.T))
        v = v[:, ::-1]
        edges = sorted({min(e, d) for e in (0, 1, 5, 20, d)})
        return v, [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]

    def fit_core(self, ctx, rows, h):
        basis, blocks = self._blocks(ctx, rows)
        x = airm.vech(ctx.logs) @ basis                     # (T, d) coordinates
        mu = x[rows].mean(0) if self.revert else np.zeros(x.shape[1])
        rows = rows[rows >= 2]
        d1 = x[rows] - x[rows - 1]
        d0 = x[rows - 1] - x[rows - 2]
        slot = ctx.slot
        par = []
        for b in blocks:
            g0 = float((d1[:, b] ** 2).sum(1).mean())
            g1 = float((d1[:, b] * d0[:, b]).sum(1).mean())
            p = gain_from_moments(g0, g1)
            if self.revert:
                xc = x[:, b] - mu[b]
                c0 = float((xc[rows] ** 2).sum(1).mean())
                c1 = float((xc[rows] * xc[rows - 1]).sum(1).mean())
                c2 = float((xc[rows] * xc[rows - 2]).sum(1).mean())
                phi = float(np.clip(c2 / c1, 0.0, 0.9999)) if c1 > 0 else 0.0
                var_s = min(c1 / phi, c0 * (1 - 1e-6)) if phi > 0 else 0.0
                p.update({"phi": phi, "r": max(c0 - var_s, 1e-9 * c0), "q": max(var_s * (1 - phi * phi), 1e-9 * c0)})
            else:
                p["phi"] = 1.0
            if self.slot_q and ctx.per_day > 1:
                qs = np.empty(ctx.per_day)
                for j in range(ctx.per_day):
                    sel = slot[rows] == j
                    qs[j] = max(float((d1[sel][:, b] ** 2).sum(1).mean()) - 2 * p["r"], 1e-6 * g0)
                p["q_slot"] = qs
            par.append(p)
        out = {"basis": basis, "blocks": blocks, "par": par, "mu": mu}
        s = self._filter(ctx, out)
        innov = x[rows] - (mu + (s[rows - 1] - mu) * self._phi_vec(out))
        out["innov_var"] = float((innov ** 2).sum(1).mean())
        return out

    def _phi_vec(self, params):
        d = params["basis"].shape[1]
        phi = np.ones(d)
        for b, p in zip(params["blocks"], params["par"]):
            phi[b] = p["phi"]
        return phi

    def _filter(self, ctx, params) -> np.ndarray:
        """Filtered state s_{t|t} in coordinates, (T, d). Cached per fold."""
        key = ("locallevel", self.struct, self.slot_q, self.revert, id(params["basis"]))

        def build():
            x = airm.vech(ctx.logs) @ params["basis"]
            T, d = x.shape
            mu = params["mu"]
            phi = self._phi_vec(params)
            nb = len(params["blocks"])
            r = np.array([p["r"] for p in params["par"]])
            if self.slot_q and ctx.per_day > 1:
                q = np.stack([p["q_slot"] for p in params["par"]])[:, ctx.slot]            # (nb, T)
            else:
                q = np.repeat(np.array([p["q"] for p in params["par"]])[:, None], T, 1)
            ph = np.array([p["phi"] for p in params["par"]])
            # steady state at the start
            P = np.array([p["q"] / max(1 - p["phi"] ** 2, 1e-9) if p["phi"] < 1 else p["q"] + p["r"] for p in params["par"]])
            gains = np.empty((T, nb))
            for t in range(T):
                Pp = ph * ph * P + q[:, t]
                k = Pp / (Pp + r)
                gains[t] = k
                P = (1 - k) * Pp
            kd = np.empty((T, d))
            for i, b in enumerate(params["blocks"]):
                kd[:, b] = gains[:, [i]]
            s = np.empty((T, d))
            s[0] = x[0]
            for t in range(1, T):
                pred = mu + phi * (s[t - 1] - mu)
                s[t] = pred + kd[t] * (x[t] - pred)
            params["gain_mean"] = gains[T // 2:].mean(0)
            return s
        return ctx.get(key, build, fold=True)

    def predict_core(self, ctx, params, idx):
        s = self._filter(ctx, params)[idx - 1]
        pred = params["mu"] + self._phi_vec(params) * (s - params["mu"])
        return expm(airm.unvech(pred @ params["basis"].T))

    def coef(self, params):
        out = {"gain": [p["gain"] for p in params["par"]], "r": [p["r"] for p in params["par"]], "q": [p["q"] for p in params["par"]],
               "phi": [p["phi"] for p in params["par"]], "noise_share_of_step": [p["noise_share_of_step"] for p in params["par"]],
               "block_sizes": [len(b) for b in params["blocks"]], "innov_var": params["innov_var"]}
        if "gain_mean" in params:
            out["gain_mean"] = params["gain_mean"]
        if "q_slot" in params["par"][0]:
            out["q_slot"] = [p["q_slot"] for p in params["par"]]
        return out

    def describe(self, params):
        out = super().describe(params)
        n = params["basis"].shape[0]
        n = int((np.sqrt(8 * n + 1) - 1) / 2)
        out["kappa_theory"] = float(np.exp(params["innov_var"] / (2 * n)))
        return out


# ---------------------------------------------------------------------------------------------- parametric decay

THETAS = (0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97)
THETA_PAIRS = ((0.5, 0.88), (0.5, 0.95), (0.65, 0.92), (0.65, 0.97), (0.75, 0.92), (0.75, 0.97), (0.82, 0.95), (0.82, 0.97), (0.88, 0.97))


def _decay_features(ctx: Ctx, geom: str, thetas, P: int, slot_days: int) -> dict:
    """Z[i, t] = sum_{k<P} theta_i^(k+1) X[t, k] with X[t, k] the step from s = t-2-k to s+1 brought to cov[t-1]
    (parallel transport along the geodesic for "airm"; plain differences of logs for "le", of matrices for "euc"),
    R[t] = mean over j = 1..slot_days of X[t, j K - 1] (the step into the slot of the target on earlier days),
    Y[t] = the step from t-1 to t (target). X is never stored."""
    cov, T, n, K = ctx.cov, ctx.T, ctx.n, ctx.per_day
    th = np.asarray(thetas, float)
    Z = np.zeros((len(th), T, n, n))
    R = np.zeros((T, n, n))
    Y = np.zeros((T, n, n))
    slot_lags = {j * K - 1 for j in range(1, slot_days + 1)} if K > 1 else set()
    P = max(P, max(slot_lags) + 1) if slot_lags else P
    if geom == "airm":
        r, ir = ctx.roots
        W = logm(sym(ir[:-1] @ cov[1:] @ ir[:-1]))
        Y[1:] = W
    else:
        z = cov if geom == "euc" else ctx.logs
        W = z[1:] - z[:-1]
        Y[1:] = W
    for k in range(P):
        t = np.arange(k + 2, T)
        if len(t) == 0:
            break
        s = t - 2 - k
        if geom == "airm":
            Q = ir[t - 1] @ r[s] @ airm.sqrtm(sym(ir[s] @ cov[t - 1] @ ir[s]))
            x = sym(Q @ W[s] @ _t(Q))
        else:
            x = W[s]
        Z[:, t] += (th ** (k + 1))[:, None, None, None] * x[None]
        if k in slot_lags:
            R[t] += x / slot_days
    return {"Z": Z, "R": R, "Y": Y}


class DecayAR(Model):
    """S^_t = R_{S_{t-1}}( sum_i c_i Z_i[t] (+ c_s R[t]) ),  Z_i[t] = sum_k theta_i^(k+1) X[t, k]: the step
    autoregression with geometrically decaying coefficients a_k = c theta^(k+1). In a flat chart c = -1 is the EWMA
    with weight 1 - theta; a free c mixes the EWMA level and the last matrix. rates = 1 or 2; slot_term adds the
    mean of the steps into the same slot on the previous five days. The amplitudes c are least squares in the
    model's norm on the training rows; the rate(s) are chosen on the validation block."""

    def __init__(self, geom: str, rates: int = 1, slot_term: bool = False, P: int = 128, thetas=THETAS, pairs=THETA_PAIRS, **kw):
        super().__init__(**kw)
        self.geom, self.rates, self.slot_term, self.P = geom, rates, slot_term, P
        self.thetas, self.pairs = tuple(thetas), tuple(pairs)
        self.own_loss = {"airm": "airm", "euc": "frobenius", "le": "logeuclid"}[geom]

    def feats(self, ctx):
        return ctx.get(("decay", self.geom, self.thetas, self.P), lambda: _decay_features(ctx, self.geom, self.thetas, self.P, 5))

    def grid(self, ctx):
        if self.rates == 1:
            return [{"theta": (a,)} for a in self.thetas]
        return [{"theta": p} for p in self.pairs]

    def warm(self, ctx):
        return min(self.P, 22 * ctx.per_day) + 2

    def _x(self, ctx, h, idx):
        f = self.feats(ctx)
        cols = [f["Z"][self.thetas.index(a), idx] for a in h["theta"]]
        if self.slot_term and ctx.per_day > 1:
            cols.append(f["R"][idx])
        return np.stack(cols, axis=1)

    def fit_core(self, ctx, rows, h):
        x = self._x(ctx, h, rows)
        y = self.feats(ctx)["Y"][rows]
        xf = x.reshape(x.shape[0], x.shape[1], -1)
        g = np.einsum("mjd,mkd->jk", xf, xf, optimize=True)
        b = np.einsum("mjd,md->j", xf, y.reshape(len(y), -1), optimize=True)
        out = {"c": _solve(g, b, 0.0)}
        if self.geom == "euc":
            out["floor"] = float(ctx.lmin[rows].min())
        return out

    def raw(self, ctx, params, idx):
        return ctx.cov[idx - 1] + np.einsum("j,mjik->mik", params["c"], self._x(ctx, params["h"], idx), optimize=True)

    def predict_core(self, ctx, params, idx):
        from spdcov.riem_models import project_spd
        if self.geom == "euc":
            return project_spd(self.raw(ctx, params, idx), params["floor"])
        u = _bounded(np.einsum("j,mjik->mik", params["c"], self._x(ctx, params["h"], idx), optimize=True))
        if self.geom == "le":
            return expm(ctx.logs[idx - 1] + u)
        r = ctx.roots[0][idx - 1]
        return sym(r @ expm(u) @ r)

    def coef(self, params):
        return {"c": params["c"]}

    def diagnostics(self, ctx, params, idx):
        return Model.diagnostics(self, ctx, params, idx) if self.geom == "euc" else {}


# ---------------------------------------------------------------------------------------------- scale factor

class Rescaled:
    """Replace the scale factor of `base` (a model with bc=True, whose kappa is the training mean of
    rho_t = tr(F0_t^-1 S_t) / n for the unscaled forecast F0) by another one.

    method "all":       kappa of the base model (the training mean)
           "last":      mean of rho over the last W training days
           "shrink":    kappa^lam
           "online":    exponentially weighted mean of rho over all windows before the target (half-life h days),
                        started from the training mean; it keeps adapting inside the test block (uses cov[:t] only)
           "logmean":   exp(mean log rho) on the training rows (ignores the right tail of rho)
           "wins":      mean of min(rho, its training quantile q): the largest ratios are capped
           "eig":       one factor per eigen-direction of the forecast, by rank: d_i = training mean of
                        q_i' S q_i / lambda_i, F = Q diag(lambda_i d_i) Q'
    `grid` lists the candidate parameters (W, lam or h); with more than one the choice is made on the validation
    block (the last val_days of the training rows) with the base model's hyperparameters fixed, by Stein loss."""

    def __init__(self, base: Model, method: str, grid=(None,), val_days: int = 40):
        self.base, self.method, self.grid, self.val_days = base, method, tuple(grid), val_days

    def _rho(self, ctx, bp):
        """rho_t for all t >= warm (NaN before), and the unscaled forecasts are recomputed on demand."""
        key = ("rescaled_rho", id(bp))

        def build():
            t = np.arange(self.base.warm(ctx), ctx.T)
            f0 = self.base.predict_core(ctx, bp, t)
            rho = np.full(ctx.T, np.nan)
            rho[t] = _tr(np.linalg.solve(f0, ctx.cov[t])) / ctx.n
            return rho
        return ctx.get(key, build, fold=True)

    def _eig_fac(self, ctx, bp, rows):
        f0 = self.base.predict_core(ctx, bp, rows)
        w, q = np.linalg.eigh(f0)
        proj = np.einsum("mij,mjk,mki->mi", _t(q), ctx.cov[rows], q, optimize=True)        # q_i' S q_i
        return (proj / w).mean(0)

    def _kappa(self, ctx, bp, rows, par, idx):
        """Scale factor for the targets idx, using the rows before them."""
        rho = self._rho(ctx, bp)
        k_all = float(rho[rows].mean())
        if self.method == "all":
            return np.full(len(idx), k_all)
        if self.method == "last":
            return np.full(len(idx), float(rho[rows[-int(par) * ctx.per_day:]].mean()))
        if self.method == "shrink":
            return np.full(len(idx), k_all ** par)
        if self.method == "logmean":
            return np.full(len(idx), float(np.exp(np.log(rho[rows]).mean())))
        if self.method == "wins":
            return np.full(len(idx), float(np.minimum(rho[rows], np.quantile(rho[rows], par)).mean()))
        if self.method == "online":
            lam = 0.5 ** (1.0 / (par * ctx.per_day))
            first, last = int(rows[-1]) + 1, int(idx.max())
            m = np.empty(last + 1)
            # exponentially weighted mean over the rows, then updated with every window before the target
            wts = lam ** np.arange(len(rows))[::-1]
            num, den = float((wts * rho[rows]).sum()), float(wts.sum())
            for t in range(first, last + 1):
                m[t] = num / den                         # uses rho[:t]
                num, den = lam * num + rho[t], lam * den + 1.0
            return m[idx]
        raise ValueError(self.method)

    def fit(self, ctx, train):
        train = np.asarray(train)
        bp = self.base.fit(ctx, train)
        rows = train[train >= self.base.warm(ctx)]
        par, table = self.grid[0], []
        if len(self.grid) > 1:
            nv = min(self.val_days * ctx.per_day, len(rows) // 3)
            fit_rows, val_rows = rows[:-nv], rows[-nv:]
            f0 = self.base.predict_core(ctx, bp, val_rows)
            for g in self.grid:
                k = self._kappa(ctx, bp, fit_rows, g, val_rows)
                table.append(stein_mean(k[:, None, None] * f0, ctx.cov[val_rows]))
            par = self.grid[int(np.argmin(table))]
        out = {"base": bp, "rows": rows, "par": par, "val_table": table}
        if self.method == "eig":
            out["fac"] = self._eig_fac(ctx, bp, rows)
        return out

    def predict(self, ctx, params, idx):
        idx = np.asarray(idx)
        f0 = self.base.predict_core(ctx, params["base"], idx)
        if self.method == "eig":
            w, q = np.linalg.eigh(f0)
            return sym((q * (w * params["fac"])[:, None, :]) @ _t(q))
        k = self._kappa(ctx, params["base"], params["rows"], params["par"], idx)
        return k[:, None, None] * f0

    def describe(self, params):
        out = self.base.describe(params["base"])
        out["scale_par"] = params["par"]
        out["scale_val_table"] = params["val_table"]
        if "fac" in params:
            out["eig_fac"] = np.asarray(params["fac"]).tolist()
        return out

    def diagnostics(self, ctx, params, idx):
        rho = self._rho(ctx, params["base"])
        rows = params["rows"]
        k = ctx.per_day
        return {"rho_train": float(rho[rows].mean()), "rho_train_first_half": float(rho[rows[: len(rows) // 2]].mean()),
                "rho_train_second_half": float(rho[rows[len(rows) // 2:]].mean()), "rho_train_last40": float(rho[rows[-40 * k:]].mean()),
                "rho_train_median": float(np.median(rho[rows])), "rho_test": float(rho[np.asarray(idx)].mean()),
                "rho_test_median": float(np.median(rho[np.asarray(idx)]))}
