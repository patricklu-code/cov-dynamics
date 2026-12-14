"""Round-two tools for the geometric forecasting experiments: a generic fold runner, per-observation losses and
tests, and the alignment of domains (window slots, the first window of the day, volatility regimes) by parallel
transport of each domain's Frechet mean to a common mean.

Everything fitted (means, cut-offs, scale factors) uses the training indices handed to `fit`; labels of the
domain of matrix t are functions of cov[:t] and of the calendar (the window slot), never of cov[t].
"""
from __future__ import annotations

import time

import numpy as np

from spdcov import airm
from spdcov.airm import expm, logm, sym
from spdcov.evaluate import LOSSES, diebold_mariano, gmv_realized_variance
from spdcov.riem_models import Ctx, _rowkey, _t, roots

METRICS = ("frobenius", "qlike", "airm", "logeuclid", "gmv_var")


# ---------------------------------------------------------------------------------------------- running

def _run_task(make, cov, slot, folds, fold_ids, names):
    ctx = Ctx(cov, slot)
    models = make(ctx.per_day)
    out = []
    for i in fold_ids:
        fold = folds[i]
        for name in names:
            m = models[name]
            t0 = time.time()
            params = m.fit(ctx, fold.train)
            f = m.predict(ctx, params, fold.test)
            d = m.describe(params)
            d.update(m.diagnostics(ctx, params, fold.test))
            d["sec"] = round(time.time() - t0, 3)
            out.append((name, i, f, d))
        ctx.clear_fold()
    return out


def run_folds(make, cov: np.ndarray, slot: np.ndarray, folds, names=None, groups=None, n_jobs: int = 8, fold_ids=None,
              chunks=None):
    """Run models on the folds in at most `n_jobs` processes.

    make(per_day) -> {name: model}; a model has fit(ctx, train), predict(ctx, params, idx), describe(params),
    diagnostics(ctx, params, idx). `groups` is a list of lists of names whose features do not depend on the fold:
    each group runs in one worker over all folds. Every other name runs in one worker per fold, or, with
    `chunks` (lists of names), in one worker per fold and chunk (to bound the memory of a worker).
    Returns F: name -> (T, n, n) with NaN outside the test indices, info: name -> one dict per fold."""
    from joblib import Parallel, delayed
    per_day = int(np.max(slot)) + 1
    names = list(make(per_day)) if names is None else list(names)
    every = list(range(len(folds))) if fold_ids is None else list(fold_ids)
    grouped = [[n for n in g if n in names] for g in (groups or [])]
    grouped = [g for g in grouped if g]
    rest = [n for n in names if not any(n in g for g in grouped)]
    parts = [[n for n in c if n in rest] for c in (chunks or [])]
    parts = [c for c in parts if c]
    left = [n for n in rest if not any(n in c for c in parts)]
    parts += [left] if left else []
    tasks = [(every, g) for g in grouped] + [([i], c) for i in every for c in parts]
    tasks.sort(key=lambda t: -len(t[0]) * len(t[1]))
    res = Parallel(n_jobs=max(1, min(n_jobs, len(tasks))))(delayed(_run_task)(make, cov, slot, folds, ids, g) for ids, g in tasks)
    F = {n: np.full(cov.shape, np.nan) for n in names}
    info = {n: [None] * len(folds) for n in names}
    for chunk in res:
        for name, i, f, d in chunk:
            F[name][folds[i].test] = f
            info[name][i] = d
    return F, info


def sanitize(F: dict, cov: np.ndarray, idx: np.ndarray, far: float = 20.0) -> dict:
    """Replace, in place, the forecasts that are not usable (not finite, not positive definite, or farther than
    `far` in affine-invariant distance from the last matrix) by the last matrix. Returns name -> count."""
    out = {}
    for name, f in F.items():
        ft = f[idx]
        bad = ~np.isfinite(ft).all((-1, -2))
        ft[bad] = cov[idx[bad] - 1]
        with np.errstate(all="ignore"):
            _, ir = roots(cov[idx - 1])
            lam = np.linalg.eigvalsh(sym(ir @ ft @ ir))
        bad2 = ~(lam[:, 0] > 0) | ~np.isfinite(lam).all(-1)
        bad2[~bad2] = np.sqrt((np.log(lam[~bad2]) ** 2).sum(-1)) > far
        ft[bad2] = cov[idx[bad2] - 1]
        f[idx] = ft
        out[name] = int(bad.sum() + bad2.sum())
    return out


def per_obs_losses(F: dict, cov: np.ndarray, idx: np.ndarray) -> dict:
    """name -> {loss: array over idx} for the four matrix losses and the minimum-variance portfolio variance."""
    c = cov[idx]
    out = {}
    for name, f in F.items():
        ft = f[idx]
        if not np.isfinite(ft).all():
            raise ValueError(f"{name}: missing forecasts on the test indices")
        if np.linalg.eigvalsh(ft)[:, 0].min() <= 0:
            raise ValueError(f"{name}: a forecast is not positive definite")
        out[name] = {k: fn(ft, c) for k, fn in LOSSES.items()}
        out[name]["gmv_var"] = gmv_realized_variance(ft, c)
    return out


def mean_table(per_obs: dict) -> list[dict]:
    return [{"model": n, **{k: float(v.mean()) for k, v in d.items()}} for n, d in per_obs.items()]


def dm_table(per_obs: dict, pairs, metrics=METRICS, mask=None, label=None) -> list[dict]:
    """Diebold-Mariano rows for pairs (a, b); a negative statistic favours a. With `mask` the test is run on the
    selected observations in time order (they are then treated as one series)."""
    rows = []
    for a, b in pairs:
        if a not in per_obs or b not in per_obs:
            continue
        for k in metrics:
            la, lb = per_obs[a][k], per_obs[b][k]
            if mask is not None:
                la, lb = la[mask], lb[mask]
            d = diebold_mariano(la, lb)
            row = {"a": a, "b": b, "loss": k, "mean_a": float(la.mean()), "mean_b": float(lb.mean()), **d}
            if label is not None:
                row["subset"] = label
            rows.append(row)
    return rows


def stein_scale(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """tr(F^-1 C) / n per observation; its mean is one for a forecast whose scale is Stein-optimal."""
    return np.trace(np.linalg.solve(f, c), axis1=-1, axis2=-2) / f.shape[-1]


# ---------------------------------------------------------------------------------------------- alignment of domains

def frechet_var(x: np.ndarray, mean: np.ndarray) -> float:
    return float((airm.dist(mean, x) ** 2).mean())


class Align:
    """Recentring of the domains of a series, fitted on the training indices.

    labels (T,) gives the domain of each matrix. With M_j the Frechet mean of the training matrices of domain j
    and M the Frechet mean of all training matrices:

    mode "none":   Z = S
         "fr":     Z = M_j^-1/2 S M_j^-1/2            (whitening by the domain's own mean; "naive recentring")
         "frt":    Z = E_j S E_j', E_j = (M M_j^-1)^1/2  (parallel transport from M_j to M along the geodesic,
                   acting on points; Yair, Ben-Chen and Talmon 2019)
         "frtw":   "frt" followed by whitening with M (the same model, coordinates in which M is the identity)
         "vol":    Z = D_j^-1 S D_j^-1, D_j^2 the diagonal of the arithmetic mean of domain j
         "ar":     Z = A_j^-1/2 S A_j^-1/2 with the arithmetic mean A_j of domain j
         "lm":     Z = expm(logm S - mean log of domain j + mean log of all)
         "lev":    Z = S exp(-(l_j - l)), l_j the mean of log det(S)/n in domain j and l the mean over all training
                   matrices: the scalar level of the domain only (the level part of "frt")
         "arl":    as "ar" with the centre exp(mean log g) * mean(S / g), g = det(S)^(1/n): the arithmetic mean of
                   the shapes at the geometric mean of the levels
         "art":    as "ar" after dropping the 5% of the domain's matrices with the highest level
         "vg":     as "vol" with the geometric means of the variances, D_j^2 = exp(mean log diag S)
    stretch (only with "frtw"): after recentring, Z -> Z^(s_j) with s_j = sqrt(v / v_j), v_j the Frechet variance of
    domain j around its mean and v the pooled one, so that every domain has the same dispersion (the second step of
    Riemannian Procrustes analysis, Zanini et al. 2018).
    """

    def __init__(self, mode: str, cov: np.ndarray, labels: np.ndarray, train: np.ndarray, stretch: bool = False):
        self.mode, self.stretch = mode, stretch
        n = cov.shape[-1]
        lab_tr = labels[train]
        keys = np.unique(lab_tr)
        self.keys = keys
        pos = np.searchsorted(keys, labels)
        pos = np.clip(pos, 0, len(keys) - 1)
        if not np.array_equal(keys[pos], labels):
            raise ValueError("a label outside the training labels")
        self.pos = pos
        part = [train[lab_tr == k] for k in keys]
        self.power = None
        if mode == "none":
            self.a = np.broadcast_to(np.eye(n), (len(keys), n, n)).copy()
        elif mode == "lm":
            logs = logm(cov)
            self.shift = np.stack([logs[p].mean(0) for p in part]) - logs[train].mean(0)
            self.z = expm(logs - self.shift[pos])
            return
        elif mode == "fr":
            self.means = np.stack([airm.frechet_mean(cov[p]) for p in part])
            self.a = roots(self.means)[1]
        elif mode in ("frt", "frtw"):
            m = airm.frechet_mean(cov[train])
            self.mean = m
            self.means = np.stack([airm.frechet_mean(cov[p]) for p in part])
            r, ir = roots(self.means)
            a = r @ airm.sqrtm(sym(ir @ m @ ir)) @ ir
            if mode == "frtw":
                a = roots(m)[1] @ a
            self.a = a
            if stretch:
                if mode != "frtw":
                    raise ValueError("stretch needs mode frtw")
                v = np.array([frechet_var(cov[p], mj) for p, mj in zip(part, self.means)])
                cnt = np.array([len(p) for p in part])
                self.var = v
                self.power = np.sqrt((v * cnt).sum() / cnt.sum() / v)
        elif mode == "lev":
            lev = np.linalg.slogdet(cov)[1] / n
            self.a = np.stack([np.exp(-(lev[p].mean() - lev[train].mean()) / 2) * np.eye(n) for p in part])
        elif mode == "ar":
            self.a = np.stack([roots(cov[p].mean(0))[1] for p in part])
        elif mode == "arl":
            g = np.exp(np.linalg.slogdet(cov)[1] / n)
            self.a = np.stack([roots(np.exp(np.log(g[p]).mean()) * (cov[p] / g[p][:, None, None]).mean(0))[1] for p in part])
        elif mode == "art":
            g = np.linalg.slogdet(cov)[1]
            self.a = np.stack([roots(cov[p[g[p] <= np.quantile(g[p], 0.95)]].mean(0))[1] for p in part])
        elif mode == "vg":
            ld = np.log(np.einsum("tii->ti", cov))
            self.a = np.stack([np.diag(np.exp(-0.5 * ld[p].mean(0))) for p in part])
        elif mode == "vol":
            self.a = np.stack([np.diag(1 / np.sqrt(np.diag(cov[p].mean(0)))) for p in part])
        else:
            raise ValueError(mode)
        self.ainv = np.linalg.inv(self.a)
        z = sym(self.a[pos] @ cov @ _t(self.a[pos]))
        if self.power is not None:
            w, q = np.linalg.eigh(z)
            z = sym((q * (w ** self.power[pos][:, None])[:, None, :]) @ _t(q))
        self.z = z

    def inverse(self, f: np.ndarray, idx: np.ndarray) -> np.ndarray:
        pos = self.pos[idx]
        if self.mode == "lm":
            return expm(logm(f) + self.shift[pos])
        if self.power is not None:
            w, q = np.linalg.eigh(f)
            f = sym((q * (w ** (1 / self.power[pos])[:, None])[:, None, :]) @ _t(q))
        b = self.ainv[pos]
        return sym(b @ f @ _t(b))


def labels_slot(ctx: Ctx, train: np.ndarray) -> np.ndarray:
    return ctx.slot


def make_labels_slot(min_count: int = 20):
    """Slot labels for series whose days need not all have the same windows: a slot with fewer than `min_count`
    training matrices (or none) takes the label of the nearest slot that has enough (the earlier one on a tie).
    Identical to `labels_slot` when every slot is present on at least `min_count` training days."""
    def labels(ctx: Ctx, train: np.ndarray) -> np.ndarray:
        k = ctx.per_day
        cnt = np.bincount(ctx.slot[train], minlength=k)
        ok = np.flatnonzero(cnt >= min_count)
        if len(ok) == k:
            return ctx.slot
        if len(ok) == 0:
            return np.zeros(ctx.T, int)
        target = np.array([ok[np.argmin(np.abs(ok - j))] for j in range(k)])
        return target[ctx.slot]
    return labels


def labels_first(ctx: Ctx, train: np.ndarray) -> np.ndarray:
    """Two domains: the first window of the day (after the overnight gap) and the rest."""
    return (ctx.slot == 0).astype(int) if ctx.per_day > 1 else np.zeros(ctx.T, int)


def causal_level(ctx: Ctx, span: int | None = None) -> np.ndarray:
    """u[t] = exponentially weighted mean of log det(cov[s]) / n over s < t (span in windows, default one day and
    at least five windows); u[0] = the value of the first matrix (a placeholder)."""
    span = max(ctx.per_day, 5) if span is None else span

    def build():
        lev = np.linalg.slogdet(ctx.cov)[1] / ctx.n
        a = 2.0 / (span + 1)
        out = np.empty(ctx.T)
        m = lev[0]
        out[0] = m
        for t in range(1, ctx.T):
            out[t] = m                                   # m is a function of lev[:t]
            m = (1 - a) * m + a * lev[t]
        return out
    return ctx.get(("causal_level", span), build)


def make_labels_regime(q: int = 3, span: int | None = None):
    """Volatility regimes: the q-quantile class of the causal level u[t], cut-offs from the training indices."""
    def labels(ctx: Ctx, train: np.ndarray) -> np.ndarray:
        u = causal_level(ctx, span)
        cuts = np.quantile(u[train], np.arange(1, q) / q)
        return np.searchsorted(cuts, u)
    return labels


class Aligned:
    """Fit an alignment of domains on the training indices, run `base` on the aligned series, and map each
    forecast back with the map of the domain of its target. `labeler(ctx, train)` returns the labels (T,).
    Wrappers can be nested: Aligned(Aligned(base, regimes), slots) removes the time of day first."""

    def __init__(self, base, labeler=labels_slot, mode: str = "frtw", stretch: bool = False, tag: str = "slot"):
        self.base, self.labeler, self.mode, self.stretch, self.tag = base, labeler, mode, stretch, tag

    def _tf(self, ctx, train):
        def build():
            al = Align(self.mode, ctx.cov, self.labeler(ctx, train), train, self.stretch)
            al.ctx = Ctx(al.z, ctx.slot)
            return al
        return ctx.get(("aligned", self.tag, self.mode, self.stretch, _rowkey(train)), build, fold=True)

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


# ---------------------------------------------------------------------------------------------- what an alignment leaves

def slot_share(z: np.ndarray, labels: np.ndarray) -> dict:
    """Share of the Frechet variance of z explained by the labels (1 - within / total), the same for the level
    part (variance of log det / n, ordinary one-way analysis of variance) and the range of the within-label
    Frechet variances."""
    keys = np.unique(labels)
    grand = airm.frechet_mean(z)
    total = frechet_var(z, grand)
    within, cnt = [], []
    for k in keys:
        x = z[labels == k]
        within.append(frechet_var(x, airm.frechet_mean(x)))
        cnt.append(len(x))
    within, cnt = np.array(within), np.array(cnt)
    lev = np.linalg.slogdet(z)[1] / z.shape[-1]
    lw = sum(((lev[labels == k] - lev[labels == k].mean()) ** 2).sum() for k in keys)
    return {"explained": float(1 - (within * cnt).sum() / cnt.sum() / total), "total": total,
            "explained_level": float(1 - lw / ((lev - lev.mean()) ** 2).sum()),
            "within_min": float(within.min()), "within_max": float(within.max()), "within_ratio": float(within.max() / within.min())}


def tangent_vectors(z: np.ndarray) -> np.ndarray:
    """Whitened log coordinates of z at its own Frechet mean (symmetric square root), as vectors (N, n(n+1)/2)
    whose Euclidean norm is the length of the tangent vector."""
    _, ir = roots(airm.frechet_mean(z))
    return airm.vech(logm(sym(ir @ z @ ir)))


def dispersion_match(z: np.ndarray, labels: np.ndarray, half: np.ndarray) -> dict:
    """Are the dispersion ellipsoids of the domains alike after an alignment?

    For each label j the tangent vectors at the label's Frechet mean are split in two halves (`half` in {0, 1}),
    giving covariance matrices C_j^0 and C_j^1. p(j, k) = tr(C_j^0 C_k^1) for different halves is an unbiased
    estimate of tr(C_j C_k) (the halves are different observations). The similarity of domains j and k is the cosine
    p(j, k) / sqrt(p(j, j) p(k, k)), symmetrised over the two assignments of halves; one means that the two domains
    have the same ellipsoid up to size, as two halves of one domain do. Also returned: the same after removing
    the trace part of every tangent vector (shape only)."""
    keys = np.unique(labels)

    def sims(v):
        c = {(j, h): np.cov(v[(labels == k) & (half == h)].T, bias=True) for j, k in enumerate(keys) for h in (0, 1)}
        m = len(keys)
        p = np.array([[0.5 * ((c[(j, 0)] * c[(k, 1)]).sum() + (c[(j, 1)] * c[(k, 0)]).sum()) for k in range(m)] for j in range(m)])
        d = np.sqrt(np.diag(p))
        s = p / np.outer(d, d)
        off = ~np.eye(m, dtype=bool)
        return float(s[off].mean()), float(s[off].min())

    n = z.shape[-1]
    v = np.zeros((len(z), n * (n + 1) // 2))
    for k in keys:
        v[labels == k] = tangent_vectors(z[labels == k])
    e = airm.vech(np.eye(n)) / np.sqrt(n)                 # unit vector of the trace direction
    vs = v - np.outer(v @ e, e)
    a, amin = sims(v)
    b, bmin = sims(vs)
    return {"cos_mean": a, "cos_min": amin, "cos_shape_mean": b, "cos_shape_min": bmin}


# ---------------------------------------------------------------------------------------------- hybrids of two forecasts

def decompose(f: np.ndarray):
    """level det(F)^(1/n), relative spectrum (eigenvalues divided by the level, ascending), eigenvectors."""
    w, q = np.linalg.eigh(f)
    level = np.exp(np.log(w).mean(-1))
    return level, w / level[..., None], q


def compose(level: np.ndarray, spec: np.ndarray, q: np.ndarray) -> np.ndarray:
    return sym((q * (level[..., None] * spec)[..., None, :]) @ _t(q))


def hybrid_table(fa: np.ndarray, fg: np.ndarray, c: np.ndarray, loss) -> dict:
    """Mean loss of the eight forecasts that take the level, the relative spectrum and the eigenvectors (paired
    by rank) from fa or fg, and the Shapley attribution of loss(fa) - loss(fg) to the three components.
    Key "LSV" with letters a / g for level, spectrum, vectors."""
    from itertools import permutations, product
    pa, pg = decompose(fa), decompose(fg)
    out = {}
    for combo in product("ag", repeat=3):
        parts = [pg[i] if ch == "g" else pa[i] for i, ch in enumerate(combo)]
        out["".join(combo)] = float(loss(compose(*parts), c).mean())
    names = ("level", "spectrum", "vectors")
    shap = dict.fromkeys(names, 0.0)
    perms = list(permutations(range(3)))
    for order in perms:
        cur = ["a", "a", "a"]
        for i in order:
            before = out["".join(cur)]
            cur[i] = "g"
            shap[names[i]] += (before - out["".join(cur)]) / len(perms)
    return {"loss": out, "shapley": shap, "total": out["aaa"] - out["ggg"]}


def rank_calibration(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Mean of q_i' C q_i / lambda_i by rank of the forecast eigenvalue (ascending). One everywhere for a forecast
    whose eigenvalues are Stein-optimal given its eigenvectors."""
    w, q = np.linalg.eigh(f)
    proj = np.einsum("mji,mjk,mki->mi", q, c, q, optimize=True)
    return (proj / w).mean(0)
