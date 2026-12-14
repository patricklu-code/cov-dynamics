"""r4_ladder: the time-of-day factor of `r3_rob_slot` taken apart (round four, amendment A16; exploratory).

The frozen model corrects its forecast F of a window of slot j by congruence, F -> F^(1/2) K_j F^(1/2), K_j an
exponentially weighted mean of the whitened measurement F^(-1/2) S F^(-1/2) over the earlier windows of the slot.
This module puts that correction, and reductions of it, on two base forecasts:

    H   base_har_arith exactly as frozen (spdcov.base_models.HarCore("matrix", "qlike"), no scale factor)
    B   the filter bank of r3_rob_slot (experiments.r3_rob_models.final) with its slot factor switched off

Rungs (the factor of the window t uses the windows u < t of the same slot only; half-life 120 days, 10
pseudo-observations of the identity, as frozen):

    none          the base forecast
    scalar        k F,  k the weighted mean of tr(F^-1 S) / n
    asset         D^(1/2) F D^(1/2),  d_i the weighted mean of S_ii / F_ii      (asset coordinates)
    full          F^(1/2) K F^(1/2),  K the weighted mean of F^(-1/2) S F^(-1/2)
    full_chol     L K' L',  L the Cholesky factor of F,  K' the weighted mean of L^-1 S L^-T
    full_corr     `asset` first, then a full factor of the result rescaled to unit diagonal
    full_noclip   `full` with the measurements not clipped

What the frozen model does besides (kept the same on every rung of a base; see `run_fold`):

    frame    the factor is computed and applied in the coordinates of the fold's alignment (riem_round2.Align "frtw"
             with stretch: each slot's Frechet mean transported to the common mean, whitening by the common mean,
             a power per slot that equalises the dispersions). `scalar`, `full`, `full_chol` are computed there;
             `asset` needs asset coordinates and is computed on the forecast mapped back. Names with `@raw`,
             `@unit`, `@white` compute the full factor in the data's coordinates, in correlation scale (divided by
             the training volatilities) and after whitening by the training Frechet mean alone.
    clip     the measurements that enter the factor are clipped at 6 running scales by the reference filter of the
             bank (run on the aligned series); in asset coordinates the same clipped matrices are used, mapped back.
    prior    10 pseudo-observations of the identity in every weighted mean.
    all      names ending `_all`: one factor from all earlier windows whatever their slot (half-life 120 days and 10 days
             of pseudo-observations, counted in windows): a recalibration of the forecast that is not a time-of-day
             factor, to tell the two apart.
    kappa    base B only: after the factor, the online scalar Stein factor of the bank (eigenvalues capped at 6
             running scales, half-life chosen per fold among 5 to 80 days on the last 40 training days). Base H has
             no scalar factor (base_har_arith has none); names ending `+k` add it.

Everything is causal: a factor at t is a function of forecasts up to t and of measurements before t.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from spdcov import airm
from spdcov import base_models as bm
from spdcov import robust as rb

FORBIDDEN = ("hold_", "pre_", "pre17_", "f1_", "f2_")
ALLOWED = ("tick_", "v2_")
HL, PRIOR = 120.0, 10.0
HL_SENS = (30.0, 60.0, 240.0)
PAIRS = (("ES", "NQ"), ("ES", "RTY"), ("NQ", "RTY"), ("GC", "SI"), ("ZC", "ZW"), ("ZC", "ZS"), ("ZS", "ZW"), ("6E", "6B"),
         ("6A", "6C"), ("6E", "6J"), ("BTC", "ETH"))
MAIN = ("none", "scalar", "asset", "full", "full_chol", "full_corr", "full_noclip")
PART2 = ("none", "scalar", "asset", "full", "full_chol", "av_fc")


def check_name(name: str) -> None:
    """Development names only."""
    if name.startswith(FORBIDDEN) or not name.startswith(ALLOWED):
        raise SystemExit(f"{name}: not a development name (only tick_* and v2_* are loaded here)")


def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


def sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + _t(a))


# ---------------------------------------------------------------------------------------------- causal factors

def slot_mean(x: np.ndarray, slot: np.ndarray, half_life: float, x0, prior: float = 0.0) -> np.ndarray:
    """out[t] = exponentially weighted mean of x[u] over u < t with slot[u] = slot[t] (weights
    0.5^(k / half_life), k the number of windows of the slot between u and t), with `prior` pseudo-observations
    of x0; x0 where the slot has no earlier window."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    for j in np.unique(slot):
        m = np.flatnonzero(slot == j)
        out[m] = rb.online_mean0(x[m], half_life, x0, prior)
    return out


def factor_scalar(f, z, slot, hl: float = HL, prior: float = PRIOR):
    n = f.shape[-1]
    rho = np.trace(np.linalg.solve(f, z), axis1=-1, axis2=-2) / n
    k = slot_mean(rho, slot, hl, np.ones(()), prior)
    return k[:, None, None] * f, k


def factor_asset(f, z, slot, hl: float = HL, prior: float = PRIOR):
    n = f.shape[-1]
    ratio = np.einsum("tii->ti", z) / np.einsum("tii->ti", f)
    d = slot_mean(ratio, slot, hl, np.ones(n), prior)
    r = np.sqrt(d)
    return f * r[:, :, None] * r[:, None, :], d


def factor_full(f, z, slot, hl: float = HL, prior: float = PRIOR):
    """The frozen slot factor: robust.shape_factor(f, z, hl, slot, prior, normalise=False)."""
    k, r, _ = rb.shape_factor(f, z, hl, slot, prior, normalise=False)
    return sym(r @ k @ r), k


def factor_chol(f, z, slot, hl: float = HL, prior: float = PRIOR):
    n = f.shape[-1]
    low = np.linalg.cholesky(f)
    li = np.linalg.inv(low)
    k = slot_mean(sym(li @ z @ _t(li)), slot, hl, np.eye(n), prior)
    return sym(low @ k @ _t(low)), k


def factor_corr(f, z, slot, hl: float = HL, prior: float = PRIOR):
    """The full factor of f rescaled to unit diagonal (f is the forecast after the per-asset factor)."""
    k, r, _ = rb.shape_factor(f, z, hl, slot, prior, normalise=False)
    d = np.sqrt(np.einsum("tii->ti", k))
    c = k / (d[:, :, None] * d[:, None, :])
    return sym(r @ c @ r), c


FACTORS = {"scalar": factor_scalar, "asset": factor_asset, "full": factor_full, "full_chol": factor_chol, "full_corr": factor_corr}


# ---------------------------------------------------------------------------------------------- frames

class Frame:
    """Coordinates in which a factor is computed. The data's own coordinates here."""

    def fwd(self, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return x

    def inv(self, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return x


class Congruence(Frame):
    """x -> W x W'."""

    def __init__(self, w: np.ndarray):
        self.w, self.wi = w, np.linalg.inv(w)

    def fwd(self, x, rows):
        return sym(self.w @ x @ self.w.T)

    def inv(self, x, rows):
        return sym(self.wi @ x @ self.wi.T)


class AlignedFrame(Frame):
    """The coordinates of a fitted riem_round2.Align (the map of the slot of each row, then its power)."""

    def __init__(self, tf):
        self.tf = tf

    def fwd(self, x, rows):
        tf = self.tf
        pos = tf.pos[rows]
        z = sym(tf.a[pos] @ x @ _t(tf.a[pos]))
        if tf.power is not None:
            w, q = np.linalg.eigh(z)
            z = sym((q * (w ** tf.power[pos][:, None])[:, None, :]) @ _t(q))
        return z

    def inv(self, x, rows):
        return self.tf.inverse(x, rows)


def in_frame(kind: str, frame: Frame, f, z, slot, rows, hl: float = HL, prior: float = PRIOR) -> np.ndarray:
    """The rung `kind` computed in `frame` and mapped back: f, z in the data's coordinates on the rows `rows`."""
    g = FACTORS[kind](frame.fwd(f, rows), frame.fwd(z, rows), slot, hl, prior)[0]
    return frame.inv(g, rows)


def recombine(var_from: np.ndarray, corr_from: np.ndarray) -> np.ndarray:
    """The matrix with the variances of `var_from` and the correlations of `corr_from`."""
    d = np.sqrt(np.einsum("tii->ti", var_from) / np.einsum("tii->ti", corr_from))
    return corr_from * d[:, :, None] * d[:, None, :]


# ---------------------------------------------------------------------------------------------- the two bases

def bank_fold(ctx, model, fold) -> SimpleNamespace:
    """The frozen model fitted on the fold (its own code), and what its slot factor is computed from: the
    unscaled combination of the bank in the aligned frame, the aligned measurements raw and clipped, the running
    scale. `frozen` = its forecasts on the test rows from its own predict."""
    train = np.asarray(fold.train)
    end = int(np.max(fold.test)) + 1
    params = model.fit(ctx, train)
    tf, bank, bp = params["tf"], model.base, params["base"]
    fe = bank.feats(tf.ctx, bp["c"], end)
    f_al = rb.combine(bp["w"], fe["X"], fe["tau"], fe["R"], bank.split)
    zt = bank._clipped(tf.ctx, bp["kclean"], end)
    frozen = model.predict(ctx, params, np.asarray(fold.test))
    return SimpleNamespace(params=params, tf=tf, bank=bank, bp=bp, end=end, f_al=f_al, z_al=fe["z"], zt_al=zt, s=fe["s"], frozen=frozen,
                           frame=AlignedFrame(tf))


def har_fold(cov: np.ndarray, slot: np.ndarray, fold, centre: str | None = "matrix") -> tuple[np.ndarray, int, dict]:
    """The frozen HAR (base_models.HarCore(centre, "qlike"), the code of base_har_arith for centre "matrix") fitted on
    the fold's training rows: its forecasts for every row before the end of the test block (in-sample on the
    training rows, NaN on the first 22 days), the first row with a forecast, and the coefficients."""
    per_day = int(np.max(slot)) + 1
    hctx = SimpleNamespace(cov=cov, series=SimpleNamespace(slot=slot), per_day=per_day, memo={})
    end = int(np.max(fold.test)) + 1
    pt, meta = bm.HarCore(centre, "qlike").paths(hctx, np.asarray(fold.train), end, (None,))
    return bm.sym(pt[0]), bm.har_lags(per_day)[-1], meta[0]


def kappa_step(bank, g_al: np.ndarray, z_al: np.ndarray, s: np.ndarray, val: np.ndarray, per_day: int) -> tuple[np.ndarray, dict]:
    """The scalar factor of the frozen bank for the forecasts g_al (aligned frame): the exponentially weighted mean
    of the capped rho of the earlier windows; half-life (and cap) with the lowest mean Stein loss on the rows
    `val` (the selection of BankModel.fit)."""
    ell = rb.whitened_logeig(g_al, z_al)
    best = None
    for hl in (bank.hl_days if bank.kappa else bank.hl_days[:1]):
        for cap in bank.caps:
            k = bank._kappa(ell, s, per_day, hl, cap)
            loss = float(rb.stein_from_ell(ell[val], k[val]).mean())
            if best is None or loss < best[0]:
                best = (loss, hl, cap, k)
    return best[3], {"hl": best[1], "cap": best[2]}


def base_rungs(fa: np.ndarray, f_raw: np.ndarray, B: SimpleNamespace, slot: np.ndarray, cov: np.ndarray, train: np.ndarray, start: int = 0,
               extras: bool = True, sens: bool = False) -> tuple[dict, dict]:
    """Every rung of one base before the scalar step. fa / f_raw: the base forecast in the aligned frame / in the
    data's coordinates on the rows [start, B.end). Returns name -> ("al" | "raw", array on those rows) and the
    factors of `full` and `asset`."""
    rows = np.arange(start, B.end)
    sl = slot[rows]
    zc, zr = B.zt_al[rows], B.z_al[rows]
    sc_raw = B.frame.inv(zc, rows)                           # the clipped measurements in the data's coordinates
    pre = {"none": ("al", fa), "scalar": ("al", factor_scalar(fa, zc, sl)[0])}
    g_asset, d = factor_asset(f_raw, sc_raw, sl)
    pre["asset"] = ("raw", g_asset)
    g_full, k = factor_full(fa, zc, sl)
    pre["full"] = ("al", g_full)
    pre["full_chol"] = ("al", factor_chol(fa, zc, sl)[0])
    pre["full_corr"] = ("al", factor_corr(B.frame.fwd(g_asset, rows), zc, sl)[0])
    pre["full_noclip"] = ("al", factor_full(fa, zr, sl)[0])
    if extras:
        sd = np.sqrt(np.diag(cov[train].mean(0)))
        frames = {"raw": Frame(), "unit": Congruence(np.diag(1.0 / sd)), "white": Congruence(airm.invsqrtm(B.tf.mean))}
        for name, fr in frames.items():
            pre[f"full@{name}"] = ("raw", in_frame("full", fr, f_raw, sc_raw, sl, rows))
        pre["full_chol@raw"] = ("raw", in_frame("full_chol", frames["raw"], f_raw, sc_raw, sl, rows))
        pre["scalar@raw"] = ("raw", factor_scalar(f_raw, sc_raw, sl)[0])
        # one factor for all slots (not a time-of-day factor): the same half-life and prior in days
        per_day = int(np.max(slot)) + 1
        one, hl_all, prior_all = np.zeros_like(sl), HL * per_day, PRIOR * per_day
        pre["scalar_all"] = ("al", factor_scalar(fa, zc, one, hl_all, prior_all)[0])
        pre["asset_all"] = ("raw", factor_asset(f_raw, sc_raw, one, hl_all, prior_all)[0])
        pre["full_all"] = ("al", factor_full(fa, zc, one, hl_all, prior_all)[0])
    if sens:
        for hl in HL_SENS:
            pre[f"full@hl{hl:g}"] = ("al", factor_full(fa, zc, sl, hl)[0])
            pre[f"asset@hl{hl:g}"] = ("raw", factor_asset(f_raw, sc_raw, sl, hl)[0])
    return pre, {"K": k, "d": d, "rows": rows}


def finalize(pre: dict, B: SimpleNamespace, test: np.ndarray, start: int, kappa: bool, train: np.ndarray, per_day: int) -> tuple[dict, dict]:
    """The forecasts of the rungs on the test rows in the data's coordinates. kappa: with the bank's scalar step."""
    rows = np.arange(start, B.end)
    pos = test - start
    out, info = {}, {}
    nv = min(B.bank.val_days * per_day, len(train) // 3)
    val = train[-nv:] - start
    for name, (kind, g) in pre.items():
        if kappa:
            ga = g if kind == "al" else B.frame.fwd(g, rows)
            k, info[name] = kappa_step(B.bank, ga, B.z_al[rows], B.s[rows], val, per_day)
            out[name] = B.frame.inv(k[pos, None, None] * ga[pos], test)
        else:
            out[name] = B.frame.inv(g[pos], test) if kind == "al" else sym(g[pos])
    return out, info


def add_split(fin: dict) -> None:
    """The exact split of asset -> full: `av_fc` has the variances of `asset` and the correlations of `full`;
    `fv_bc` the variances of `full` and the correlations of the base."""
    fin["av_fc"] = recombine(fin["asset"], fin["full"])
    fin["fv_bc"] = recombine(fin["full"], fin["none"])


# ---------------------------------------------------------------------------------------------- directions (part 2)

def directions(cov_train: np.ndarray, roots: list[str] | None) -> tuple[np.ndarray, list[str], dict]:
    """Columns u of U (n, m) and their labels, from the arithmetic mean M of the training matrices:
    eig1..n   eigenvectors of M in correlation scale (u = D^-1 v, D the training volatilities), largest first
    out:<i>   the outright contract e_i
    pair:a-b  a hedged with b at the minimum-variance ratio of M: e_a - (M_ab / M_bb) e_b   (PAIRS present)
    res:<i>   asset i hedged with all the others: the i-th column of M^-1
    All normalised to unit length (the loss of a direction does not depend on its length)."""
    m = cov_train.mean(0)
    n = m.shape[0]
    roots = [str(i) for i in range(n)] if roots is None else list(roots)
    sd = np.sqrt(np.diag(m))
    w, v = np.linalg.eigh(m / np.outer(sd, sd))
    v = v[:, ::-1]
    cols = [v[:, k] / sd for k in range(n)]
    labels = [f"eig{k + 1}" for k in range(n)]
    cols += [np.eye(n)[i] for i in range(n)]
    labels += [f"out:{r}" for r in roots]
    for a, b in PAIRS:
        if a in roots and b in roots:
            i, j = roots.index(a), roots.index(b)
            u = np.zeros(n)
            u[i], u[j] = 1.0, -m[i, j] / m[j, j]
            cols.append(u)
            labels.append(f"pair:{a}-{b}")
    mi = np.linalg.inv(m)
    cols += [mi[:, i] for i in range(n)]
    labels += [f"res:{r}" for r in roots]
    u = np.stack(cols, 1)
    u = u / np.sqrt((u * u).sum(0))
    groups = {g: [i for i, lab in enumerate(labels) if lab.startswith(g)] for g in ("eig", "out:", "pair:", "res:")}
    return u, labels, {"groups": groups, "eigenvalues": w[::-1]}


def q_dir(f: np.ndarray, s: np.ndarray, u: np.ndarray) -> np.ndarray:
    """q(u) = s/f - log(s/f) - 1 with s = u'Su, f = u'Fu: (T, m) for the columns of u."""
    r = np.einsum("ik,tij,jk->tk", u, s, u) / np.einsum("ik,tij,jk->tk", u, f, u)
    return r - np.log(r) - 1.0


def logm_parts(k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """|log K| (the affine-invariant distance of K from I) and its three orthogonal parts (Frobenius norms; the
    squares add up): level |tr log K| / sqrt(n), the trace-free diagonal of log K, the off-diagonal of log K."""
    lg = airm.logm(sym(k))
    n = lg.shape[-1]
    dg = np.einsum("tii->ti", lg)
    tot = (lg * lg).sum((-1, -2))
    lev = dg.sum(-1) ** 2 / n
    d2 = (dg * dg).sum(-1)
    return np.sqrt(tot), np.sqrt(lev), np.sqrt(np.maximum(d2 - lev, 0.0)), np.sqrt(np.maximum(tot - d2, 0.0))


def correction_parts(f0: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The correction f0 -> g in asset coordinates: the affine-invariant distance d(f0, g) and the lengths of the
    three legs f0 -> c f0 (level: c the ratio of the geometric-mean eigenvalues) -> f1 (the variances of g, the
    correlations of f0) -> g (the rest: correlations)."""
    n = f0.shape[-1]
    logc = (np.linalg.slogdet(g)[1] - np.linalg.slogdet(f0)[1]) / n
    fc = np.exp(logc)[:, None, None] * f0
    f1 = recombine(g, f0)
    return airm.dist(f0, g), np.sqrt(n) * np.abs(logc), airm.dist(fc, f1), airm.dist(f1, g)


# ---------------------------------------------------------------------------------------------- one fold

def run_fold(cov: np.ndarray, slot: np.ndarray, fold, model, ctx=None, roots: list[str] | None = None, extras: bool = True,
             sens: bool = True, noadj: bool = True) -> dict:
    """Every rung on both bases for one fold. `model`: the frozen r3_rob_slot object
    (experiments.r3_rob_models.final(per_day)["r3_rob_slot"]). Returns
        final      name -> forecasts on the test rows; names `H:<rung>`, `B:<rung>`, `Hn:<rung>` (HAR without its own
                   time-of-day adjustment), `H:<rung>+k` (with the bank's scalar step)
        frozen     the frozen model's own forecasts on the test rows (its predict)
        kappa      name -> chosen half-life and cap of the scalar step
        ksize      per test row and base: |log K| and its level, trace-free diagonal and off-diagonal parts (frame of
                   the factor), and the correction none -> full in asset coordinates (distance; legs level,
                   variances, rest)
        dirs       (U, labels, groups) of `directions` for the fold"""
    from spdcov.riem_models import Ctx
    ctx = Ctx(cov, slot) if ctx is None else ctx
    per_day = ctx.per_day
    train, test = np.asarray(fold.train), np.asarray(fold.test)
    B = bank_fold(ctx, model, fold)
    final, kap, ksize = {}, {}, {}

    def one(tag, fa, f_raw, start, kappa, ext, sn, keep=None):
        pre, fac = base_rungs(fa, f_raw, B, slot, cov, train, start, ext, sn)
        if keep is not None:
            pre = {k: v for k, v in pre.items() if k in keep}
        fin, info = finalize(pre, B, test, start, kappa, train, per_day)
        if "asset" in fin and "full" in fin:
            add_split(fin)
        return pre, fac, fin, info

    def sizes(tag, pre, fac, start):
        pos = test - start
        kn = logm_parts(fac["K"][pos])
        f0 = B.frame.inv(pre["none"][1][pos], test)
        g = B.frame.inv(pre["full"][1][pos], test)
        ksize[tag] = np.stack(kn + correction_parts(f0, g), 1)

    # base B: the bank, aligned frame, scalar step on every rung
    rows = np.arange(0, B.end)
    pre, fac, fin, info = one("B", B.f_al, B.frame.inv(B.f_al, rows), 0, True, extras, False)
    final.update({f"B:{k}": v for k, v in fin.items()})
    kap.update({f"B:{k}": v for k, v in info.items()})
    sizes("B", pre, fac, 0)

    # base H: base_har_arith, no scalar step; then the same with it
    fh, start, coef = har_fold(cov, slot, fold, "matrix")
    rows = np.arange(start, B.end)
    fa = B.frame.fwd(fh[rows], rows)
    pre, fac, fin, _ = one("H", fa, fh[rows], start, False, extras, sens)
    fin["none"] = fh[test]                                   # exactly the frozen forecast (no round trip through the frame)
    add_split(fin)
    final.update({f"H:{k}": v for k, v in fin.items()})
    sizes("H", pre, fac, start)
    if extras:
        keep = ("none", "scalar", "asset", "full")
        fin, info = finalize({k: pre[k] for k in keep}, B, test, start, True, train, per_day)
        final.update({f"H:{k}+k": v for k, v in fin.items()})
        kap.update({f"H:{k}+k": v for k, v in info.items()})

    # the HAR without its own time-of-day adjustment
    if noadj:
        fn, start, _ = har_fold(cov, slot, fold, None)
        rows = np.arange(start, B.end)
        _, _, fin, _ = one("Hn", B.frame.fwd(fn[rows], rows), fn[rows], start, False, False, False, keep=("none", "scalar", "asset", "full"))
        fin["none"] = fn[test]
        add_split(fin)
        final.update({f"Hn:{k}": v for k, v in fin.items()})

    return {"final": final, "frozen": B.frozen, "kappa": kap, "ksize": ksize, "dirs": directions(cov[train], roots), "har_coef": coef,
            "bank_hl": B.bp["hl"], "bank_cap": B.bp["cap"]}


# ---------------------------------------------------------------------------------------------- part 3

def stein_mean(k: np.ndarray, nbar: np.ndarray, mean_logdet_n: float) -> float:
    """Mean Stein loss over a sample of F^(1/2) K F^(1/2) against S, from Nbar = mean of N_t = F_t^(-1/2) S_t F_t^(-1/2)
    and the mean of log det N_t:  tr(K^-1 Nbar) + log det K - mean log det N - n."""
    n = k.shape[0]
    return float(np.trace(np.linalg.solve(k, nbar)) + np.linalg.slogdet(k)[1] - mean_logdet_n - n)


def numeric_minimiser(f: np.ndarray, s: np.ndarray, x0: np.ndarray | None = None, max_iter: int = 20000) -> dict:
    """K minimising the mean Stein loss of F_t^(1/2) K F_t^(1/2) against S_t over the sample, found numerically and
    without the closed form: the loss is evaluated window by window (ev.loss_qlike of the corrected forecasts),
    K = expm(X) with X symmetric (n (n + 1) / 2 free parameters), L-BFGS-B with the analytic gradient in X
    obtained from dL/dK = K^-1 - K^-1 Nbar_K K^-1 pulled through the matrix exponential (Daleckii-Krein)."""
    from scipy.optimize import minimize
    from spdcov import evaluate as ev
    T, n = f.shape[:2]
    r, ir = rb._sym_roots(f)
    iu = np.triu_indices(n)
    wgt = np.where(iu[0] == iu[1], 1.0, 2.0)

    def unpack(x):
        m = np.zeros((n, n))
        m[iu] = x
        return m + np.triu(m, 1).T

    def fun(x):
        xm = unpack(x)
        u, p = np.linalg.eigh(xm)
        k = (p * np.exp(u)) @ p.T
        g = sym(r @ k @ r)
        loss = float(ev.loss_qlike(g, s).mean())
        ki = (p * np.exp(-u)) @ p.T
        nb = (ir @ s @ ir).mean(0)
        dk = ki - ki @ nb @ ki                               # dL/dK
        du = u[:, None] - u[None, :]
        eu = np.exp(u)
        de = eu[:, None] - eu[None, :]
        close = np.abs(du) < 1e-10
        phi = np.where(close, 0.5 * (eu[:, None] + eu[None, :]), de / np.where(close, 1.0, du))
        gx = p @ (phi * (p.T @ dk @ p)) @ p.T                # dL/dX
        return loss, wgt * gx[iu]

    start = np.zeros(len(iu[0])) if x0 is None else x0
    res = minimize(fun, start, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-10, "maxfun": 10 * max_iter})
    xm = unpack(res.x)
    u, p = np.linalg.eigh(xm)
    return {"K": (p * np.exp(u)) @ p.T, "loss": float(res.fun), "iterations": int(res.nit), "ok": bool(res.success), "message": str(res.message)}
