"""WITHDRAWN, NOT USED. Amendment A21 was withdrawn in full by the "A20/A21 note 2" of results/CONFIRMATION_PLAN_2.md
(2026-11-30): measure 1 failed its check on simulated data twice and is not neutral to the diagonal of the forecast,
measure 2 was withdrawn before any data. Nothing in this file is run on any period: experiments/o_trade.py does not
import it. The code is kept as the record of the checks (experiments/o_synth.py, tests/test_optbook.py); the figures
of measure 1 on the development period (results/o_options/trade/dev_first/a21_*.csv) are not a result. The file is
still one of the three whose bytes make the freeze hash.

What it was: a book of straddles sized with the forecast matrix (amendment A21): the mechanics, no data access. It
works on the trades of spdcov/optvar.py (A20).

The payoff of a hedged straddle on root i is its realised variance less the break-even b_i. For returns with
covariance F over a window cut into m intervals, the covariance of the realised variances of i and j is
2 F_ij^2 / m (rv_cov), so the risk matrix of the payoffs in units of b is proportional to

    Q = D^-1 (F o F) D^-1,   Q_ij = F_ij^2 / (b_i b_j)        (risk_matrix)

Measure 1 as changed by the A21 note (hedge_ratios): for every ordered pair (i, j) of roots of one group with both
straddles in the window, s_i - h s_j with s = payoff - (f / b - 1) (the model's own forecast f) and h = Q_ij / Q_jj;
its variance over the variance of s_i, pooled over pairs; models are compared on that ratio.
pair_variance is measure 1 as A21 was first written (on the payoff itself); it is kept for the simulated record.
Measure 2 (books, book_table) was WITHDRAWN by the A21 note before any data: the two functions are kept for the
simulated record of why and are NOT USED on real data (experiments/o_trade.py does not call them).
Bootstrap: that of A20 (days, 20-day blocks, 5,000 resamples, seed 0).

Arrays: W windows in time order (day, then slot), n roots; a NaN means "no straddle" or "no position".
The exact definitions and the points on which A21 is silent are listed in results/o_options/MECHANICS.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from spdcov import optvar as ov

GROUPS = {"equity": ("ES", "NQ", "RTY"), "metals": ("GC", "SI", "HG"), "fx": ("6E", "6J", "6B", "6A", "6C"),
          "grains": ("ZC", "ZS", "ZW"), "energy": ("CL", "NG"), "crypto": ("BTC", "ETH")}
NONE, STATIC = "none", "static"                 # no hedge (h = 0); h from the mean realised matrix of the earlier days
BASE = "har_matrix"                             # the model every other model is compared with
SING_TOL = 1e-10                                # Q is singular when the smallest eigenvalue of its correlation form is below this share of the largest
BOOKS = ("diag", "full")


# ------------------------------------------------------------------ the risk matrix

def risk_matrix(F, b, idx=None) -> np.ndarray:
    """Q = D^-1 (F o F) D^-1 of a forecast matrix F (.., n, n) and the break-even variances b (.., n), on the roots at
    positions `idx` when given. NaN where an input is missing or a b is not positive."""
    F, b = np.asarray(F, float), np.asarray(b, float)
    if idx is not None:
        idx = np.asarray(idx)
        F, b = F[..., idx, :][..., :, idx], b[..., idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(b > 0, b, np.nan)
        return F * F / (b[..., :, None] * b[..., None, :])


def rv_cov(F, m: int) -> np.ndarray:
    """Covariance of the realised variances (sums of m squared returns) of Gaussian returns with covariance F over
    the window: 2 F_ij^2 / m."""
    return 2.0 * np.asarray(F, float) ** 2 / m


def hedge_ratio(F, b, i, j) -> np.ndarray:
    """h = Q_ij / Q_jj = (F_ij / F_jj)^2 b_j / b_i for windows (W,), F (W, n, n), b (W, n). NaN where undefined."""
    F, b = np.asarray(F, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        h = (F[..., i, j] / F[..., j, j]) ** 2 * b[..., j] / b[..., i]
        return np.where(np.isfinite(h) & (b[..., i] > 0) & (b[..., j] > 0), h, np.nan)


def earlier_mean_matrix(C, slot, lookback: int = ov.LOOKBACK, min_days: int = ov.MIN_DAYS) -> np.ndarray:
    """For each window the mean of the realised matrices C (W, n, n) of the `lookback` earlier windows of the same
    slot (one window of a slot per day, in time order), NaN where fewer than `min_days` of them exist. A matrix with a
    missing entry is left out of the mean."""
    C, slot = np.asarray(C, float), np.asarray(slot)
    out = np.full(C.shape, np.nan)
    for s in np.unique(slot):
        rows = np.flatnonzero(slot == s)
        X = C[rows]
        ok = np.isfinite(X).all((1, 2))
        cs = np.concatenate([np.zeros((1,) + X.shape[1:]), np.cumsum(np.where(ok[:, None, None], X, 0.0), 0)])
        cn = np.concatenate([[0], np.cumsum(ok)])
        t = np.arange(len(rows))
        lo = np.maximum(t - lookback, 0)
        n = cn[t] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            m = (cs[t] - cs[lo]) / n[:, None, None]
        m[n < min_days] = np.nan
        out[rows] = m
    return out


def panel(table: pd.DataFrame, col: str, index: pd.DataFrame, roots, mask=None) -> np.ndarray:
    """(W, n) array of the column `col` of a long table (columns root, day, slot) on the windows of `index` (a table
    with day and slot, in time order) and the roots `roots`; NaN where there is no row or `mask` is false."""
    t = table if mask is None else table[np.asarray(mask, bool)]
    w = pd.MultiIndex.from_frame(index[["day", "slot"]]).get_indexer(pd.MultiIndex.from_frame(t[["day", "slot"]]))
    r = pd.Index(list(roots)).get_indexer(t["root"])
    out = np.full((len(index), len(roots)), np.nan)
    ok = (w >= 0) & (r >= 0)
    out[w[ok], r[ok]] = t[col].to_numpy(float)[ok]
    return out


def _day_pos(day):
    """Positions 0..T-1 of the windows' days (sorted) and T."""
    d = pd.Index(np.asarray(day))
    u = d.unique().sort_values()
    return u.get_indexer(d), len(u), u


def _weights(T: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, T): how many times each day is drawn in each resample of the block bootstrap of A20."""
    idx = ov.block_indices([T], block, n_boot, seed)
    return np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float)


# ------------------------------------------------------------------ measure 1: hedged pairs

def ordered_pairs(roots, groups=GROUPS) -> list:
    """(i, j, group) for every ordered pair of two different roots of one group, as positions in `roots`."""
    pos = {r: k for k, r in enumerate(roots)}
    return [(pos[a], pos[c], g) for g, members in groups.items() for a in members for c in members if a != c and a in pos and c in pos]


def hedged_payoffs(payoff, b, mats: dict, pairs: list) -> dict:
    """{hedge: (P, W)}: payoff_i - h payoff_j for every pair and window, h from each matrix of `mats` (hedge_ratio)
    and h = 0 for the hedge NONE. NaN where one of the two straddles is missing or h is not defined."""
    payoff, b = np.asarray(payoff, float), np.asarray(b, float)
    out = {k: np.full((len(pairs), len(payoff)), np.nan) for k in list(mats) + [NONE]}
    for p, (i, j, _) in enumerate(pairs):
        both = np.isfinite(payoff[:, i]) & np.isfinite(payoff[:, j])
        out[NONE][p] = np.where(both, payoff[:, i], np.nan)
        for k, F in mats.items():
            out[k][p] = np.where(both, payoff[:, i] - hedge_ratio(F, b, i, j) * payoff[:, j], np.nan)
    return out


def pair_variance(payoff, b, mats: dict, day, roots, groups=GROUPS, compare=None, base: str = BASE, block: int = ov.BLOCK,
                  n_boot: int = ov.N_BOOT, seed: int = ov.SEED) -> pd.DataFrame:
    """Measure 1 of A21 as first written (on the payoff itself; replaced by hedge_ratios, A21 note).

    payoff (W, n): profit of a long straddle before costs in units of b, NaN where the root has no straddle in the
    window; b (W, n); mats {name: (W, n, n)}: the forecast matrices of the models and, under STATIC, the mean realised
    matrix of the earlier days; day (W,); roots (n,).
    For a hedge k and a pair p = (i, j): e_k[p, t] = payoff_i[t] - h_k[p, t] payoff_j[t]. For two hedges k and ref the
    cells are the (pair, window) in which both are defined, and

        V_k = sum_p sum_t (e_k[p, t] - mean_t e_k[p, .])^2 / (number of cells),   ratio = V_k / V_ref

    with the mean of each pair taken over its cells. A ratio below 1: k leaves less variance than ref.
    compare: list of (k, ref); default every model against `base`, against NONE and against STATIC, and STATIC
    against NONE. Interval: 95% percentile of the ratio over resamples of the days (block bootstrap of A20; the pair
    means are recomputed in every resample).
    Rows: group ("all", then each group), hedge, ref, pairs, cells, var, var_ref, ratio, lo, hi."""
    pos, T, _ = _day_pos(day)
    pr = ordered_pairs(roots, groups)
    E = hedged_payoffs(payoff, b, mats, pr)
    models = [k for k in mats if k != STATIC]
    if compare is None:
        compare = [(k, base) for k in models if k != base and base in mats] + [(k, NONE) for k in models]
        compare += ([(k, STATIC) for k in models] + [(STATIC, NONE)]) if STATIC in mats else []
    Wb = _weights(T, block, n_boot, seed) if T else np.zeros((0, 0))
    one = np.ones((1, T))
    gname = np.array([g for _, _, g in pr], object)
    rows = []
    for k, ref in compare:
        ok = np.isfinite(E[k]) & np.isfinite(E[ref])
        ma, mr = _day_moments(E[k], ok, pos, T), _day_moments(E[ref], ok, pos, T)
        for scope in ["all"] + list(groups):
            sel = np.ones(len(pr), bool) if scope == "all" else gname == scope
            cells = int(ok[sel].sum())
            if not cells:
                continue
            va, vr = _pooled_ss(ma, sel, one)[0], _pooled_ss(mr, sel, one)[0]
            lo, hi = _interval(_pooled_ss(ma, sel, Wb), _pooled_ss(mr, sel, Wb))
            rows.append({"group": scope, "hedge": k, "ref": ref, "pairs": int((ok[sel].sum(1) > 0).sum()), "cells": cells, "var": va / cells,
                         "var_ref": vr / cells, "ratio": va / vr if vr > 0 else np.nan, "lo": lo, "hi": hi})
    return pd.DataFrame(rows, columns=["group", "hedge", "ref", "pairs", "cells", "var", "var_ref", "ratio", "lo", "hi"])


def _day_moments(e: np.ndarray, ok: np.ndarray, pos: np.ndarray, T: int):
    """Per pair and day: the number of cells `ok`, the sum and the sum of squares of e (P, W) over them."""
    P = len(e)
    n, s, q = np.zeros((P, T)), np.zeros((P, T)), np.zeros((P, T))
    for p in range(P):
        k = ok[p]
        v = e[p][k]
        n[p], s[p], q[p] = np.bincount(pos[k], minlength=T), np.bincount(pos[k], v, minlength=T), np.bincount(pos[k], v * v, minlength=T)
    return n, s, q


def _pooled_ss(mom, sel: np.ndarray, Wm: np.ndarray) -> np.ndarray:
    """For each row of day weights Wm (m, T): the sum over the pairs `sel` of the sum of squares of e about the pair's
    own mean, both taken over the pair's cells with those day weights."""
    n, s, q = (x[sel] for x in mom)
    N, S, Q2 = Wm @ n.T, Wm @ s.T, Wm @ q.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(N > 0, Q2 - S * S / np.where(N > 0, N, 1.0), 0.0).sum(1)


def _interval(num: np.ndarray, den: np.ndarray):
    """95% percentile interval of num / den over the resamples (NaN, NaN when no resample gives a number)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r = r[np.isfinite(r)]
    return (float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))) if len(r) else (float("nan"), float("nan"))


def surprise(payoff, f, b) -> np.ndarray:
    """s = payoff - (f / b - 1): the payoff of a long straddle in units of b less what the model expects of it (its
    forecast variance f against the break-even b). NaN where an input is missing or b is not positive."""
    payoff, f, b = np.asarray(payoff, float), np.asarray(f, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, payoff - (f / b - 1.0), np.nan)


def hedge_ratios(payoff, f: dict, b, mats: dict, day, roots, static=None, groups=GROUPS, base: str = BASE, block: int = ov.BLOCK,
                 n_boot: int = ov.N_BOOT, seed: int = ov.SEED) -> pd.DataFrame:
    """Measure 1 of A21 as changed by the A21 note.

    payoff (W, n): profit of a long straddle before costs in units of b (NaN: no straddle); b (W, n); f {model: (W, n)}
    the model's forecast variances; mats {model: (W, n, n)} its forecast matrices; static (W, n, n): the mean realised
    matrix of the earlier days (earlier_mean_matrix), or None; day (W,); roots (n,).

    For a model m: s = surprise(payoff, f_m, b). For an ordered pair p = (i, j) of one group and a window t:
        u[p, t] = s_i[t],   e[p, t] = s_i[t] - h[p, t] s_j[t],   h = Q_ij / Q_jj from the model's matrix (hedge_ratio).
    The cells of m are the (p, t) in which both straddles exist, both forecasts exist and h is defined. With
        SS(x) = sum over pairs p of the sum over the cells t of p of (x[p, t] - mean of x[p, .] over the cells of p)^2,
    the figure of the model is  ratio = SS(e) / SS(u): the variance of s_i - h s_j over the variance of s_i, every pair
    about its own mean, the pairs weighted by their number of cells. Below 1: the hedge leaves less variance.
    static: the same with h from `static` and the model's own s, on the cells of m in which that h is defined too;
    ratio_s: the model's ratio on those cells; vs_static = ratio_s / static.
    vs_base: the model's ratio over the ratio of `base`, both on the cells common to the two models.
    Intervals (lo, hi after each figure): 95% percentile over resamples of the days (block bootstrap of A20; every
    pair mean recomputed in every resample).
    Rows: group ("all", then each group), model; columns pairs, cells, var_s (SS(u) / cells), ratio, cells_static,
    static, ratio_s, vs_static, cells_base, vs_base, each figure with _lo and _hi."""
    payoff, b = np.asarray(payoff, float), np.asarray(b, float)
    pos, T, _ = _day_pos(day)
    pr = ordered_pairs(roots, groups)
    gname = np.array([g for _, _, g in pr], object)
    Wb = _weights(T, block, n_boot, seed) if T else np.zeros((0, 0))
    one = np.ones((1, T))
    E = {}
    for m in mats:
        hp = hedged_payoffs(surprise(payoff, f[m], b), b, {m: mats[m], **({STATIC: static} if static is not None else {})}, pr)
        E[m] = {"u": hp[NONE], "e": hp[m], "st": hp.get(STATIC)}
    cols = ["group", "model", "pairs", "cells", "var_s"] + [c + s for c in ("ratio", "static", "ratio_s", "vs_static", "vs_base") for s in ("", "_lo", "_hi")]
    cols[cols.index("static"):cols.index("static")] = ["cells_static"]
    cols[cols.index("vs_base"):cols.index("vs_base")] = ["cells_base"]

    def fig(num, den, sel):
        """num / den and its interval, each given as (array, cells)."""
        a, r = _day_moments(num[0], num[1], pos, T), _day_moments(den[0], den[1], pos, T)
        x, y = _pooled_ss(a, sel, one)[0], _pooled_ss(r, sel, one)[0]
        return (x / y if y > 0 else float("nan")), _pooled_ss(a, sel, Wb), _pooled_ss(r, sel, Wb), y

    rows = []
    for scope in ["all"] + list(groups):
        sel = np.ones(len(pr), bool) if scope == "all" else gname == scope
        for m in mats:
            ok = np.isfinite(E[m]["e"])
            cells = int(ok[sel].sum())
            if not cells:
                continue
            row = {"group": scope, "model": m, "pairs": int((ok[sel].sum(1) > 0).sum()), "cells": cells}
            row["ratio"], bn, bd, ssu = fig((E[m]["e"], ok), (E[m]["u"], ok), sel)
            row["var_s"] = ssu / cells
            row["ratio_lo"], row["ratio_hi"] = _interval(bn, bd)
            oks = ok & np.isfinite(E[m]["st"]) if E[m]["st"] is not None else np.zeros_like(ok)
            row["cells_static"] = int(oks[sel].sum())
            if row["cells_static"]:
                row["static"], sn, sd, _ = fig((E[m]["st"], oks), (E[m]["u"], oks), sel)
                row["static_lo"], row["static_hi"] = _interval(sn, sd)
                row["ratio_s"], mn, md, _ = fig((E[m]["e"], oks), (E[m]["u"], oks), sel)
                row["ratio_s_lo"], row["ratio_s_hi"] = _interval(mn, md)
                row["vs_static"] = row["ratio_s"] / row["static"] if row["static"] > 0 else float("nan")
                with np.errstate(invalid="ignore", divide="ignore"):
                    row["vs_static_lo"], row["vs_static_hi"] = _interval(mn / md, sn / sd)
            if base in mats:
                okb = ok & np.isfinite(E[base]["e"])
                row["cells_base"] = int(okb[sel].sum())
                if row["cells_base"]:
                    rm, mn, md, _ = fig((E[m]["e"], okb), (E[m]["u"], okb), sel)
                    rb, xn, xd, _ = fig((E[base]["e"], okb), (E[base]["u"], okb), sel)
                    row["vs_base"] = rm / rb if rb > 0 else float("nan")
                    with np.errstate(invalid="ignore", divide="ignore"):
                        row["vs_base_lo"], row["vs_base_hi"] = _interval(mn / md, xn / xd)
            rows.append(row)
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------ measure 2: the book
# WITHDRAWN by the A21 note (2026-11-30) before any data. Not used on real data; kept, with its tests, as the record
# of the simulated check that led to the withdrawal (experiments/o_synth.py, world C).

def books(z, F, b, tol: float = SING_TOL) -> dict:
    """NOT USED on real data (measure 2 is withdrawn). The two books of every window. z (W, n): the positions of A20 (NaN: no position); F (W, n, n); b (W, n).

    On the roots S with a position: Q = risk_matrix(F, b, S); diag: w = z / diag(Q); full: w = Q^-1 z; each divided
    by sqrt(w' Q w), so that both have the predicted risk 1 under the full Q. Nothing is added to Q: when the smallest
    eigenvalue of its correlation form is not above `tol` times the largest, the window has no book ("singular").
    Returns {"diag", "full": (W, n) with NaN outside S or where there is no book, "status": (W,) "ok", "none" (no root
    has a position), "no_matrix" (F or b missing on S), "singular", "zero" (a book with no predicted risk), "roots":
    (W,) the number of roots in the book}."""
    z, F, b = np.asarray(z, float), np.asarray(F, float), np.asarray(b, float)
    W, n = z.shape
    out = {k: np.full((W, n), np.nan) for k in BOOKS}
    status, roots = np.full(W, "ok", object), np.zeros(W, int)
    for t in range(W):
        S = np.flatnonzero(np.isfinite(z[t]))
        if not len(S):
            status[t] = "none"
            continue
        Q = risk_matrix(F[t], b[t], S)
        d = np.sqrt(np.diag(Q)) if np.isfinite(Q).all() else np.array([np.nan])
        if not (np.isfinite(d).all() and (d > 0).all()):
            status[t] = "no_matrix"
            continue
        R = Q / np.outer(d, d)
        ev = np.linalg.eigvalsh(R)
        if not (np.isfinite(ev).all() and ev[0] > tol * ev[-1]):
            status[t] = "singular"
            continue
        zt = z[t, S]
        w = {"diag": zt / d ** 2, "full": np.linalg.solve(R, zt / d) / d}
        risk = {k: float(v @ Q @ v) for k, v in w.items()}
        if not all(np.isfinite(x) and x > 0 for x in risk.values()):
            status[t] = "zero"
            continue
        for k in BOOKS:
            out[k][t, S] = w[k] / np.sqrt(risk[k])
        roots[t] = len(S)
    out["status"], out["roots"] = status, roots
    return out


def book_table(z: dict, payoff, cost, F: dict, b, day, pairs=None, ann: float = ov.ANN, block: int = ov.BLOCK, n_boot: int = ov.N_BOOT,
               seed: int = ov.SEED, common: bool = True, tol: float = SING_TOL):
    """NOT USED on real data: measure 2 of A21, withdrawn by the A21 note.

    z {model: (W, n)}: the model's positions of A20 (NaN: none); F {model: (W, n, n)}; payoff, cost (W, n): profit of a
    long straddle before costs and cost of one straddle, in units of b; b (W, n); day (W,).
    Per window and model the books `diag` and `full` (books) on the roots with a position, a payoff and a cost. Profit
    of a window: sum_i w_i payoff_i before costs, less sum_i |w_i| cost_i after. Daily sum over the windows of the day;
    a day without a book counts as zero; with `common` the days start on the first day on which every model has a
    book. Sharpe ratios as in A20 (ov.sharpe).
    pairs: list of ((model, book), (model, book)); default `full` less `diag` for every model and `full` of r3_rob_slot
    less `full` of har_matrix when both are there.

    Returns (stats, paired, status, daily): stats rows (model, book): windows, days, roots (mean number in a book),
    mean_gross and mean_net (per day), sharpe_gross, sharpe_net; paired rows a, b, stat, diff, lo, hi (95% percentile
    interval of the block bootstrap over days); status: windows by status for each model; daily: days x (model, book,
    gross / net)."""
    payoff, cost = np.asarray(payoff, float), np.asarray(cost, float)
    pos, T, days = _day_pos(day)
    have = np.isfinite(payoff) & np.isfinite(cost)
    series, st, nroots, okw = {}, {}, {}, {}
    for m in z:
        bk = books(np.where(have, np.asarray(z[m], float), np.nan), F[m], b, tol)
        ok = bk["status"] == "ok"
        st[m], okw[m], nroots[m] = pd.Series(bk["status"]).value_counts(), ok, bk["roots"][ok].mean() if ok.any() else np.nan
        for k in BOOKS:
            g = np.where(ok, np.nansum(bk[k] * payoff, 1), 0.0)
            c = np.where(ok, np.nansum(np.abs(bk[k]) * cost, 1), 0.0)
            series[(m, k, "gross")], series[(m, k, "net")] = np.bincount(pos, g, minlength=T), np.bincount(pos, g - c, minlength=T)
    first = max([pos[okw[m]].min() if okw[m].any() else T for m in z], default=0) if common else 0
    keep = np.arange(first, T)
    daily = pd.DataFrame({k: v[keep] for k, v in series.items()}, index=days[keep])
    daily.columns = pd.MultiIndex.from_tuples(daily.columns, names=["model", "book", "kind"])
    rows = []
    for m in z:
        for k in BOOKS:
            g, nt = daily[(m, k, "gross")].to_numpy(), daily[(m, k, "net")].to_numpy()
            rows.append({"model": m, "book": k, "windows": int((okw[m] & (pos >= first)).sum()), "days": len(keep), "roots": nroots[m],
                         "mean_gross": g.mean() if len(g) else np.nan, "mean_net": nt.mean() if len(nt) else np.nan,
                         "sharpe_gross": ov.sharpe(g, ann), "sharpe_net": ov.sharpe(nt, ann)})
    stats = pd.DataFrame(rows).set_index(["model", "book"])
    if pairs is None:
        pairs = [((m, "full"), (m, "diag")) for m in z]
        if "r3_rob_slot" in z and BASE in z:
            pairs.append((("r3_rob_slot", "full"), (BASE, "full")))
    out = []
    if len(keep) > 1:
        idx = ov.block_indices([len(keep)], block, n_boot, seed)

        def sh(x):
            y = x[idx]
            with np.errstate(invalid="ignore", divide="ignore"):
                return y.mean(1) / y.std(1) * np.sqrt(ann)

        for a, c in pairs:
            for kind in ("gross", "net"):
                xa, xc = daily[a + (kind,)].to_numpy(), daily[c + (kind,)].to_numpy()
                lo, hi = np.nanquantile(sh(xa) - sh(xc), [0.025, 0.975])
                out.append({"a": f"{a[0]} {a[1]}", "b": f"{c[0]} {c[1]}", "stat": "sharpe_" + kind, "diff": ov.sharpe(xa, ann) - ov.sharpe(xc, ann),
                            "lo": float(lo), "hi": float(hi)})
    paired = pd.DataFrame(out, columns=["a", "b", "stat", "diff", "lo", "hi"])
    status = pd.DataFrame(st).T.fillna(0).astype(int)
    status.index.name = "model"
    return stats, paired, status, daily
