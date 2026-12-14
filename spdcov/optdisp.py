"""Index against sectors, a correlation trade (amendment A22 of results/CONFIRMATION_PLAN_2.md, Part 2): the mechanics,
no data access. Built on spdcov/optvar.py (the frozen code of A20: imported, never edited).

The trade of one window: long the index straddle, one unit of dollar gamma; short the straddle of each sector i of the
short leg, w_i^2 units of dollar gamma; all options of one expiry; every leg delta-hedged with its own fund every five
minutes at its implied volatility of the start; closed at the end of the window. In units of variance

    payoff = p_I - sum_{i in leg} w_i^2 p_i        p: profit of one long hedged straddle over its dollar gamma (optvar)
    B      = b_I - sum_{i in leg} w_i^2 b_i        b: the straddle's implied variance over the window (optvar)
    cost   = c_I + sum_{i in leg} w_i^2 c_i        c: cost of one straddle over its dollar gamma (optvar)

so that the payoff is, to hedging error, the realised cross term less the implied one, B. Signal of a model with the
forecast matrix F: f = w' F w - sum_{i in leg} w_i^2 F_ii against B; z by the class rule of the A20 note.

Two sets of rules are built. The defaults of the functions are A22 as first written: x = log(f / B), profit in units
of B, f and B on the sectors quoted at both ends (unit "B", signal "log", signal_leg "both"). The A22 note adopted
(unit "bI", signal "diff", signal_leg "start"): x = (f - B) / b_I; profit and costs in units of b_I; f and B on the
sectors quoted two-sided at the start with a spread of at most 25% of the mid, the two-thirds rule on that leg, the
payoff on those of them that can be closed at the end (the others are left out of the payoff and counted); a window
without an index quote at the end is dropped for every signal. The driver (experiments/d_trade.py) runs the adopted
rules; the first set is kept for the comparison on the simulated market (experiments/d_synth.py).

Parts: (1) matrices: cross term, `var-only`, mean of the earlier days; (2) the common expiry; (3) the legs (optvar's
quote_table / window_table per fund; start_terms); (4) one row per window: leg, B, payoff, cost; (5) signals; (6)
per-trade table and the statistics of a period. Measures: optvar's (measures, measures_by, paired_table) on the
per-trade table. Every point on which A22 is silent, and the choice made here, is listed in
results/d_dispersion/MECHANICS.md.

Conventions as in optvar: variances per window, not annualised; NaN is "not defined"; stamps are whole minutes.
The trade day and the expiry day are calendar days of zone TZ (New York).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from spdcov import optvar as ov

INDEX = "SPY"
SECTORS = ["XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC"]
TZ = "America/New_York"
MIN_WEIGHT = 2.0 / 3.0                          # the short leg must hold this share of the weight (sum of |w_i|)
EPS = 1e-9                                      # slack of that comparison
VARONLY = "_varonly"                            # suffix of a model's `var-only` signal
TRADE = "DISP"                                  # the `root` of the trade in a per-trade table (one trade per window)
UNITS = ("B", "bI")                             # profit in units of B (A22 as written) or of b_I
SIGNALS = ("log", "diff")                       # x = log(f / B) (A22 as written) or (f - B) / b_I
LEGS = ("both", "start")                        # the leg of the signal: sectors quoted at both ends (as written) or at the start


# ------------------------------------------------------------------ 1. matrices

def cross_term(M, w, leg=None):
    """w' M w - sum_{i in leg} w_i^2 M_ii for matrices M (..., n, n) and weights w (..., n). `leg` (..., n) boolean:
    the sectors of the short leg (default: all, which gives the sum over i != j of w_i w_j M_ij). A sector that is not
    in the leg keeps its own-variance term, as the index straddle does."""
    M, w = np.asarray(M, float), np.asarray(w, float)
    own = w ** 2 * np.einsum("...ii->...i", M)
    if leg is not None:
        own = np.where(np.asarray(leg, bool), own, 0.0)
    return np.einsum("...i,...ij,...j->...", w, M, w) - own.sum(-1)


def avg_corr(M, w):
    """A22's average correlation of M under w: the cross term over sum_{i != j} w_i w_j sqrt(M_ii M_jj)."""
    M, w = np.asarray(M, float), np.asarray(w, float)
    s = w * np.sqrt(np.einsum("...ii->...i", M))
    with np.errstate(invalid="ignore", divide="ignore"):
        return cross_term(M, w) / (s.sum(-1) ** 2 - (s ** 2).sum(-1))


def var_only(F, Cbar):
    """The variances of F with the correlations of Cbar (both (..., n, n)); NaN where a variance of either is not
    positive or Cbar is missing."""
    F, Cbar = np.asarray(F, float), np.asarray(Cbar, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        d, s = np.sqrt(np.einsum("...ii->...i", F)), np.sqrt(np.einsum("...ii->...i", Cbar))
        return Cbar / (s[..., :, None] * s[..., None, :]) * (d[..., :, None] * d[..., None, :])


def earlier_mean_matrix(C, slot, lookback: int = ov.LOOKBACK, min_days: int = ov.MIN_DAYS) -> np.ndarray:
    """For each window t of a series (C (T, n, n) in time order, `slot` (T,)): the mean of C over the `lookback`
    earlier windows of the same slot (the earlier days of the slot); NaN where fewer than `min_days` of them exist."""
    C, slot = np.asarray(C, float), np.asarray(slot)
    out = np.full(C.shape, np.nan)
    for k in np.unique(slot):
        rows = np.flatnonzero(slot == k)
        v = ov._earlier(C[rows], lookback)                       # (Tk, n, n, lookback), NaN where there is no such row
        n = np.isfinite(v).all(axis=(1, 2)).sum(-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(v, -1)
        out[rows] = np.where((n >= min_days)[:, None, None], m, np.nan)
    return out


def weight_share(w, leg) -> np.ndarray:
    """Share of the weight held by the sectors of the leg: sum of |w_i| over the leg over the sum over all sectors
    (a negative weight counts with its size: the leg holds w_i^2 of that sector whatever the sign)."""
    a = np.abs(np.asarray(w, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.asarray(leg, bool), a, 0.0).sum(-1) / a.sum(-1)


# ------------------------------------------------------------------ 2. the common expiry

def _sorted(windows: pd.DataFrame, w):
    """The windows in (day, slot) order with the weights in the same order, and the permutation used."""
    if windows.duplicated(["day", "slot"]).any():
        raise ValueError("more than one row for a day and slot")
    order = np.lexsort((windows["slot"].to_numpy(), pd.factorize(windows["day"], sort=True)[0]))
    w = np.asarray(w, float)
    if w.shape[0] != len(windows):
        raise ValueError("one row of weights per window")
    return windows.iloc[order].reset_index(drop=True), w[order], order


def common_expiry(defs: pd.DataFrame, windows: pd.DataFrame, w, sectors, tz: str = TZ, min_weight: float = MIN_WEIGHT) -> pd.DataFrame:
    """The expiry day of each trade day: "the sectors' nearest expiry after the session".

    defs: the options listed (root, day, expiry); windows: day, end (or session_end), one row per window; w (N, n):
    the weights of each window (those of the day's first window are used). For each day the expiry days (calendar date
    in zone `tz` of an expiry stamp strictly after the day's session end) of the sectors are taken in order, and the
    first one that is listed for sectors holding at least `min_weight` of the weight is the day's expiry: an earlier
    day that only a few sectors list could never be traded. Returns one row per day: day, expiry_day (days since
    1970-01-01; ov.NAT when there is none), share (weight of the sectors that list it), sectors (how many), first_day
    and first_share (the earliest expiry day listed by any sector, and its weight)."""
    dcode, days = pd.factorize(windows["day"])
    D = len(days)
    first = np.full(D, -1, np.int64)
    first[dcode[::-1]] = np.arange(len(dcode))[::-1]
    a = np.abs(np.asarray(w, float)[first])
    with np.errstate(invalid="ignore", divide="ignore"):
        a = a / a.sum(1, keepdims=True)
    sess = np.full(D, ov.NAT, np.int64)
    np.maximum.at(sess, dcode, ov._ns(windows["session_end"] if "session_end" in windows.columns else windows["end"]))
    sectors = list(sectors)
    d = defs.loc[defs["root"].isin(sectors), ["root", "day", "expiry"]].drop_duplicates()
    di, si, e_ns = pd.Index(days).get_indexer(d["day"]), pd.Index(sectors).get_indexer(d["root"]), ov._ns(d["expiry"])
    keep = (di >= 0) & (e_ns != ov.NAT)
    keep[keep] &= e_ns[keep] > sess[di[keep]]
    t = pd.DataFrame({"d": di[keep], "e": ov._local_day(e_ns[keep], tz), "s": si[keep]}).drop_duplicates()
    t["a"] = a[t["d"].to_numpy(), t["s"].to_numpy()] if len(t) else 0.0
    g = t.groupby(["d", "e"], sort=True).agg(share=("a", "sum"), n=("s", "size")).reset_index()
    out = pd.DataFrame({"day": days, "expiry_day": np.full(D, ov.NAT, np.int64), "share": np.nan, "sectors": 0,
                        "first_day": np.full(D, ov.NAT, np.int64), "first_share": np.nan})
    f1 = g.drop_duplicates("d")
    ok = g[g["share"].to_numpy() >= min_weight - EPS].drop_duplicates("d")
    out.loc[f1["d"].to_numpy(), "first_day"], out.loc[f1["d"].to_numpy(), "first_share"] = f1["e"].to_numpy(), f1["share"].to_numpy()
    rows = ok["d"].to_numpy()
    out.loc[rows, "expiry_day"], out.loc[rows, "share"], out.loc[rows, "sectors"] = ok["e"].to_numpy(), ok["share"].to_numpy(), ok["n"].to_numpy()
    return out


def keep_expiry(t: pd.DataFrame, chosen: pd.DataFrame, tz: str = TZ) -> pd.DataFrame:
    """The rows of a table with `day` and `expiry` whose expiry falls on the day's chosen expiry day (common_expiry)."""
    di = pd.Index(chosen["day"]).get_indexer(t["day"])
    ch = chosen["expiry_day"].to_numpy(np.int64)
    ok = di >= 0
    e = ov._local_day(ov._ns(t["expiry"]), tz) if len(t) else np.zeros(0, np.int64)
    ok[ok] &= (ch[di[ok]] != ov.NAT) & (e[ok] == ch[di[ok]])
    return t[ok].reset_index(drop=True)


# ------------------------------------------------------------------ 3. the legs

def fund_windows(windows: pd.DataFrame, funds) -> pd.DataFrame:
    """The window table of optvar: every window once for every fund (`root`)."""
    cols = [c for c in ("day", "slot", "start", "end", "session_end") if c in windows.columns]
    return pd.concat([windows[cols].assign(root=f) for f in funds], ignore_index=True)


def leg_stage(windows: pd.DataFrame, quotes, fut, w, sectors, index: str = INDEX, defs: pd.DataFrame | None = None, price: bool = True,
              hedge_every: int = ov.HEDGE_EVERY, max_stale: int | None = ov.MAX_STALE, tz: str = TZ, min_weight: float = MIN_WEIGHT):
    """The straddle of every fund in every window, all of the day's common expiry.

    windows: day, slot, start, end (optional session_end), one row per window; w (N, n) in the order of `sectors`.
    quotes, fut, defs: the tables of optvar.window_table with the funds as `root` (quotes and defs need `day`); `fut`
    is the fund's own quote by minute. The options of every fund are narrowed to the day's common expiry day
    (common_expiry) and optvar then chooses, per fund, the strike nearest the fund's mid at the start of the window
    and reads the quotes as in A20 (standing quotes, the stub-quote rules).
    price=True: optvar.window_table (the hedged straddle of each fund); price=False: optvar.quote_table, which
    computes no implied volatility, no break-even variance and no payoff.
    Returns (legs, chosen): optvar's table, one row per fund and window, and the table of common_expiry."""
    quotes, fut = ov._stack(quotes), ov._stack(fut)
    if defs is None:
        defs = quotes[["root", "day", "expiry", "strike", "cp"]].drop_duplicates()
    funds = list(sectors) + [index]
    chosen = common_expiry(defs, windows, w, sectors, tz, min_weight)
    defs_c = keep_expiry(defs[defs["root"].isin(funds)], chosen, tz)
    quotes_c = keep_expiry(quotes[quotes["root"].isin(funds)], chosen, tz)
    fw = fund_windows(windows, funds)
    if price:
        legs = ov.window_table(fw, quotes_c, fut, defs_c, 0.0, hedge_every, max_stale, tz)
    else:
        legs = ov.quote_table(fw, quotes_c, fut, defs_c, max_stale, tz)
    return legs, chosen


def start_terms(legs: pd.DataFrame, r: float = 0.0) -> pd.DataFrame:
    """What the trade needs at the START of each window, added to a table of optvar.quote_table, and nothing of its
    outcome: T0 and win_years (calendar years to the expiry and of the window), iv0 (Black-76 implied volatility of the
    straddle's mid at the start on the fund's mid), dollar_gamma ((1/2) Gamma S^2 at iv0), b = iv0^2 win_years, and
    cost_opt_var: half the straddle's quoted spread at the start plus half at the end, over the dollar gamma (the
    option part of the cost of a round trip in units of variance; the hedge's part needs the path and is not here).
    The same numbers as optvar.hedged_straddle gives for these keys. No mid at the end, no hedge and no payoff is
    computed, and the fund's price is read at the start only."""
    out = legs.copy()
    s_ns, e_ns, x_ns = ov._ns(out["start"]), ov._ns(out["end"]), ov._ns(out["expiry"])
    T0, T1 = ov._years(s_ns, x_ns), ov._years(e_ns, x_ns)
    S0, K, mid0 = out["S0"].to_numpy(float), out["strike"].to_numpy(float), out["mid0"].to_numpy(float)
    with np.errstate(all="ignore"):
        iv0 = ov.implied_vol(mid0, S0, K, T0, "straddle", r)
        dg = 0.5 * ov.straddle_gamma(S0, K, T0, iv0, r) * S0 ** 2
        dg = np.where(dg > 0, dg, np.nan)
        out["T0"], out["win_years"], out["iv0"], out["dollar_gamma"], out["b"] = T0, T0 - T1, iv0, dg, iv0 ** 2 * (T0 - T1)
        out["cost_opt_var"] = 0.5 * (out["spread0"].to_numpy(float) + out["spread1"].to_numpy(float)) / dg
    return out


# ------------------------------------------------------------------ 4. one row per window

def trade_windows(legs: pd.DataFrame, windows: pd.DataFrame, w, sectors, index: str = INDEX, min_weight: float = MIN_WEIGHT,
                  tz: str = TZ, signal_leg: str = "both"):
    """The trade of each window from the legs. `windows` in (day, slot) order, w (N, n) aligned with it.

    `leg0`, the leg known at the start: the sectors whose straddle has a two-sided quote at the start with a spread of
    at most 25% of the mid (and, when the table has them, an implied volatility and a dollar gamma). `leg`, the leg
    that can be closed: the sectors of leg0 whose straddle's status in the leg table is "ok", that is with a two-sided
    quote at the end and a spread there of at most 50% of the mid (and, when priced, a fund quote). The payoff, the
    cost and B are on `leg`; B0 is B on leg0; B_signal is the B of the signal: B (signal_leg "both", A22 as written)
    or B0 ("start", the A22 note). not_closed: the sectors of leg0 that are not in leg.
    Status of a window, the first of: no_weights; no_expiry (no common expiry on the day); index_<status> (the index
    straddle is not "ok", at either end); thin_leg (the signal's leg holds less than `min_weight` of the weight: leg
    for "both", leg0 for "start"); else "ok".
    From quotes alone (legs of optvar.quote_table) the table stops there. With the terms of the start (start_terms, or
    priced legs) it adds b_I, B, B0, B_signal, sum_w2b, implied_corr (B over sum_{i != j} w_i w_j sqrt(b_i b_j), full
    legs only), T0 and iv0 of the index and cost_opt (the option half-spreads of the index and of `leg` over their
    dollar gammas, weighted). When the legs are priced (optvar.window_table) it adds payoff, cost and rvx_hedge (the
    realised cross term on the hedge grid: the index's realised variance as hedged less sum_{leg} w_i^2 the sector's).
    Returns (win, arr): the table and the arrays leg, leg0 (N, n), index0 (N,; the index straddle passes the start
    rules), status (N, n + 1; the index last) and, when they exist, b, pnl_var, cost_var (N, n + 1)."""
    if signal_leg not in LEGS:
        raise ValueError(f"signal_leg must be one of {LEGS}")
    sectors = list(sectors)
    funds, n, N = sectors + [index], len(sectors), len(windows)
    w = np.asarray(w, float)
    key = pd.MultiIndex.from_arrays([windows["day"].to_numpy(), windows["slot"].to_numpy()])
    pos = key.get_indexer(pd.MultiIndex.from_arrays([legs["day"].to_numpy(), legs["slot"].to_numpy()]))
    col = pd.Index(funds).get_indexer(legs["root"])
    if (pos < 0).any() or (col < 0).any():
        raise ValueError("a leg row belongs to no window or fund")

    def grid(c, fill=np.nan, dtype=float):
        a = np.full((N, n + 1), fill, dtype)
        a[pos, col] = legs[c].to_numpy(dtype=dtype) if dtype is not None else legs[c].to_numpy()
        return a

    st = grid("status", "missing", object)
    S0, mid0, spr0 = grid("S0"), grid("mid0"), grid("spread0")
    with np.errstate(invalid="ignore"):
        start_ok = np.isfinite(S0) & np.isfinite(mid0) & ~(spr0 > ov.WIDE_START * mid0)
    has_b, priced = "b" in legs.columns, "pnl_var" in legs.columns
    if has_b:
        b, dg, iv = grid("b"), grid("dollar_gamma"), grid("iv0")
        start_ok &= np.isfinite(b) & np.isfinite(dg)
        # quotes with the terms of the start: a straddle without an implied volatility or a gamma is not "ok" (priced legs say so themselves)
        st = np.where((st == "ok") & ~np.isfinite(iv), "bad_iv", np.where((st == "ok") & ~np.isfinite(dg), "no_gamma", st)).astype(object)
    ok = st == "ok"
    leg, leg0 = ok[:, :n], start_ok[:, :n]
    share, share0 = weight_share(w, leg), weight_share(w, leg0)
    e_ns = np.full((N, n + 1), ov.NAT, np.int64)
    e_ns[pos, col] = ov._ns(legs["expiry"])
    exp_ns = np.where(e_ns[:, n] != ov.NAT, e_ns[:, n], e_ns.max(1))
    cls, primary = ov._expiry_class(ov._ns(windows["start"]), exp_ns, tz, ov.CLASS_MAX)
    status = np.full(N, "ok", object)
    with np.errstate(invalid="ignore"):
        status[~((share if signal_leg == "both" else share0) >= min_weight - EPS)] = "thin_leg"
    bad = ~ok[:, n]
    if bad.any():
        status[bad] = np.array(["index_" + str(s) for s in st[bad, n]], object)
    status[(st == "no_expiry").all(1)] = "no_expiry"
    status[~np.isfinite(w).all(1)] = "no_weights"
    win = windows.reset_index(drop=True).copy()
    win["expiry"], win["cls"], win["primary"], win["status"], win["signal_leg"] = ov._stamp(exp_ns), cls, primary, status, signal_leg
    win["leg_n"], win["leg_share"], win["leg0_n"], win["leg0_share"] = leg.sum(1), share, leg0.sum(1), share0
    win["not_closed"] = (leg0 & ~leg).sum(1)
    arr = {"leg": leg, "leg0": leg0, "index0": start_ok[:, n], "status": st}
    if has_b:
        w2 = w ** 2
        part = lambda v, members: np.where(members, w2 * v[:, :n], 0.0).sum(1)
        bI = b[:, n]
        win["bI"], win["sum_w2b"] = bI, part(b, leg)
        win["B"], win["B0"] = bI - part(b, leg), bI - part(b, leg0)
        win["B_signal"] = win["B"] if signal_leg == "both" else win["B0"]
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(leg, w * np.sqrt(b[:, :n]), 0.0)
            win["implied_corr"] = np.where(leg.all(1), win["B"].to_numpy() / (s.sum(1) ** 2 - (s ** 2).sum(1)), np.nan)
            co = grid("cost_opt_var") if "cost_opt_var" in legs.columns else grid("cost_opt") / dg
        win["T0"], win["iv0_index"], win["cost_opt"] = grid("T0")[:, n], iv[:, n], co[:, n] + part(co, leg)
        arr["b"] = b
    if priced:
        pv, cv, rvh = grid("pnl_var"), grid("cost_var"), grid("rv_hedge")
        win["payoff"], win["cost"] = pv[:, n] - part(pv, leg), cv[:, n] + part(cv, leg)
        win["rvx_hedge"] = rvh[:, n] - part(rvh, leg)
        arr.update({"pnl_var": pv, "cost_var": cv})
    return win, arr


def history_ready(win: pd.DataFrame, usable, lookback: int = ov.LOOKBACK, min_days: int = ov.MIN_DAYS, by_class: bool = True) -> np.ndarray:
    """Per window (rows in (day, slot) order): whether the class rule can give a position, that is whether at least
    `min_days` of the `lookback` earlier windows of the same slot and expiry class are `usable` (hold an x). The count
    of add_signals / optvar.position_why, from the leg alone."""
    usable = np.asarray(usable, bool)
    out = np.zeros(len(win), bool)
    keys = [win["slot"].to_numpy()]
    if by_class:
        keys.append(win["cls"].fillna(-1.0).to_numpy(float))
    for rows in pd.Series(np.arange(len(win))).groupby(keys, sort=False).indices.values():
        v = ov._earlier(np.where(usable[rows], 1.0, np.nan), lookback)
        out[rows] = np.isfinite(v).sum(-1) >= min_days
    return out


def leg_counts(arr: dict, sectors, index: str = INDEX) -> pd.DataFrame:
    """Per fund: windows by the status of its straddle (the reason a sector is out of the short leg)."""
    st = arr["status"]
    funds = list(sectors) + [index]
    d = pd.DataFrame({"fund": np.tile(np.array(funds, object), st.shape[0]), "status": st.ravel()})
    c = d.groupby(["fund", "status"], sort=False).size().unstack("status", fill_value=0)
    c = c.reindex(index=funds, columns=["ok"] + sorted(k for k in c.columns if k != "ok"), fill_value=0)
    c.columns.name = None
    return c


# ------------------------------------------------------------------ 5. signals

def signal_terms(panel: dict, w, leg) -> dict:
    """{signal: f (N,)}, f = w' M w - sum_{i in leg} w_i^2 M_ii with M: each model's forecast F; for the models of
    panel["var_only"] also the model's variances with the correlations of Cbar (name + VARONLY); Cbar itself (the
    reference, ov.REF); the realised matrix C (the oracle, ov.ORACLE).
    panel: {"F": {model: (N, n, n)}, "C": (N, n, n), "Cbar": (N, n, n), "var_only": [models]}; Cbar is the mean
    realised matrix of the earlier 60 days of the window's slot (earlier_mean_matrix), NaN where it does not exist."""
    f = {m: cross_term(F, w, leg) for m, F in panel["F"].items()}
    for m in panel.get("var_only", []):
        f[m + VARONLY] = cross_term(var_only(panel["F"][m], panel["Cbar"]), w, leg)
    if ov.REF in f or ov.ORACLE in f:
        raise ValueError(f"'{ov.REF}' and '{ov.ORACLE}' are built here")
    f[ov.REF] = cross_term(panel["Cbar"], w, leg)
    f[ov.ORACLE] = cross_term(panel["C"], w, leg)
    return f


def add_signals(win: pd.DataFrame, f: dict, B, bI, usable, lookback: int = ov.LOOKBACK, min_days: int = ov.MIN_DAYS,
                clip: float = ov.CLIP, by_class: bool = True, signal: str = "log") -> pd.DataFrame:
    """Adds f_<m>, x_<m>, z_<m>, why_<m> for every signal m of `f` to the window table (in (day, slot) order).

    x = log(f / B) ("log"; defined when both are positive) or (f - B) / b_I ("diff"), and only on the windows `usable`
    (those with a B on a leg that holds enough weight). z = clip((x - med) / s, -clip, clip), med and s the median and
    1.4826 times the median absolute deviation of x over the latest `lookback` earlier windows of the same slot and
    expiry class (at least `min_days` of them must hold an x): optvar.position_why inside each group.
    why_<m>: "" where there is a position, else no_forecast (f missing), f_not_positive (log only), no_B (B missing
    or, for the log, not positive), short_history, zero_scale."""
    if signal not in SIGNALS:
        raise ValueError(f"signal must be one of {SIGNALS}")
    out = win.copy()
    B, bI, usable = np.asarray(B, float), np.asarray(bI, float), np.asarray(usable, bool)
    names = list(f)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = {m: np.where(usable, ov.log_ratio(f[m], B) if signal == "log" else (np.asarray(f[m], float) - B) / bI, np.nan) for m in names}
    z = {m: np.full(len(out), np.nan) for m in names}
    why = {m: np.full(len(out), "", object) for m in names}
    keys = [out["slot"].to_numpy()]
    if by_class:
        keys.append(out["cls"].fillna(-1.0).to_numpy(float))
    for rows in pd.Series(np.arange(len(out))).groupby(keys, sort=False).indices.values():
        zz, ww = ov.position_why(np.stack([x[m][rows] for m in names], 1), lookback, min_days, clip)
        for i, m in enumerate(names):
            z[m][rows], why[m][rows] = zz[:, i], ww[:, i]
    cols = {}
    with np.errstate(invalid="ignore"):
        for m in names:
            fm = np.asarray(f[m], float)
            no_x = np.where(~np.isfinite(fm), "no_forecast", np.where((signal == "log") & (fm <= 0), "f_not_positive", "no_B"))
            cols["f_" + m], cols["x_" + m], cols["z_" + m] = fm, x[m], z[m]
            cols["why_" + m] = np.where(why[m] == "no_x", no_x, why[m])
    return pd.concat([out, pd.DataFrame(cols, index=out.index)], axis=1)


# ------------------------------------------------------------------ 6. per-trade table, statistics of a period

def trade_table(windows: pd.DataFrame, quotes, fut, panel: dict, sectors=None, index: str = INDEX, defs: pd.DataFrame | None = None,
                hedge_every: int = ov.HEDGE_EVERY, max_stale: int | None = ov.MAX_STALE, lookback: int = ov.LOOKBACK,
                min_days: int = ov.MIN_DAYS, clip: float = ov.CLIP, min_weight: float = MIN_WEIGHT, tz: str = TZ, by_class: bool = True,
                unit: str = "B", signal: str = "log", signal_leg: str = "both", no_history: str = "no_history", details: bool = False,
                leg_weight: float | None = None):
    """A22, Part 2, from the tidy tables to the per-trade table, one period at a time.

    windows: day, slot, start, end (optional session_end, a flag column `no_history`, and any other columns, which are
             kept: rv_index and wCw are read by period_stats); one row per window.
    quotes, fut, defs: as optvar.window_table, the twelve funds as `root`; fut is each fund's own quote by minute.
    panel:   {"w": (N, n) weights of each window in the order of `sectors`, "F": {model: (N, n, n)}, "C": (N, n, n)
             the realised matrices (the oracle), "Cbar": (N, n, n) the mean realised matrix of the earlier 60 days of
             the slot, "var_only": [models with a `var-only` signal]}, every array in the row order of `windows`.
    unit:    "B" (A22 as written: profit over B; no trade when B is not positive) or "bI" (profit over b_I).
    signal:  "log" (as written: x = log(f / B); no trade when f or B is not positive) or "diff" (x = (f - B) / b_I).
    signal_leg: "both" (as written: f and B of the signal on the sectors quoted at both ends, so x depends on the end
             quotes; the two-thirds rule on that leg) or "start" (the A22 note: f and B of the signal and the two-thirds
             rule on the sectors quoted at the start; the payoff and the cost on those of them that can be closed).
    The defaults are A22 as first written; the A22 note adopted unit "bI", signal "diff", signal_leg "start".
    leg_weight: the share of the weight the leg must hold, when it is not `min_weight` (a debugging run only; the
             common expiry keeps `min_weight`).

    Steps: leg_stage (common expiry, optvar's hedged straddle per fund); trade_windows (leg, B, payoff, cost);
    signal_terms and add_signals; optvar.per_trade. A window is skipped for every signal with the first of: no_history,
    the window's status (no_weights, no_expiry, index_<status>, thin_leg), B_not_positive (not for unit "bI" with the
    signal "diff"). Otherwise a signal has no trade for its own reason (why_<m> of add_signals).

    Returns (trades, counts): the per-trade table of optvar.per_trade (root = TRADE; `b` is the unit, `long_b` the
    payoff of the long trade in that unit, `long_var` in units of variance) and optvar.skip_counts. With `details`
    also the window table, the leg table, the arrays of trade_windows and the table of common_expiry."""
    sectors = list(SECTORS if sectors is None else sectors)
    windows, w, order = _sorted(windows, panel["w"])
    if w.shape[1] != len(sectors):
        raise ValueError("one weight per sector")
    pan = {"F": {m: np.asarray(F, float)[order] for m, F in panel["F"].items()}, "C": np.asarray(panel["C"], float)[order],
           "Cbar": np.asarray(panel["Cbar"], float)[order], "var_only": list(panel.get("var_only", []))}
    legs, chosen = leg_stage(windows, quotes, fut, w, sectors, index, defs, True, hedge_every, max_stale, tz, min_weight)
    lw = min_weight if leg_weight is None else leg_weight
    win, arr = trade_windows(legs, windows, w, sectors, index, lw, tz, signal_leg)
    trades, counts, win = trades_from_windows(win, arr, pan, w, lookback, min_days, clip, lw, by_class, unit, signal, signal_leg, no_history)
    return (trades, counts, win, legs, arr, chosen) if details else (trades, counts)


def trades_from_windows(win: pd.DataFrame, arr: dict, panel: dict, w, lookback: int = ov.LOOKBACK, min_days: int = ov.MIN_DAYS,
                        clip: float = ov.CLIP, min_weight: float = MIN_WEIGHT, by_class: bool = True, unit: str = "B", signal: str = "log",
                        signal_leg: str | None = None, no_history: str = "no_history"):
    """The second half of trade_table: from the window table and the arrays of trade_windows (priced legs; rows in
    (day, slot) order, the panel's arrays and w in the same order) to (trades, counts, the window table with the
    signals, `skip`, the unit `b` and the payoff and cost in that unit). signal_leg: that of the window table (the
    default); another one is refused, since the table's status was set with its own."""
    made = str(win["signal_leg"].iloc[0]) if "signal_leg" in win.columns and len(win) else "both"
    signal_leg = made if signal_leg is None else signal_leg
    if unit not in UNITS or signal_leg not in LEGS:
        raise ValueError(f"unit must be one of {UNITS}, signal_leg one of {LEGS}")
    if signal_leg != made:
        raise ValueError(f"the window table was made with signal_leg {made!r}")
    w = np.asarray(w, float)
    pan = panel
    both = signal_leg == "both"
    leg_s, B_s, share_s = (arr["leg"], win["B"], win["leg_share"]) if both else (arr["leg0"], win["B0"], win["leg0_share"])
    f = signal_terms(pan, w, leg_s)
    B, bI, Bs = win["B"].to_numpy(float), win["bI"].to_numpy(float), B_s.to_numpy(float)
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(Bs) & (share_s.to_numpy(float) >= min_weight - EPS)
        b_bad = np.zeros(len(win), bool)
        if unit == "B":
            b_bad |= ~(B > 0)                                # the unit of the profit must be positive
        if signal == "log":
            b_bad |= ~(Bs > 0)                               # log(f / B) does not exist
    win = add_signals(win, f, Bs, bI, usable, lookback, min_days, clip, by_class, signal)
    status = win["status"].to_numpy(dtype=object)
    skip = np.where(status == "ok", np.where(b_bad, "B_not_positive", ""), status)
    if no_history in win.columns:
        skip = np.where((win[no_history] == True).to_numpy(), "no_history", skip)       # noqa: E712
    den = B if unit == "B" else bI
    with np.errstate(invalid="ignore", divide="ignore"):
        ok_den = den > 0
        win["b"] = np.where(ok_den, den, np.nan)
        win["pnl"], win["pnl_var"], win["pnl_b"] = win["payoff"], win["payoff"], np.where(ok_den, win["payoff"].to_numpy(float) / den, np.nan)
        win["cost_var"], win["cost_b"] = win["cost"], np.where(ok_den, win["cost"].to_numpy(float) / den, np.nan)
    win["skip"], win["root"] = skip, TRADE
    trades = ov.per_trade(win)
    return trades, ov.skip_counts(trades), win


def quote_stage(windows: pd.DataFrame, quotes, fut, w, sectors=None, index: str = INDEX, defs: pd.DataFrame | None = None,
                max_stale: int | None = ov.MAX_STALE, tz: str = TZ, min_weight: float = MIN_WEIGHT, signal_leg: str = "both"):
    """The trade from quotes alone: the common expiry, the choice of each fund's straddle, its quotes, the terms of the
    start (start_terms: implied volatility, dollar gamma, b, the option half-spreads over the dollar gamma), the legs,
    B and the status of every window. Nothing here computes the value of an option at the end of a window, a hedge, a
    payoff, a profit or a signal, and no forecast or realised matrix is an input. Returns (win, legs, arr, chosen)."""
    sectors = list(SECTORS if sectors is None else sectors)
    windows, w, _ = _sorted(windows, w)
    legs, chosen = leg_stage(windows, quotes, fut, w, sectors, index, defs, False, ov.HEDGE_EVERY, max_stale, tz, min_weight)
    legs = start_terms(legs)
    win, arr = trade_windows(legs, windows, w, sectors, index, min_weight, tz, signal_leg)
    return win, legs, arr, chosen


def fit_line(y, x) -> dict:
    """y against x over the pairs in which both are finite: n, corr (Pearson), rank_corr (Spearman), slope and
    intercept of the least-squares line y = intercept + slope x, and the mean and standard deviation of each."""
    y, x = np.asarray(y, float).ravel(), np.asarray(x, float).ravel()
    m = np.isfinite(y) & np.isfinite(x)
    y, x = y[m], x[m]
    nan = float("nan")
    out = {"n": int(len(y)), "corr": nan, "rank_corr": nan, "slope": nan, "intercept": nan, "mean_y": nan, "mean_x": nan, "sd_y": nan, "sd_x": nan}
    if len(y):
        out.update(mean_y=float(y.mean()), mean_x=float(x.mean()), sd_y=float(y.std()), sd_x=float(x.std()))
    if len(y) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        c = np.cov(x, y)
        out.update(corr=float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])), rank_corr=ov.rank_corr(x, y), slope=float(c[0, 1] / c[0, 0]),
                   intercept=float(y.mean() - c[0, 1] / c[0, 0] * x.mean()))
    return out


IDENTITY_ROWS = ["trade", "trade, index's own variance", "trade, hedge grid", "index leg", "index leg, hedge grid", "sector legs", "sector legs, hedge grid"]


def identity_check(legs: pd.DataFrame, windows: pd.DataFrame, w, R, sectors, index: str = INDEX, tz: str = TZ):
    """The payoff identity on quotes, with no forecast in it: does a hedged straddle pay its realised variance less
    its break-even b, and the trade the realised cross term less B?

    legs: the priced legs (leg_stage); windows in (day, slot) order; w (N, n); R (N, n + 1, n + 1): the realised
    matrices of the n sectors and the index (last), unshrunk, in the order of the windows.
    A leg counts when its straddle can be opened and closed by the leg rules (status "ok"); the trade counts in every
    window in which the index and at least one sector do. The two-thirds rule and the history are not applied.
    Rows, y against x (fit_line), per sample (each expiry class, the primary sample, the rest, all):
      trade                        payoff / b_I against (w' R w - sum_leg w_i^2 R_ii - B) / b_I, payoff and B on the closed leg
      trade, index's own variance  the same with the index's realised variance in place of w' R w
      trade, hedge grid            the same with the realised variances of the returns between hedge times (optvar's rv_hedge)
      index leg                    p_I / b_I against (R_II - b_I) / b_I, every window in which the index straddle is ok
      sector legs                  p_i / b_i against (R_ii - b_i) / b_i, every sector and window in which it is ok, together
      (each leg row also on the hedge grid)
    Returns (table with the index (sample, what), the same per fund with the index (fund, sample))."""
    sectors = list(sectors)
    n = len(sectors)
    w, R = np.asarray(w, float), np.asarray(R, float)
    if R.shape != (len(windows), n + 1, n + 1):
        raise ValueError("one realised matrix of the sectors and the index per window")
    win, arr = trade_windows(legs, windows, w, sectors, index, 0.0, tz, "both")
    ok, b, pv = arr["status"] == "ok", arr["b"], arr["pnl_var"]
    key = pd.MultiIndex.from_arrays([win["day"].to_numpy(), win["slot"].to_numpy()])
    pos = key.get_indexer(pd.MultiIndex.from_arrays([legs["day"].to_numpy(), legs["slot"].to_numpy()]))
    col = pd.Index(sectors + [index]).get_indexer(legs["root"])
    rvh = np.full((len(win), n + 1), np.nan)
    rvh[pos, col] = legs["rv_hedge"].to_numpy(float)
    rv = np.einsum("tii->ti", R)
    leg = ok[:, :n]
    own = np.where(leg, w ** 2 * rv[:, :n], 0.0).sum(1)
    bI, B = win["bI"].to_numpy(float), win["B"].to_numpy(float)
    trade = ok[:, n] & leg.any(1)
    cls, prim = win["cls"].to_numpy(float), win["primary"].to_numpy(bool)
    has = np.isfinite(cls)
    samples = [(f"class {int(c)}", has & (cls == c)) for c in sorted(np.unique(cls[has]))] + [("primary", has & prim), ("rest", has & ~prim), ("all", has)]
    with np.errstate(invalid="ignore", divide="ignore"):
        y_t = np.where(trade, win["payoff"].to_numpy(float) / bI, np.nan)
        x_t = {"trade": (np.einsum("ti,tij,tj->t", w, R[:, :n, :n], w) - own - B) / bI, "trade, index's own variance": (rv[:, n] - own - B) / bI,
               "trade, hedge grid": (win["rvx_hedge"].to_numpy(float) - B) / bI}
        y_l = np.where(ok, pv / b, np.nan)
        x_l, x_h = (rv - b) / b, (rvh - b) / b
    rows, funds = [], []
    for name, m in samples:
        for what in ("trade", "trade, index's own variance", "trade, hedge grid"):
            rows.append({"sample": name, "what": what, **fit_line(y_t[m], x_t[what][m])})
        for what, c in (("index leg", slice(n, n + 1)), ("sector legs", slice(0, n))):
            rows.append({"sample": name, "what": what, **fit_line(y_l[m][:, c], x_l[m][:, c])})
            rows.append({"sample": name, "what": what + ", hedge grid", **fit_line(y_l[m][:, c], x_h[m][:, c])})
        for i, f in enumerate(sectors + [index]):
            funds.append({"fund": f, "sample": name, **fit_line(y_l[m, i], x_l[m, i]),
                          **{k + "_hedge_grid": v for k, v in fit_line(y_l[m, i], x_h[m, i]).items() if k in ("corr", "slope")}})
    return pd.DataFrame(rows).set_index(["sample", "what"]), pd.DataFrame(funds).set_index(["fund", "sample"])


def period_stats(win: pd.DataFrame) -> pd.DataFrame:
    """Per sample (all windows with the status ok; those of the primary sample): windows; B_not_positive (share with B <= 0);
    mean, standard deviation and the 5%, 50%, 95% points of B / b_I, B that of the signal (B_signal); implied_corr
    (median, full legs); unexplained: the share of the index's realised variance that w' C w does not account for,
    1 - sum(wCw) / sum(rv_index) over the windows (columns `rv_index`, `wCw` of the window table; NaN without them),
    and its median by window."""
    rows = []
    Bc = "B_signal" if "B_signal" in win.columns else "B"
    has = np.isfinite(win[Bc].to_numpy(float)) & np.isfinite(win["bI"].to_numpy(float)) & (win["status"] == "ok").to_numpy()
    for name, m in (("all", has), ("primary", has & win["primary"].to_numpy(bool))):
        g = win[m]
        r = (g[Bc] / g["bI"]).to_numpy(float)
        q = lambda p: float(np.quantile(r, p)) if len(r) else float("nan")
        row = {"sample": name, "windows": int(m.sum()), "B_not_positive": float((r <= 0).mean()) if len(r) else float("nan"),
               "B_over_bI_mean": float(r.mean()) if len(r) else float("nan"), "B_over_bI_sd": float(r.std()) if len(r) else float("nan"),
               "B_over_bI_q05": q(0.05), "B_over_bI_q50": q(0.5), "B_over_bI_q95": q(0.95),
               "implied_corr_median": float(np.nanmedian(g["implied_corr"])) if len(g) and g["implied_corr"].notna().any() else float("nan"),
               "unexplained": float("nan"), "unexplained_median": float("nan")}
        if {"rv_index", "wCw"} <= set(win.columns) and len(g):
            rv, ex = g["rv_index"].to_numpy(float), g["wCw"].to_numpy(float)
            fin = np.isfinite(rv) & np.isfinite(ex) & (rv > 0)
            if fin.any():
                row["unexplained"] = float(1.0 - ex[fin].sum() / rv[fin].sum())
                row["unexplained_median"] = float(np.median(1.0 - ex[fin] / rv[fin]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("sample")
