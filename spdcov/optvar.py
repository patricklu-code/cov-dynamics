"""A variance trade against options (amendment A20 of results/CONFIRMATION_PLAN_2.md): the mechanics, no data access.

Parts: (1) Black-76 and implied volatility; (2) time; (3) choice of the option; (4) one window's hedged straddle;
(5) signal; (6) liquidity rule; (7) measures and the paired block bootstrap; (8) tidy inputs -> per-trade table.
Every point on which A20 is silent, and the choice made here, is listed in results/o_options/MECHANICS.md.
The "A20 note" of the plan is in: the expiry class of a window (expiry_class; the signal's median and scale are taken
inside the class), the primary sample (the option expires on the trade day or on the next weekday; the measures are
taken on it by default), the liquidity rule on the windows that have an option of the primary sample, the option's
own future (columns `underlying` / `symbol`) and whether it is the panel's contract (`on_panel`).
The "A20/A21 note 2" of the plan is in: (g) the quote at a time is the last record at or before it, from the evening
before on, whatever its age (MAX_STALE, EVENING), for the options and for the future, at the window boundaries and at
the hedge minutes; (h) no trade on a start quote wider than 25% of its mid or an end quote wider than 50% (WIDE_START,
WIDE_END; statuses wide_start, wide_end); (j) quote_table reads the quotes and computes no implied volatility, no
break-even variance, no payoff and no signal: window_table is quote_table followed by the trade.
Amendment A21 (spdcov/optbook.py) is withdrawn by that note; nothing here uses it.

The real-data driver is only data loading: trade_table(windows, quotes, fut, models) takes the window table, the
option quote table and the futures table and returns the per-trade table and the counts of windows by reason;
measures(trades) and paired_table(trades) give the figures of A20.

Conventions: prices in price points per unit of the underlying (the contract multiplier cancels in every ratio);
time in years of calendar time, ACT/365 (a year is 365 * 1440 minutes); `cp` is +1 or "C" for a call, -1 or "P" for a
put; NaN means "not defined" everywhere (a failed implied volatility, a missing quote, no position).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import spearmanr

YEAR_MINUTES = 365.0 * 1440.0
NS_MINUTE = 60_000_000_000
NAT = np.iinfo(np.int64).min                    # the int64 value of NaT
VOL_LO, VOL_HI = 1e-4, 20.0                     # bounds of the implied-volatility solver (annualised)
HEDGE_EVERY = 5                                 # minutes between hedge trades
MAX_STALE = None                                # oldest record that is still the quote at a time, in minutes; None: any age (note 2, g)
EVENING = 17 * 60                               # minute of the calendar day before the trade day (zone TZ) from which a record counts
WIDE_START, WIDE_END = 0.25, 0.50               # stub quotes (note 2, h): largest straddle spread over mid at the start and at the end
LOOKBACK, MIN_DAYS, CLIP, MAD_SCALE = 60, 20, 2.0, 1.4826
MIN_SHARE, MAX_SPREAD = 0.90, 0.10              # liquidity rule
TZ = "America/Chicago"                          # the zone in which the trade day and the expiry day are calendar days
CLASS_MAX = 4                                   # expiry classes 0, 1, 2, 3 and "4 and more" calendar days
ANN = 252.0
BLOCK, N_BOOT, SEED = 20, 5000, 0
REF, ORACLE = "ref", "oracle"
QUOTE_COLS = ["c_bid0", "c_ask0", "p_bid0", "p_ask0", "c_bid1", "c_ask1", "p_bid1", "p_ask1"]
STATS = ["mean_gross", "mean_net", "sharpe_gross", "sharpe_net", "rank_corr"]


# ------------------------------------------------------------------ 1. Black-76 and implied volatility

def _cp(cp) -> np.ndarray:
    """+1.0 for a call, -1.0 for a put, from +1 / -1 or from strings that start with C / P (any case)."""
    a = np.asarray(cp)
    if a.dtype.kind in "USO":
        s = np.char.upper(np.char.strip(a.astype(str)))
        out = np.where(np.char.startswith(s, "C"), 1.0, np.where(np.char.startswith(s, "P"), -1.0, np.nan))
    else:
        out = a.astype(float)
    if not np.isin(out, (1.0, -1.0)).all():
        raise ValueError("cp must be +1 / -1 or start with C / P")
    return out


def _parts(F, K, T, sigma, r, c=1.0):
    """Broadcast inputs and the shared terms. live: T > 0 and sigma > 0 (otherwise the option is at its intrinsic value);
    bad: an input is not finite, F <= 0, K <= 0 or sigma < 0 (the result is NaN)."""
    F, K, T, sigma, r, c = np.broadcast_arrays(*(np.asarray(x, float) for x in (F, K, T, sigma, r, c)))
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(F + K + T + sigma + r) | (F <= 0) | (K <= 0) | (sigma < 0)
        live = ~bad & (T > 0) & (sigma > 0)
    sT = np.where(live, sigma * np.sqrt(np.where(live, T, 1.0)), 1.0)
    d1 = np.where(live, (np.log(np.where(live, F / K, 1.0)) + 0.5 * sT * sT) / sT, 0.0)
    disc = np.exp(-np.where(bad, 0.0, r * np.maximum(T, 0.0)))
    return F, K, T, c, live, bad, sT, d1, d1 - sT, disc


def _pdf(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def price(F, K, T, sigma, cp=1, r=0.0):
    """Black-76 price of a European option on a future: exp(-rT) [F N(d1) - K N(d2)] for a call."""
    F, K, T, c, live, bad, sT, d1, d2, disc = _parts(F, K, T, sigma, r, _cp(cp))
    v = disc * np.where(live, c * (F * ndtr(c * d1) - K * ndtr(c * d2)), np.maximum(c * (F - K), 0.0))
    return np.where(bad, np.nan, v)[()]


def delta(F, K, T, sigma, cp=1, r=0.0):
    """dPrice/dF: exp(-rT) N(d1) for a call, -exp(-rT) N(-d1) for a put (at expiry: 1, 1/2 or 0 times cp)."""
    F, K, T, c, live, bad, sT, d1, d2, disc = _parts(F, K, T, sigma, r, _cp(cp))
    v = disc * c * np.where(live, ndtr(c * d1), 0.5 * (1.0 + np.sign(c * (F - K))))
    return np.where(bad, np.nan, v)[()]


def gamma(F, K, T, sigma, r=0.0):
    """d2Price/dF2 of a call or a put: exp(-rT) n(d1) / (F sigma sqrt(T)); 0 at expiry."""
    F, K, T, c, live, bad, sT, d1, d2, disc = _parts(F, K, T, sigma, r)
    return np.where(bad, np.nan, np.where(live, disc * _pdf(d1) / (F * sT), 0.0))[()]


def vega(F, K, T, sigma, r=0.0):
    """dPrice/dsigma of a call or a put: exp(-rT) F n(d1) sqrt(T); 0 at expiry."""
    F, K, T, c, live, bad, sT, d1, d2, disc = _parts(F, K, T, sigma, r)
    return np.where(bad, np.nan, np.where(live, disc * F * _pdf(d1) * np.sqrt(np.where(live, T, 0.0)), 0.0))[()]


def straddle_price(F, K, T, sigma, r=0.0):
    return price(F, K, T, sigma, 1, r) + price(F, K, T, sigma, -1, r)


def straddle_delta(F, K, T, sigma, r=0.0):
    return delta(F, K, T, sigma, 1, r) + delta(F, K, T, sigma, -1, r)


def straddle_gamma(F, K, T, sigma, r=0.0):
    return 2.0 * gamma(F, K, T, sigma, r)


def straddle_vega(F, K, T, sigma, r=0.0):
    return 2.0 * vega(F, K, T, sigma, r)


def implied_vol(px, F, K, T, kind="straddle", r=0.0, lo: float = VOL_LO, hi: float = VOL_HI, tol: float = 1e-12, max_iter: int = 100):
    """Black-76 volatility that gives the price `px` of a straddle ("straddle"), a call ("call", "C", +1) or a put.

    Newton steps kept inside a bracket [lo, hi] that shrinks at every step (a step that leaves it, and every step after
    the 30th, is a bisection). NaN when an input is missing or not positive, when the price is not above the intrinsic
    value by more than 1e-10 F (below intrinsic, or no time value that can be inverted), or when the price is outside
    the prices at `lo` and `hi` (the bracket fails)."""
    if isinstance(kind, str) and kind.lower().startswith("s"):
        val, veg = straddle_price, straddle_vega
    else:
        c = float(_cp(kind))
        val, veg = (lambda *a: price(a[0], a[1], a[2], a[3], c, a[4])), vega
    px, F, K, T, r = np.broadcast_arrays(*(np.asarray(x, float) for x in (px, F, K, T, r)))
    out = np.full(px.shape, np.nan)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(px + F + K + T + r) & (px > 0) & (F > 0) & (K > 0) & (T > 0)
    if ok.any():
        p, f, k, t, rr = px[ok], F[ok], K[ok], T[ok], r[ok]
        good = (p - val(f, k, t, 0.0, rr) > 1e-10 * f) & (p >= val(f, k, t, lo, rr)) & (p <= val(f, k, t, hi, rr))
        sol = np.full(p.shape, np.nan)
        p, f, k, t, rr = p[good], f[good], k[good], t[good], rr[good]
        n = len(p)
        a, b = np.full(n, lo), np.full(n, hi)
        x = np.clip(np.sqrt(2.0 * np.pi / t) * p / ((2.0 if val is straddle_price else 1.0) * f), 10 * lo, hi / 2)
        act = np.arange(n)
        for it in range(max_iter):
            if not len(act):
                break
            xa = x[act]
            fx = val(f[act], k[act], t[act], xa, rr[act]) - p[act]
            aa, bb = np.where(fx < 0, xa, a[act]), np.where(fx > 0, xa, b[act])
            with np.errstate(divide="ignore", invalid="ignore"):
                xn = xa - fx / veg(f[act], k[act], t[act], xa, rr[act])
            bis = ~np.isfinite(xn) | (xn <= aa) | (xn >= bb) | (it >= 30)
            xn = np.where(fx == 0, xa, np.where(bis, 0.5 * (aa + bb), xn))
            done = (fx == 0) | (np.abs(xn - xa) <= tol * (1.0 + xa)) | (bb - aa <= tol)
            x[act], a[act], b[act] = xn, aa, bb
            act = act[~done]
        x[act] = np.nan                                     # not reached: the bisection always ends
        sol[good] = x
        out[ok] = sol
    return out[()]


# ------------------------------------------------------------------ 2. time

def _ns(t):
    """int64 nanoseconds since the epoch in UTC of a timestamp or an array of them (a stamp without a zone is taken as
    UTC); NaT gives NAT."""
    if np.ndim(t) == 0:
        return np.int64(NAT) if pd.isna(t) else np.int64(pd.Timestamp(t).value)
    s = pd.to_datetime(pd.Series(t).reset_index(drop=True), utc=True)
    return s.dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype(np.int64)


def _stamp(ns: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.asarray(ns, np.int64).view("datetime64[ns]")).tz_localize("UTC")


def _years(a_ns, b_ns):
    a, b = np.asarray(a_ns, np.int64), np.asarray(b_ns, np.int64)
    nat = (a == NAT) | (b == NAT)
    d = np.where(nat, 0, b) - np.where(nat, 0, a)
    return np.where(nat, np.nan, d / NS_MINUTE / YEAR_MINUTES)[()]


def year_fraction(start, end):
    """Calendar time from `start` to `end` in years, ACT/365: minutes (and fractions of them) / (365 * 1440). Negative
    when `end` is earlier; NaN for a missing stamp. To expiry: year_fraction(now, expiry), the expiry stamp passed in."""
    return _years(_ns(start), _ns(end))


def _local_day(ns, tz: str = TZ) -> np.ndarray:
    """The calendar date in zone `tz` of each stamp, as days since 1970-01-01 (int64; NAT where there is no stamp)."""
    ns = np.atleast_1d(np.asarray(ns, np.int64))
    out = np.full(ns.shape, NAT, np.int64)
    ok = ns != NAT
    if ok.any():
        loc = _stamp(ns[ok]).tz_convert(tz).tz_localize(None)
        out[ok] = loc.to_numpy().astype("datetime64[D]").astype(np.int64)
    return out


def expiry_class(trade, expiry, tz: str = TZ, cap: int = CLASS_MAX):
    """(cls, primary) of a trade at stamp `trade` in an option that expires at stamp `expiry` (A20 note, a and b).

    cls: the calendar days from the trade day to the expiry day (dates in zone `tz`): 0, 1, .., cap - 1, and `cap` for
    that many or more; NaN where a stamp is missing. primary: the option expires on the trade day or on the next
    weekday or between the two (so Friday to Monday counts, and a Saturday expiry after a Friday trade; a holiday is
    not looked at: Thursday to Monday is not primary)."""
    cls, primary = _expiry_class(_ns(trade), _ns(expiry), tz, cap)
    scalar = np.ndim(trade) == 0 and np.ndim(expiry) == 0
    return (float(cls[0]), bool(primary[0])) if scalar else (cls, primary)


def _expiry_class(trade_ns, expiry_ns, tz: str, cap: int):
    d0, d1 = _local_day(trade_ns, tz), _local_day(expiry_ns, tz)
    ok = (d0 != NAT) & (d1 != NAT)
    days = np.where(ok, d1 - np.where(ok, d0, 0), 0)
    wd = (np.where(ok, d0, 0) + 3) % 7                          # Monday = 0 (1970-01-01 was a Thursday)
    nxt = np.where(wd == 4, 3, np.where(wd == 5, 2, 1))         # calendar days to the next weekday
    cls = np.where(ok, np.minimum(days, cap), np.nan)
    primary = ok & (days >= 0) & (days <= nxt)
    return cls, primary


# ------------------------------------------------------------------ 3. choice of the option

def _choose(exp_ns, strike, is_call, ids, sess_ns, S0):
    """For each of m windows (session end `sess_ns`, futures mid `S0`): the first expiry strictly after the session end;
    among the strikes listed for it (calls or puts) the one nearest S0, the lower one on a tie; the ids of its call and
    put (None where that side is not listed). Returns expiry (ns, NAT), strike (NaN), call ids, put ids (object)."""
    m = len(S0)
    o_exp, o_k = np.full(m, NAT, np.int64), np.full(m, np.nan)
    o_c, o_p = np.full(m, None, object), np.full(m, None, object)
    keep = (exp_ns != NAT) & np.isfinite(strike)
    exp_ns, strike, is_call, ids = exp_ns[keep], strike[keep], is_call[keep], ids[keep]
    if not len(exp_ns) or not m:
        return o_exp, o_k, o_c, o_p
    order = np.lexsort((np.array([str(i) for i in ids]), strike, exp_ns))[::-1]   # ids descending: the lowest id is written last
    order = order[np.argsort(exp_ns[order], kind="stable")]
    exp_ns, strike, is_call, ids = exp_ns[order], strike[order], is_call[order], ids[order]
    ue, first = np.unique(exp_ns, return_index=True)
    last = np.append(first[1:], len(exp_ns))
    j = np.searchsorted(ue, sess_ns, side="right")
    has = (j < len(ue)) & (sess_ns != NAT)
    for jj in np.unique(j[has]):
        w = np.flatnonzero(has & (j == jj))
        sl = slice(first[jj], last[jj])
        uk, ki = np.unique(strike[sl], return_inverse=True)
        cid, pid = np.full(len(uk), None, object), np.full(len(uk), None, object)
        c = is_call[sl]
        cid[ki[c]], pid[ki[~c]] = ids[sl][c], ids[sl][~c]
        s = S0[w]
        fin = np.isfinite(s)
        pos = np.searchsorted(uk, np.where(fin, s, uk[0]))
        hi_i, lo_i = np.clip(pos, 0, len(uk) - 1), np.clip(pos - 1, 0, len(uk) - 1)
        pick = np.where(s - uk[lo_i] <= uk[hi_i] - s, lo_i, hi_i)
        o_exp[w] = ue[jj]
        o_k[w] = np.where(fin, uk[pick], np.nan)
        o_c[w[fin]], o_p[w[fin]] = cid[pick[fin]], pid[pick[fin]]
    return o_exp, o_k, o_c, o_p


def _def_arrays(defs: pd.DataFrame):
    ids = np.empty(len(defs), object)
    ids[:] = list(defs["id"])
    return _ns(defs["expiry"]), defs["strike"].to_numpy(float), _cp(defs["cp"].to_numpy()) > 0, ids


def choose_option(defs: pd.DataFrame, fut_mid: float, session_end, underlying=None) -> dict:
    """The straddle of one window of one root.

    defs: the definitions of the day for the root, columns expiry (timestamp), strike, cp, id (and `underlying` when
    `underlying` is given: only those rows are used). Returns {"expiry", "strike", "call_id", "put_id"}: the nearest
    expiry strictly after `session_end` (an expiry later the same day counts; one at or before the session end does
    not, whatever the window), the strike nearest `fut_mid` among the strikes listed for that expiry (tie: the lower),
    and the two ids. A side that is not listed at that strike is None (there is then no straddle; no other strike or
    expiry is tried); all four are None when no expiry qualifies or the futures mid is missing (then only the expiry is
    given)."""
    if underlying is not None:
        defs = defs[defs["underlying"] == underlying]
    e, k, c, p = _choose(*_def_arrays(defs), np.array([_ns(session_end)]), np.array([float(fut_mid)]))
    return {"expiry": None if e[0] == NAT else _stamp(e)[0], "strike": None if np.isnan(k[0]) else float(k[0]),
            "call_id": c[0], "put_id": p[0]}


def choose_windows(win: pd.DataFrame, defs: pd.DataFrame) -> pd.DataFrame:
    """choose_option for every row of `win` (columns root, day, session_end, S0). `defs` has root, expiry, strike, cp, id
    and, when the listed options differ by day, `day` (then a window sees only the rows of its root and day).
    Returns the columns expiry, strike, call_id, put_id in the order of `win`."""
    n = len(win)
    o_exp, o_k = np.full(n, NAT, np.int64), np.full(n, np.nan)
    o_c, o_p = np.full(n, None, object), np.full(n, None, object)
    sess, S0 = _ns(win["session_end"]), win["S0"].to_numpy(float)
    by_day = "day" in defs.columns
    keys = ["root", "day"] if by_day else ["root"]
    dgroups = {k: v for k, v in defs.groupby(keys if by_day else "root", sort=False).indices.items()}
    arr = _def_arrays(defs)
    for key, rows in win.groupby(keys if by_day else "root", sort=False).indices.items():
        d = dgroups.get(key)
        if d is None:
            continue
        o_exp[rows], o_k[rows], o_c[rows], o_p[rows] = _choose(*(a[d] for a in arr), sess[rows], S0[rows])
    return pd.DataFrame({"expiry": _stamp(o_exp), "strike": o_k, "call_id": o_c, "put_id": o_p}, index=win.index)


# ------------------------------------------------------------------ 4. one window's hedged straddle

def two_sided(bid, ask) -> np.ndarray:
    """A two-sided quote: bid and ask present, bid > 0, ask >= bid."""
    bid, ask = np.asarray(bid, float), np.asarray(ask, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)


def straddle_quote(c_bid, c_ask, p_bid, p_ask):
    """Mid, quoted spread (ask of both legs minus bid of both legs) and two-sidedness of a straddle; NaN where a leg is
    not two-sided."""
    ok = two_sided(c_bid, c_ask) & two_sided(p_bid, p_ask)
    c_bid, c_ask, p_bid, p_ask = (np.asarray(x, float) for x in (c_bid, c_ask, p_bid, p_ask))
    with np.errstate(invalid="ignore"):
        mid = np.where(ok, 0.5 * (c_bid + c_ask + p_bid + p_ask), np.nan)
        spr = np.where(ok, (c_ask - c_bid) + (p_ask - p_bid), np.nan)
    return mid, spr, ok


def _ffill(a: np.ndarray) -> np.ndarray:
    """Carry the last finite value forward along the last axis (a leading NaN stays)."""
    idx = np.where(np.isfinite(a), np.arange(a.shape[-1]), 0)
    np.maximum.accumulate(idx, axis=-1, out=idx)
    return np.take_along_axis(a, idx, -1)


def hedged_straddle(S_bid, S_ask, tau, K, c0, p0, c1, p1, r: float = 0.0, hedge_every: int = HEDGE_EVERY, S_mid=None) -> dict:
    """One LONG straddle held over a window and delta-hedged with the future; N windows at once.

    S_bid, S_ask (N, n+1): futures quote on the one-minute grid of the window (minute 0 = start, minute n = end);
    S_mid (N, n+1), optional: the futures mid (default: the middle of a two-sided bid and ask);
    tau (N, n+1): years to expiry at each grid point; K (N,): strike; c0, p0, c1, p1: (bid, ask) of the call and the
    put at the start and at the end, each (N,). A missing futures quote inside the window is replaced by the last one;
    a missing one at the start or the end, or an option leg that is not two-sided, leaves the affected outputs NaN.

    Returns arrays (N,):
      iv0, iv1      implied volatility of the straddle mid at the start and at the end (iv1 is a diagnostic)
      dollar_gamma  (1/2) Gamma S^2 at the start, Gamma of the straddle (both legs) at iv0
      b             break-even variance iv0^2 * (window length in years of calendar time)
      pnl_opt       straddle mid at the end minus mid at the start
      pnl_hedge     profit of the futures hedge at the futures mid: position -delta_k from each hedge minute k = 0,
                    hedge_every, 2 hedge_every, ... (< n) to the next, delta_k the Black-76 delta of the straddle at iv0,
                    the futures mid of minute k and the time then left to expiry; closed at minute n
      pnl           pnl_opt + pnl_hedge: profit of the long straddle before costs
      cost_opt      half the quoted straddle spread at the start plus half at the end
      cost_fut      half the futures spread of the minute times the quantity traded, over every hedge trade (the first
                    hedge, each change, the closing trade at minute n)
      cost          cost_opt + cost_fut (for a position z the cost is |z| cost, the profit z pnl)
      pnl_var, cost_var   divided by dollar_gamma (units of variance: realised minus break-even)
      pnl_b, cost_b       divided by dollar_gamma * b (units of b)
      rv_hedge      sum of squared log changes of the futures mid between hedge minutes (realised variance as hedged)
      d_atm         log(S0 / K) / (iv0 sqrt(T0)): how far from the money the chosen strike is
      mid0, mid1, spread0, spread1, S0, S1, T0, T1, win_years, fut_traded (futures quantity traded), ok0, ok1."""
    Sb, Sa = np.atleast_2d(np.asarray(S_bid, float)), np.atleast_2d(np.asarray(S_ask, float))
    tau = np.broadcast_to(np.atleast_2d(np.asarray(tau, float)), Sb.shape)
    K = np.atleast_1d(np.asarray(K, float))
    q = two_sided(Sb, Sa)
    S, half = np.where(q, 0.5 * (Sb + Sa), np.nan), np.where(q, 0.5 * (Sa - Sb), np.nan)
    if S_mid is not None:
        S = np.broadcast_to(np.atleast_2d(np.asarray(S_mid, float)), Sb.shape)
        with np.errstate(invalid="ignore"):
            S = np.where(np.isfinite(S) & (S > 0), S, np.nan)
    ends = np.isfinite(S[:, 0]) & np.isfinite(S[:, -1])
    S, half = _ffill(S), _ffill(half)
    n = S.shape[1] - 1
    h = np.arange(0, n, hedge_every)                            # minutes with a hedge trade
    nxt = np.append(h[1:], n)
    S0, S1, T0, T1 = S[:, 0], np.where(ends, S[:, -1], np.nan), tau[:, 0], tau[:, -1]
    mid0, spr0, ok0 = straddle_quote(*c0, *p0)
    mid1, spr1, ok1 = straddle_quote(*c1, *p1)
    iv0, iv1 = implied_vol(mid0, S0, K, T0, "straddle", r), implied_vol(mid1, S1, K, T1, "straddle", r)
    dg = 0.5 * straddle_gamma(S0, K, T0, iv0, r) * S0 ** 2
    with np.errstate(invalid="ignore"):
        dg = np.where(dg > 0, dg, np.nan)
    win_years = T0 - T1
    b = iv0 ** 2 * win_years
    pos = -straddle_delta(S[:, h], K[:, None], tau[:, h], iv0[:, None], r)       # futures held by the long straddle
    with np.errstate(invalid="ignore", divide="ignore"):
        pnl_hedge = np.where(ends, (pos * (S[:, nxt] - S[:, h])).sum(1), np.nan)
        traded = np.abs(np.diff(pos, axis=1, prepend=0.0))
        cost_fut = np.where(ends, (traded * half[:, h]).sum(1) + np.abs(pos[:, -1]) * half[:, -1], np.nan)
        rv_hedge = np.where(ends, (np.log(S[:, nxt] / S[:, h]) ** 2).sum(1), np.nan)
        d_atm = np.log(S0 / K) / (iv0 * np.sqrt(T0))
    pnl_opt = mid1 - mid0
    pnl, cost_opt = pnl_opt + pnl_hedge, 0.5 * (spr0 + spr1)
    cost = cost_opt + cost_fut
    return {"iv0": iv0, "iv1": iv1, "dollar_gamma": dg, "b": b, "pnl_opt": pnl_opt, "pnl_hedge": pnl_hedge, "pnl": pnl,
            "cost_opt": cost_opt, "cost_fut": cost_fut, "cost": cost, "pnl_var": pnl / dg, "cost_var": cost / dg,
            "pnl_b": pnl / (dg * b), "cost_b": cost / (dg * b), "rv_hedge": rv_hedge, "d_atm": d_atm, "mid0": mid0, "mid1": mid1,
            "spread0": spr0, "spread1": spr1, "S0": S0, "S1": S1, "T0": T0, "T1": T1, "win_years": win_years,
            "fut_traded": traded.sum(1) + np.abs(pos[:, -1]), "ok0": ok0, "ok1": ok1}


def window_trade(times, fut_bid, fut_ask, strike: float, expiry, call0, put0, call1, put1, r: float = 0.0,
                 hedge_every: int = HEDGE_EVERY) -> dict:
    """hedged_straddle for one window from timestamps: `times` (n+1,) the one-minute grid from the start to the end of
    the window, fut_bid / fut_ask on it, `expiry` the expiry stamp, call0 / put0 / call1 / put1 the (bid, ask) of the two
    legs at the start and at the end. Returns the same keys as floats."""
    t = _ns(times)
    if len(t) < 2 or (np.diff(t) != NS_MINUTE).any():
        raise ValueError("times must be a one-minute grid")
    tau = _years(t, _ns(expiry))
    pair = lambda x: (np.array([x[0]], float), np.array([x[1]], float))
    out = hedged_straddle(fut_bid, fut_ask, tau, strike, pair(call0), pair(put0), pair(call1), pair(put1), r, hedge_every)
    return {k: v[0].item() for k, v in out.items()}


# ------------------------------------------------------------------ 5. signal

def _earlier(x: np.ndarray, lookback: int) -> np.ndarray:
    """(T, ..., lookback): for row t the rows t-lookback .. t-1 of x (NaN where there is no such row). Time is axis 0."""
    x = np.asarray(x, float)
    pad = np.full((lookback,) + x.shape[1:], np.nan)
    return np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, x]), lookback, axis=0)[:len(x)]


def earlier_med_mad(x, lookback: int = LOOKBACK, min_days: int = MIN_DAYS):
    """med and s = 1.4826 * median absolute deviation of x over the `lookback` rows strictly before each row (time on
    axis 0, one row per day of one slot, root and model); NaN where fewer than `min_days` of them hold a value."""
    v = _earlier(np.where(np.isfinite(x), x, np.nan), lookback)
    n = np.isfinite(v).sum(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(v, -1)
        mad = np.nanmedian(np.abs(v - med[..., None]), -1)
    ok = n >= min_days
    return np.where(ok, med, np.nan), np.where(ok, MAD_SCALE * mad, np.nan), n


WHY = np.array(["", "no_x", "short_history", "zero_scale"], object)       # why there is no position (position_why)


def position_why(x, lookback: int = LOOKBACK, min_days: int = MIN_DAYS, clip: float = CLIP):
    """z = clip((x - med) / s, -clip, clip), med and s over the earlier `lookback` days (earlier_med_mad), and the reason
    where there is no position (z NaN): "no_x" (x missing), "short_history" (fewer than `min_days` earlier values),
    "zero_scale" (s = 0); "" where there is one."""
    x = np.asarray(x, float)
    med, s, n = earlier_med_mad(x, lookback, min_days)
    code = np.where(~np.isfinite(x), 1, np.where(n < min_days, 2, np.where(s > 0, 0, 3)))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(code == 0, np.clip((x - med) / s, -clip, clip), np.nan)
    return z, WHY[code]


def position(x, lookback: int = LOOKBACK, min_days: int = MIN_DAYS, clip: float = CLIP) -> np.ndarray:
    """The position z of position_why (NaN = no position)."""
    return position_why(x, lookback, min_days, clip)[0]


def earlier_mean(v, lookback: int = LOOKBACK, min_days: int = MIN_DAYS) -> np.ndarray:
    """The forecast of the reference with no model: mean of v (the realised variance of the slot) over the `lookback`
    rows strictly before each row; NaN where fewer than `min_days` of them hold a value."""
    w = _earlier(np.where(np.isfinite(v), v, np.nan), lookback)
    n = np.isfinite(w).sum(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(w, -1)
    return np.where(n >= min_days, m, np.nan)


def log_ratio(f, b) -> np.ndarray:
    """x = log(f / b); NaN unless both are finite and positive."""
    f, b = np.asarray(f, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(f) & np.isfinite(b) & (f > 0) & (b > 0)
        return np.where(ok, np.log(np.where(ok, f, 1.0) / np.where(ok, b, 1.0)), np.nan)


def add_signals(win: pd.DataFrame, models, lookback: int = LOOKBACK, min_days: int = MIN_DAYS, clip: float = CLIP,
                by_class: bool = True) -> pd.DataFrame:
    """Adds f_<m>, x_<m>, z_<m>, why_<m> for every model, for the reference REF and for the oracle ORACLE.

    win: one row per root, day and slot with `rv` (realised variance of the window), `b`, the forecast columns and,
    for the rule of the A20 note, the expiry class `cls` (expiry_class; NaN where the window has no option).
    models: {name: forecast column} or a list of forecast columns.
    The reference's f is the mean of `rv` over the `lookback` earlier rows (days) of the same root and slot, whatever
    their class. The history of x for med and s is the latest `lookback` earlier windows of the same root, slot and
    class in day order (whether or not they hold an x; at least `min_days` of them must). Without a `cls` column, or
    with by_class false, the class is ignored (A20 as first written).
    why_<m> is "" where z_<m> is a position, else "no_forecast" (f missing or not positive), "no_b",
    "short_history" or "zero_scale" (position_why)."""
    models = dict(models) if isinstance(models, dict) else {m: m for m in models}
    if REF in models or ORACLE in models:
        raise ValueError(f"'{REF}' and '{ORACLE}' are built here")
    if win.duplicated(["root", "day", "slot"]).any():
        raise ValueError("more than one row for a root, day and slot")
    out = win.sort_values(["root", "slot", "day"], kind="stable").copy()
    names = list(models) + [REF, ORACLE]
    f = {m: out[c].to_numpy(float) for m, c in models.items()}
    f[ORACLE] = out["rv"].to_numpy(float)
    f[REF] = np.full(len(out), np.nan)
    z = {m: np.full(len(out), np.nan) for m in names}
    why = {m: np.full(len(out), "", object) for m in names}
    b = out["b"].to_numpy(float)
    for rows in out.groupby(["root", "slot"], sort=False).indices.values():
        f[REF][rows] = earlier_mean(f[ORACLE][rows], lookback, min_days)
    keys = [out["root"].to_numpy(), out["slot"].to_numpy()]
    if by_class and "cls" in out.columns:
        keys.append(out["cls"].fillna(-1.0).to_numpy(float))       # the windows without an option: a group of their own, no x
    for rows in pd.Series(np.arange(len(out))).groupby(keys, sort=False).indices.values():
        x = np.stack([log_ratio(f[m][rows], b[rows]) for m in names], 1)
        zz, ww = position_why(x, lookback, min_days, clip)
        for i, m in enumerate(names):
            z[m][rows], why[m][rows] = zz[:, i], ww[:, i]
    with np.errstate(invalid="ignore"):
        for m in names:
            no_f = ~(np.isfinite(f[m]) & (f[m] > 0))
            out["f_" + m], out["x_" + m], out["z_" + m] = f[m], log_ratio(f[m], b), z[m]
            out["why_" + m] = np.where(why[m] == "no_x", np.where(no_f, "no_forecast", "no_b"), why[m])
    return out.sort_values(["root", "day", "slot"], kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ 6. liquidity rule

def liquidity_rule(q: pd.DataFrame, min_share: float = MIN_SHARE, max_spread: float = MAX_SPREAD, roots=None) -> pd.DataFrame:
    """The rule of A20 per root, from quotes alone. q: one row per window that counts (A20 note, d: the windows of the
    root for which an option of the primary sample exists; trade_table passes those) with `root` and the bid / ask of
    the chosen call and put at the start (c_bid0, c_ask0, p_bid0, p_ask0) and at the end (..1); a window whose
    straddle has no quote (or a missing side) has NaN there and counts as not quoted.
    share: share of the windows with a two-sided straddle quote at both ends; spread: median over the two-sided quotes
    (starts and ends together) of the straddle's quoted spread over its mid; passes: share >= min_share and
    spread < max_spread. roots: every root to report; one without a row in q has 0 windows and does not pass."""
    m0, s0, ok0 = straddle_quote(q["c_bid0"], q["c_ask0"], q["p_bid0"], q["p_ask0"])
    m1, s1, ok1 = straddle_quote(q["c_bid1"], q["c_ask1"], q["p_bid1"], q["p_ask1"])
    d = pd.DataFrame({"root": q["root"].to_numpy(), "both": ok0 & ok1, "r0": s0 / m0, "r1": s1 / m1})
    rows = []
    for root, g in d.groupby("root", sort=True):
        r = np.concatenate([g["r0"].to_numpy(), g["r1"].to_numpy()])
        r = r[np.isfinite(r)]
        share, spread = float(g["both"].mean()), float(np.median(r)) if len(r) else float("nan")
        rows.append({"root": root, "windows": len(g), "share": share, "spread": spread, "passes": bool(share >= min_share and spread < max_spread)})
    seen = {x["root"] for x in rows}
    rows += [{"root": r, "windows": 0, "share": float("nan"), "spread": float("nan"), "passes": False} for r in (roots if roots is not None else []) if r not in seen]
    out = pd.DataFrame(rows, columns=["root", "windows", "share", "spread", "passes"]).set_index("root")
    return out.sort_index() if roots is not None else out


# ------------------------------------------------------------------ 7. measures and the paired block bootstrap

def per_trade(win: pd.DataFrame, models=None) -> pd.DataFrame:
    """One row per window and model from a table with the trade columns (hedged_straddle) and z_<m> (add_signals).

    long_* is the profit of one long straddle before costs, cost_* the cost of one straddle; gross_* = z long_*,
    net_* = gross_* - |z| cost_*; `_b` in units of b, `_var` in units of variance, no suffix in price points.
    traded: the window is not skipped (column `skip` of `win` empty, when there is one), the model has a position (z
    defined) and the long straddle a profit and a cost (quotes at both ends). reason: "traded", else the window's
    `skip`, else the model's why_<m> (or "no_position"), else "no_profit". models: default every z_<m> column.
    The columns cls, primary, on_panel of `win` are carried when they are there."""
    models = list(models) if models is not None else [c[2:] for c in win.columns if c.startswith("z_")]
    base = [c for c in ("period", "root", "day", "slot", "cls", "primary", "on_panel") if c in win.columns]
    skip = win["skip"].fillna("").to_numpy(dtype=object) if "skip" in win.columns else np.full(len(win), "", object)
    parts = []
    for m in models:
        d = win[base].copy()
        d.insert(0, "model", m)
        z = win["z_" + m].to_numpy(float)
        d["z"], d["x"], d["f"], d["b"] = z, win["x_" + m].to_numpy(float), win["f_" + m].to_numpy(float), win["b"].to_numpy(float)
        for u, sfx in (("pnl", ""), ("pnl_var", "_var"), ("pnl_b", "_b")):
            lng, cst = win[u].to_numpy(float), win[u.replace("pnl", "cost")].to_numpy(float)
            d["long" + sfx], d["cost" + sfx] = lng, cst
            d["gross" + sfx], d["net" + sfx] = z * lng, z * lng - np.abs(z) * cst
        why = win["why_" + m].fillna("").to_numpy(dtype=object) if "why_" + m in win.columns else np.full(len(win), "", object)
        why = np.where((why == "") & ~np.isfinite(z), "no_position", why)
        fin = np.isfinite(win["pnl_b"].to_numpy(float)) & np.isfinite(win["cost_b"].to_numpy(float))
        reason = np.where(skip != "", skip, np.where(why != "", why, np.where(fin, "traded", "no_profit")))
        d["traded"], d["reason"] = reason == "traded", reason
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def skip_counts(trades: pd.DataFrame) -> pd.DataFrame:
    """Number of windows by reason (columns; "traded" first) for every root and model (rows) of a per-trade table."""
    c = trades.groupby(["root", "model", "reason"], sort=False).size().unstack("reason", fill_value=0)
    c = c.reindex(columns=["traded"] + sorted(k for k in c.columns if k != "traded"), fill_value=0)
    c.insert(0, "windows", c.sum(axis=1))
    c.columns.name = None
    return c.sort_index()


def sample_counts(win: pd.DataFrame) -> pd.DataFrame:
    """Per root, from the window table of trade_table: windows; with an option (an expiry after the session); in the
    primary sample and in the rest; by expiry class c0 .. c4; `ok` and `primary_ok` (windows with a profit, not
    skipped); `off_panel`: of the windows with an option, the share whose option is written on another future than the
    panel's contract (NaN without the column `on_panel`), and the same for the primary sample."""
    has = win["cls"].notna().to_numpy()
    prim = win["primary"].to_numpy(bool)
    ok = (win["skip"].fillna("").to_numpy(dtype=object) == "") if "skip" in win.columns else (win["status"].to_numpy(dtype=object) == "ok")
    d = pd.DataFrame({"root": win["root"].to_numpy(), "windows": 1, "option": has, "primary": prim, "rest": has & ~prim})
    for c in range(CLASS_MAX + 1):
        d[f"c{c}"] = win["cls"].to_numpy(float) == c
    d["ok"], d["primary_ok"] = ok, ok & prim
    out = d.groupby("root", sort=True).sum().astype(int)
    off = np.full(len(win), np.nan)
    if "on_panel" in win.columns:
        on = win["on_panel"].to_numpy(dtype=object)
        known = np.array([isinstance(v, (bool, np.bool_)) for v in on]) & has
        off[known] = [not v for v in on[known]]
    g = pd.DataFrame({"root": win["root"].to_numpy(), "off": off, "off_p": np.where(prim, off, np.nan)}).groupby("root", sort=True)
    out["off_panel"], out["off_panel_primary"] = g["off"].mean(), g["off_p"].mean()
    return out


def sample_mask(trades: pd.DataFrame, sample=None) -> np.ndarray:
    """Rows of a per-trade table in a sample: "primary" (the option expires on the trade day or the next weekday; the
    default when the table has the column `primary`), "rest" (a later expiry), "all" (the default without that
    column), or a boolean array of the table's length."""
    if sample is None:
        sample = "primary" if "primary" in trades.columns else "all"
    if isinstance(sample, str):
        if sample == "all":
            return np.ones(len(trades), bool)
        if sample not in ("primary", "rest"):
            raise ValueError("sample must be 'primary', 'rest', 'all' or a boolean array")
        p = trades["primary"].to_numpy(bool)
        return p if sample == "primary" else ~p & trades["cls"].notna().to_numpy()
    m = np.asarray(sample, bool)
    if m.shape != (len(trades),):
        raise ValueError("a sample mask must have one value per row of the table")
    return m


def in_sample(trades: pd.DataFrame, sample=None) -> pd.DataFrame:
    """The per-trade table with `traded` false outside the sample (sample_mask). Every day stays in the table, so that
    a day on which the sample has no trade counts as a day with zero profit."""
    return trades.assign(traded=trades["traded"].to_numpy(bool) & sample_mask(trades, sample))


def sharpe(x, ann: float = ANN) -> float:
    """Annualised Sharpe ratio of a daily series: mean / standard deviation (population) * sqrt(ann)."""
    x = np.asarray(x, float)
    sd = x.std() if len(x) else 0.0
    return float(x.mean() / sd * np.sqrt(ann)) if sd > 0 else float("nan")


def rank_corr(a, b) -> float:
    """Spearman rank correlation (mid ranks for ties); NaN with fewer than 3 pairs or a constant input."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def _block_indices(lengths, block, n_boot, seed):
    """The lines of spdcov.trend.block_indices, used only where that module cannot be imported (it needs numba)."""
    rng = np.random.default_rng(seed)
    cols, off = [], 0
    for T in lengths:
        nb = int(np.ceil(T / block))
        starts = rng.integers(0, T, (n_boot, nb))
        idx = (starts[:, :, None] + np.arange(block)[None, None]) % T
        cols.append(idx.reshape(n_boot, -1)[:, :T] + off)
        off += T
    return np.concatenate(cols, axis=1)


def block_indices(lengths, block: int = BLOCK, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, sum(lengths)) resampled day positions: circular blocks of `block` days drawn inside each period. This is
    the bootstrap of the trend study, spdcov.trend.block_indices, imported (tests/test_optvar.py checks the fallback
    against it)."""
    try:
        from spdcov.trend import block_indices as f
    except ImportError:
        f = _block_indices
    return f(list(lengths), block, n_boot, seed)


def day_grid(trades: pd.DataFrame, common: bool = True) -> pd.DataFrame:
    """The days of the measures: period, day, pos (0..T-1, periods in their order of appearance, days sorted inside).
    With `common` the days of a period start on the first day on which every model has a trade (the models are then
    measured on the same days); a later day on which a model has no trade counts for it as a day with zero profit."""
    per = trades["period"] if "period" in trades.columns else pd.Series("", index=trades.index)
    t = trades.assign(period=per.to_numpy())
    out = []
    for p, g in t.groupby("period", sort=False):
        days = pd.Index(g["day"].unique()).sort_values()
        if common:
            first = g[g["traded"]].groupby("model", sort=False)["day"].min()
            days = days[days >= first.max()] if len(first) else days[:0]
        out.append(pd.DataFrame({"period": p, "day": days}))
    grid = pd.concat(out, ignore_index=True)
    grid["pos"] = np.arange(len(grid))
    return grid


def _arrays(trades: pd.DataFrame, grid: pd.DataFrame, unit: str) -> dict:
    """{model: {pos, z, long, cost, gross, net}} of the trades on the days of the grid."""
    sfx = {"b": "_b", "var": "_var", "price": ""}[unit]
    per = trades["period"] if "period" in trades.columns else pd.Series("", index=trades.index)
    t = trades.assign(period=per.to_numpy())
    t = t[t["traded"]].merge(grid, on=["period", "day"], how="inner")
    out = {}
    for m in pd.unique(trades["model"]):
        g = t[t["model"] == m]
        out[m] = {"pos": g["pos"].to_numpy(np.int64), "z": g["z"].to_numpy(float), **{k: g[k + sfx].to_numpy(float) for k in ("long", "cost", "gross", "net")}}
    return out


def daily_sums(trades: pd.DataFrame, col: str = "gross_b", common: bool = True, sample=None) -> pd.DataFrame:
    """Days x models: the sum over roots and windows of `col` (0 on a day with no trade) in the sample (sample_mask)."""
    trades = in_sample(trades, sample)
    grid = day_grid(trades, common)
    arr = _arrays(trades.assign(**{"gross_b": trades[col]}), grid, "b")
    d = pd.DataFrame({m: np.bincount(a["pos"], a["gross"], minlength=len(grid)) for m, a in arr.items()})
    d.index = pd.MultiIndex.from_frame(grid[["period", "day"]])
    return d


def measures(trades: pd.DataFrame, unit: str = "b", ann: float = ANN, common: bool = True, sample=None) -> pd.DataFrame:
    """The measures of A20, one row per model. unit: "b" (profit in units of b, the default), "var" or "price".
    sample: the trades that count (sample_mask): by default the primary sample of the A20 note when the table has the
    column `primary`; "rest", "all" or a boolean array otherwise.

    trades, days; mean_abs_z; mean_long (mean profit of a long straddle over the model's trades, before costs);
    mean_gross, mean_net (mean profit per trade before and after costs); cost_per_trade (mean of |z| cost);
    sharpe_gross, sharpe_net (annualised, of the daily sum over roots and windows); rank_corr (Spearman, z against the
    profit of a long straddle before costs, all trades together)."""
    trades = in_sample(trades, sample)
    grid = day_grid(trades, common)
    T = len(grid)
    rows = []
    for m, a in _arrays(trades, grid, unit).items():
        n = len(a["z"])
        mean = lambda v: float(v.mean()) if n else float("nan")
        rows.append({"model": m, "trades": n, "days": T, "mean_abs_z": mean(np.abs(a["z"])), "mean_long": mean(a["long"]),
                     "mean_gross": mean(a["gross"]), "mean_net": mean(a["net"]), "cost_per_trade": mean(np.abs(a["z"]) * a["cost"]),
                     "sharpe_gross": sharpe(np.bincount(a["pos"], a["gross"], minlength=T), ann),
                     "sharpe_net": sharpe(np.bincount(a["pos"], a["net"], minlength=T), ann), "rank_corr": rank_corr(a["z"], a["long"])})
    return pd.DataFrame(rows).set_index("model")


def measures_by(trades: pd.DataFrame, by: str, sample="all", **kw) -> pd.DataFrame:
    """measures for each value of the column `by` (for example "cls" or "root") inside the sample: rows (value, model).
    Each value is measured as a strategy of its own: a day on which it has no trade counts as zero."""
    mask = sample_mask(trades, sample)
    col = trades[by]
    vals = sorted(pd.unique(col[mask & col.notna().to_numpy()]))
    parts = {v: measures(trades, sample=mask & (col == v).to_numpy(), **kw) for v in vals}
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, names=[by, "model"])
    return out


def _rank_corr_weighted(a: np.ndarray, b: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Spearman correlation of a and b (N,) in each of m samples in which pair i occurs W[j, i] times (mid ranks
    recomputed in every sample)."""
    def ranks(v):
        u, inv = np.unique(v, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        gw = np.add.reduceat(W[:, order], np.searchsorted(inv[order], np.arange(len(u))), axis=1)
        return (np.cumsum(gw, 1) - 0.5 * gw)[:, inv]
    ra, rb = ranks(a), ranks(b)
    n = W.sum(1)
    ma, mb = (W * ra).sum(1) / n, (W * rb).sum(1) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = (W * ra * rb).sum(1) / n - ma * mb
        return cov / np.sqrt(((W * ra * ra).sum(1) / n - ma ** 2) * ((W * rb * rb).sum(1) / n - mb ** 2))


def boot_stats(a: dict, T: int, idx: np.ndarray | None = None, ann: float = ANN, cells: int = 2_000_000) -> dict:
    """The statistics STATS of one model (a: its arrays from _arrays) in each resample of the days (`idx` (n_boot, T)
    day positions), or of the sample itself (idx None: scalars)."""
    one = idx is None
    idx = np.arange(T)[None] if one else idx
    cnt = np.bincount(a["pos"], minlength=T).astype(float)
    g, nt = np.bincount(a["pos"], a["gross"], minlength=T), np.bincount(a["pos"], a["net"], minlength=T)
    n = cnt[idx].sum(1)

    def sh(x):
        y = x[idx]
        return y.mean(1) / y.std(1) * np.sqrt(ann)

    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"mean_gross": g[idx].sum(1) / n, "mean_net": nt[idx].sum(1) / n, "sharpe_gross": sh(g), "sharpe_net": sh(nt)}
        rc = np.full(len(idx), np.nan)
        step = max(1, cells // max(len(a["z"]), 1))
        for s in range(0, len(idx) if len(a["z"]) > 2 else 0, step):
            rows = idx[s:s + step]
            m = len(rows)
            W = np.bincount((np.arange(m)[:, None] * T + rows).ravel(), minlength=m * T).reshape(m, T)[:, a["pos"]].astype(float)
            rc[s:s + step] = _rank_corr_weighted(a["z"], a["long"], W)
        out["rank_corr"] = rc
    return {k: float(v[0]) for k, v in out.items()} if one else out


def paired_table(trades: pd.DataFrame, pairs=None, unit: str = "b", block: int = BLOCK, n_boot: int = N_BOOT, seed: int = SEED,
                 ann: float = ANN, common: bool = True, sample=None) -> pd.DataFrame:
    """Model minus reference for each statistic of STATS with the 95% percentile interval of the paired block bootstrap
    over days (every root and window of a day stays together; blocks inside each period).

    pairs: list of (model, ref); ref None gives the model's own value and interval. Default: every model against REF.
    sample: as in measures. Rows: model, ref, stat, diff, lo, hi."""
    trades = in_sample(trades, sample)
    grid = day_grid(trades, common)
    arr = _arrays(trades, grid, unit)
    if pairs is None:
        pairs = [(m, REF) for m in arr if m != REF and REF in arr]
    lengths = grid.groupby("period", sort=False).size().tolist()
    T = len(grid)
    idx = block_indices(lengths, block, n_boot, seed)
    cache = {}

    def stat(m):
        if m not in cache:
            cache[m] = (boot_stats(arr[m], T, None, ann), boot_stats(arr[m], T, idx, ann))
        return cache[m]

    rows = []
    for m, ref in pairs:
        pm, bm = stat(m)
        pr, br = stat(ref) if ref is not None else ({k: 0.0 for k in STATS}, {k: 0.0 for k in STATS})
        for k in STATS:
            lo, hi = np.nanquantile(bm[k] - br[k], [0.025, 0.975])
            rows.append({"model": m, "ref": ref or "", "stat": k, "diff": pm[k] - pr[k], "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(rows, columns=["model", "ref", "stat", "diff", "lo", "hi"])


# ------------------------------------------------------------------ 8. tidy inputs -> per-trade table

def _stack(t) -> pd.DataFrame:
    """One table with a `root` column from a table or from a {root: table} dict."""
    if isinstance(t, dict):
        return pd.concat([v.assign(root=k) for k, v in t.items()], ignore_index=True)
    return t


def _group_codes(*cols) -> np.ndarray:
    """An integer code (0..G-1) for each row's combination of the columns."""
    n = len(cols[0])
    if not n:
        return np.zeros(0, np.int64)
    order = np.lexsort(cols[::-1])
    new = np.zeros(n, bool)
    for c in cols:
        s = c[order]
        new[1:] |= s[1:] != s[:-1]
    code = np.empty(n, np.int64)
    code[order] = np.cumsum(new)
    return code


def _index(code: np.ndarray, ns: np.ndarray, what: str):
    """A sorted index of a table of (instrument code, minute stamp): keys and row numbers. Rows with a negative code or
    no stamp are left out; stamps must be whole minutes and a pair must not occur twice."""
    rows = np.flatnonzero((code >= 0) & (ns != NAT))
    if (ns[rows] % NS_MINUTE != 0).any():
        raise ValueError(f"{what}: stamps must be whole minutes")
    key = code[rows].astype(np.int64) * (1 << 32) + ns[rows] // NS_MINUTE
    o = np.argsort(key, kind="stable")
    key = key[o]
    if (np.diff(key) == 0).any():
        raise ValueError(f"{what}: more than one row for the same instrument and minute")
    return key, rows[o]


def _find(index, q_code: np.ndarray, q_ns: np.ndarray, max_stale: int | None = 0, since=None):
    """For each query (code, stamp): the latest table row of that code at or before the stamp (the record that stands at
    that time), provided it is not more than `max_stale` minutes old (None: any age) and not earlier than the stamp
    `since` (None: no limit; an array that broadcasts against the queries). Returns the row (-1 where there is none)
    and how many minutes old it is (-1 where there is none)."""
    key, rows = index
    pos, age = np.full(q_code.shape, -1, np.int64), np.full(q_code.shape, -1, np.int64)
    valid = (q_code >= 0) & (q_ns != NAT)
    if not len(key) or not valid.any():
        return pos, age
    code = np.where(valid, q_code, 0).astype(np.int64)
    base = code * (1 << 32) + np.where(valid, q_ns, 0) // NS_MINUTE
    p = np.maximum(np.searchsorted(key, base, side="right") - 1, 0)
    k = key[p]
    old = base - k                                            # minutes, where the row is of the same code
    hit = valid & (k <= base) & (k >> 32 == code)
    if max_stale is not None:
        hit &= old <= max_stale
    if since is not None:
        s = np.asarray(since, np.int64)
        hit &= (k & ((1 << 32) - 1)) * NS_MINUTE >= np.where(s == NAT, 0, s)
    pos[hit], age[hit] = rows[p[hit]], old[hit]
    return pos, age


def _evening_before(ns, tz: str = TZ) -> np.ndarray:
    """For each stamp: minute EVENING (17:00) in zone `tz` of the calendar day before the stamp's day, the start of its
    trading day (int64 ns; NAT where there is no stamp). A record from then on can be the quote that stands at the
    stamp; an older one (the session of the day before) cannot."""
    ns = np.atleast_1d(np.asarray(ns, np.int64))
    out = np.full(ns.shape, NAT, np.int64)
    ok = ns != NAT
    if ok.any():
        midnight = _stamp(ns[ok]).tz_convert(tz).normalize()
        out[ok] = _ns(midnight - pd.Timedelta(minutes=1440 - EVENING))
    return out


def _take(v: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return np.where(pos >= 0, v[np.maximum(pos, 0)], np.nan) if len(v) else np.full(pos.shape, np.nan)


def _first_reason(n: int, conds) -> np.ndarray:
    """"ok", or the name of the first condition of the list [(mask, name), ...] that holds, for each of n rows."""
    status = np.full(n, "ok", object)
    for cond, name in conds:
        status[(status == "ok") & cond] = name
    return status


def _quote_stage(windows: pd.DataFrame, quotes, fut, defs: pd.DataFrame | None, max_stale: int | None, tz: str):
    """What quote_table and window_table share: every step that reads a quote, and no other. Nothing here computes an
    implied volatility, a break-even variance, a payoff or a signal, and nothing here reads a realised variance or a
    forecast (those columns of `windows`, if any, are carried untouched).

    Returns (w, parts): the window frame with the columns of quote_table but no status, and what the trade needs:
    the futures mid and half-spread on the minutes of each window, the expiry stamps, the eight quotes and the two
    lists of conditions [(mask, name), ...] for the start and for the end of the window."""
    quotes, fut = _stack(quotes), _stack(fut)
    w = windows.sort_values(["root", "day", "slot"], kind="stable").reset_index(drop=True)
    N = len(w)
    if not N:
        raise ValueError("no windows")
    if w.duplicated(["root", "day", "slot"]).any():
        raise ValueError("more than one row for a root, day and slot")
    s_ns, e_ns = _ns(w["start"]), _ns(w["end"])
    L, rem = np.divmod(e_ns - s_ns, NS_MINUTE)
    if (rem != 0).any() or (L <= 0).any() or (s_ns % NS_MINUTE != 0).any():
        raise ValueError("a window must start on a minute and last a positive whole number of minutes")
    if "session_end" not in w.columns:
        w["session_end"] = _stamp(pd.Series(e_ns).groupby([w["root"].to_numpy(), w["day"].to_numpy()]).transform("max").to_numpy())
    rcode, roots = pd.factorize(w["root"])
    ridx = pd.Index(roots)
    # the options: one code per (root, expiry, strike, side); the listed options of each day
    by_day = "day" in quotes.columns
    qr = ridx.get_indexer(quotes["root"])
    q_exp, q_k, q_call = _ns(quotes["expiry"]), quotes["strike"].to_numpy(float), _cp(quotes["cp"].to_numpy()) > 0
    q_ns, qb, qa = _ns(quotes["ts"]), quotes["bid"].to_numpy(float), quotes["ask"].to_numpy(float)
    if defs is None:
        code = _group_codes(qr, q_exp, q_k, q_call)
        dd = pd.DataFrame({"root": quotes["root"].to_numpy(), "expiry": _stamp(q_exp), "strike": q_k, "cp": np.where(q_call, 1, -1), "id": code})
        if by_day:
            dd.insert(1, "day", quotes["day"].to_numpy())
    else:
        d_exp, d_k, d_call = _ns(defs["expiry"]), defs["strike"].to_numpy(float), _cp(defs["cp"].to_numpy()) > 0
        both = _group_codes(np.r_[qr, ridx.get_indexer(defs["root"])], np.r_[q_exp, d_exp], np.r_[q_k, d_k], np.r_[q_call, d_call])
        code = both[:len(qr)]
        dd = pd.DataFrame({"root": defs["root"].to_numpy(), "expiry": _stamp(d_exp), "strike": d_k, "cp": np.where(d_call, 1, -1), "id": both[len(qr):]})
        if "day" in defs.columns:
            dd.insert(1, "day", defs["day"].to_numpy())
    dd = dd.drop_duplicates([c for c in ("root", "day", "id") if c in dd.columns])
    # the expiry (the same for every window of a root and day), its class, its future
    exp_ns = _ns(choose_windows(w.assign(S0=np.nan), dd)["expiry"])
    w["expiry"] = _stamp(exp_ns)
    w["cls"], w["primary"] = _expiry_class(s_ns, exp_ns, tz, CLASS_MAX)
    from_defs = defs is not None and any(c in defs.columns for c in ("underlying", "on_panel"))
    src = defs if from_defs else quotes
    attrs = [c for c in ("underlying", "on_panel") if c in src.columns]
    if attrs:
        src_day = "day" in src.columns
        if from_defs:
            first, s_exp = np.arange(len(defs)), d_exp
        else:
            dcode = pd.factorize(quotes["day"])[0] if by_day else np.zeros(len(quotes), np.int64)
            first = np.flatnonzero(~pd.DataFrame({"c": code, "d": dcode}).duplicated().to_numpy())     # one row per option and day
            s_exp = q_exp
        u = pd.DataFrame({"root": src["root"].to_numpy()[first], "exp": s_exp[first], **{c: src[c].to_numpy()[first] for c in attrs}})
        keys = ["root", "exp"]
        if src_day:
            u.insert(1, "day", src["day"].to_numpy()[first])
            keys = ["root", "day", "exp"]
        u = u.drop_duplicates()
        if u.duplicated(keys).any():
            bad = u[u.duplicated(keys, keep=False)].iloc[0]
            raise ValueError(f"the options of one expiry of a root and day must be written on one future ({bad['root']}, {_stamp([bad['exp']])[0]}): "
                             "keep one family per expiry")
        left = pd.DataFrame({"root": w["root"].to_numpy(), "exp": exp_ns})
        if src_day:
            left.insert(1, "day", w["day"].to_numpy())
        m = left.merge(u, on=keys, how="left")
        for c in attrs:
            w[c] = m[c].to_numpy()
    # a record counts as the quote of a window's times from the evening before its day on (note 2, g)
    since = _evening_before(s_ns, tz)
    # the future: mid and half-spread standing at each minute of each window
    if "symbol" in fut.columns and "underlying" in w.columns:
        fcode, names = pd.factorize(fut["root"].astype(str) + "\x00" + fut["symbol"].astype(str))
        wcode = pd.Index(names).get_indexer(w["root"].astype(str) + "\x00" + w["underlying"].astype(str))
    else:
        fcode, wcode = ridx.get_indexer(fut["root"]), rcode
    fb, fa = fut["bid"].to_numpy(float), fut["ask"].to_numpy(float)
    fq = two_sided(fb, fa)
    fm = fut["mid"].to_numpy(float) if "mid" in fut.columns else np.full(len(fut), np.nan)
    with np.errstate(invalid="ignore"):
        fm = np.where(np.isfinite(fm) & (fm > 0), fm, np.where(fq, 0.5 * (fb + fa), np.nan))
        fh = np.where(fq, 0.5 * (fa - fb), np.nan)
    findex = _index(np.asarray(fcode, np.int64), _ns(fut["ts"]), "fut")
    S0, S1, f_age0, f_age1, groups = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan), []
    for Lv in np.unique(L):
        rows = np.flatnonzero(L == Lv)
        grid = s_ns[rows, None] + np.arange(Lv + 1)[None] * NS_MINUTE
        pos, old = _find(findex, np.repeat(wcode[rows][:, None], grid.shape[1], 1), grid, max_stale, since[rows, None])
        Sm, Sh = _take(fm, pos), _take(fh, pos)                   # the record that stands at each minute; NaN where it has no mid
        groups.append((rows, grid, Sm, Sh))
        S0[rows], S1[rows] = Sm[:, 0], Sm[:, -1]
        f_age0[rows], f_age1[rows] = np.where(old[:, 0] >= 0, old[:, 0], np.nan), np.where(old[:, -1] >= 0, old[:, -1], np.nan)
    w["S0"], w["S1"], w["fut_stale0"], w["fut_stale1"] = S0, S1, f_age0, f_age1
    # the strike and the two legs
    ch = choose_windows(w, dd)
    w["strike"] = ch["strike"]
    leg = {"c": np.array([-1 if pd.isna(i) else int(i) for i in ch["call_id"]], np.int64),
           "p": np.array([-1 if pd.isna(i) else int(i) for i in ch["put_id"]], np.int64)}
    w["call_listed"], w["put_listed"] = leg["c"] >= 0, leg["p"] >= 0
    qindex = _index(np.where(qr >= 0, code, -1), q_ns, "quotes")
    q_old = quotes["age"].to_numpy(float) if "age" in quotes.columns else np.zeros(len(quotes))
    found, age, q = {}, {}, {}
    for side in ("c", "p"):
        for end, ns in (("0", s_ns), ("1", e_ns)):
            pos, old = _find(qindex, leg[side], ns, max_stale, since)
            q[f"{side}_bid{end}"], q[f"{side}_ask{end}"], found[side + end] = _take(qb, pos), _take(qa, pos), pos >= 0
            age[side + end] = old + _take(q_old, pos)
    for c in QUOTE_COLS:
        w[c] = q[c]
    for end in ("0", "1"):
        w["stale" + end] = np.where(found["c" + end] & found["p" + end], np.fmax(age["c" + end], age["p" + end]), np.nan)
    # the straddle's quote at the two ends, and what is wrong with it (quotes alone)
    mid0, spr0, ok0 = straddle_quote(q["c_bid0"], q["c_ask0"], q["p_bid0"], q["p_ask0"])
    mid1, spr1, ok1 = straddle_quote(q["c_bid1"], q["c_ask1"], q["p_bid1"], q["p_ask1"])
    w["mid0"], w["mid1"], w["spread0"], w["spread1"] = mid0, mid1, spr0, spr1
    with np.errstate(invalid="ignore"):
        wide0, wide1 = ok0 & (spr0 > WIDE_START * mid0), ok1 & (spr1 > WIDE_END * mid1)
    fin = np.isfinite
    start = [(exp_ns == NAT, "no_expiry"), (~fin(S0), "no_futures"), ((leg["c"] < 0) | (leg["p"] < 0), "missing_side"),
             (~(found["c0"] & found["p0"]), "no_quote_start"), (~ok0, "one_sided_start"), (wide0, "wide_start")]
    end = [(~fin(S1), "no_futures"), (~(found["c1"] & found["p1"]), "no_quote_end"), (~ok1, "one_sided_end"), (wide1, "wide_end")]
    return w, {"groups": groups, "exp_ns": exp_ns, "q": q, "start": start, "end": end}


def quote_table(windows: pd.DataFrame, quotes, fut, defs: pd.DataFrame | None = None, max_stale: int | None = MAX_STALE,
                tz: str = TZ) -> pd.DataFrame:
    """The quotes of the straddle of every window, and nothing derived from a payoff: the first half of window_table
    (A20/A21 note 2, j). The inputs are those of window_table; `windows` needs only root, day, slot, start, end.

    Returns the windows sorted by root, day, slot with: expiry, cls and primary (expiry_class, dates in zone `tz`),
    underlying and on_panel (when given), S0 and S1 (futures mid standing at the start and at the end), fut_stale0 /
    fut_stale1 (minutes of age of the futures record), strike, call_listed, put_listed, the eight quote columns
    QUOTE_COLS, stale0 / stale1 (minutes of age of the older leg's quote at the start / end), mid0, mid1, spread0,
    spread1 (the straddle's mid and quoted spread, NaN where a leg is not two-sided) and `status`: "ok" or the first
    of no_expiry, no_futures (start), missing_side, no_quote_start, one_sided_start, wide_start, no_futures (end),
    no_quote_end, one_sided_end, wide_end. It is the status of window_table but for the reasons that need an implied
    volatility or a payoff (bad_iv, no_gamma, no futures spread inside the window, no_profit), which are not looked at.
    liquidity_rule on this table is the liquidity rule of trade_table."""
    w, parts = _quote_stage(windows, quotes, fut, defs, max_stale, tz)
    w["status"] = _first_reason(len(w), parts["start"] + parts["end"])
    return w


def window_table(windows: pd.DataFrame, quotes, fut, defs: pd.DataFrame | None = None, r: float = 0.0,
                 hedge_every: int = HEDGE_EVERY, max_stale: int | None = MAX_STALE, tz: str = TZ) -> pd.DataFrame:
    """The long straddle of every window from the quote tables: choice of the option, quotes, hedged_straddle.

    windows: root, day, slot, start, end (minute stamps; a window is a whole number of minutes), optional session_end
             (default: the latest `end` of the root's day), and any other columns (rv, forecasts, flags), which are kept.
    quotes:  root, day, ts (minute stamp), expiry (stamp), strike, cp, bid, ask: one row per option and minute at which
             a record exists (the feed writes one only when the top of the book changes), or one row per option and
             window boundary with the quote that stands there. A table, or a dict {root: table without the root
             column}. `day` uses the labels of `windows`; without it the options of a root are taken as listed on
             every day. Optional: `age` (minutes by which the row's quote is older than its stamp: the boundary
             tables), `underlying` (the symbol of the future the option is written on) and `on_panel` (whether that
             future is the contract of the panel); the last two must be the same for every option of one expiry of a
             root and day.
    fut:     root, ts (minute stamp), bid, ask and optionally mid (default: the middle of bid and ask) of the future
             under the options, one row per minute with a record. A table or a dict {root: table}. With a column
             `symbol` (and `underlying` in quotes) the table may hold several futures of a root; a window then reads
             the future of its chosen expiry.
    defs:    optional definitions root, expiry, strike, cp (and day): the options listed. Default: the options with at
             least one row in `quotes` on the day. When it has `underlying` or `on_panel` they are read from it and
             not from `quotes` (an expiry without a quote row at any window boundary then still has its future).

    For each window: the nearest expiry strictly after the session end of the day; the futures mid at the start; the
    strike nearest that mid among the strikes listed for the expiry (choose_windows); the call and the put quote of
    that strike at the start and at the end. Reading a quote at a time (A20/A21 note 2, g): the last row at or before
    it, however old, but not from before 17:00 (zone `tz`) of the calendar day before the window's day; with
    `max_stale` an integer, not older than that many minutes either (0: the row of that very minute; 2 was the rule
    of the first run). The row found is the quote even when it is one-sided or empty (an older two-sided row is not
    used instead). The same rule gives the future at the start, at the end and at every minute of the window; a
    minute whose record has no mid takes the last mid inside the window.
    Stub quotes (note 2, h): no trade when the straddle's quoted spread at the start is above WIDE_START of its mid
    (wide_start), and none when the spread at the end is above WIDE_END of its mid (wide_end).

    Returns the windows sorted by root, day, slot with the columns of quote_table, the outputs of hedged_straddle,
    and `status` - "ok" or the first reason, in this order, for which the window has no trade: no_expiry, no_futures
    (start), missing_side, no_quote_start (a leg has no row), one_sided_start, wide_start, bad_iv (no implied
    volatility at the start), no_gamma (dollar gamma zero in floating point: the strike is too far from the money),
    no_futures (end, or no futures spread), no_quote_end, one_sided_end, wide_end, no_profit. A window with a wide
    quote keeps its b (the signal's history counts it like any other window without a trade)."""
    w, parts = _quote_stage(windows, quotes, fut, defs, max_stale, tz)
    N, q, exp_ns = len(w), parts["q"], parts["exp_ns"]
    strike, res = w["strike"].to_numpy(float), None
    for rows, grid, Sm, Sh in parts["groups"]:
        tau = _years(grid, exp_ns[rows][:, None])
        out = hedged_straddle(Sm - Sh, Sm + Sh, tau, strike[rows], (q["c_bid0"][rows], q["c_ask0"][rows]), (q["p_bid0"][rows], q["p_ask0"][rows]),
                              (q["c_bid1"][rows], q["c_ask1"][rows]), (q["p_bid1"][rows], q["p_ask1"][rows]), r, hedge_every, S_mid=Sm)
        if res is None:
            res = {k: np.full(N, np.nan) if v.dtype != bool else np.zeros(N, bool) for k, v in out.items()}
        for k, v in out.items():
            res[k][rows] = v
    for k, v in res.items():
        if k != "S0":
            w[k] = v
    fin = np.isfinite
    trade = [(~fin(res["iv0"]), "bad_iv"), (~fin(res["dollar_gamma"]), "no_gamma"), (~fin(res["S1"]) | ~fin(res["cost_fut"]), "no_futures")]
    w["status"] = _first_reason(N, parts["start"] + trade + parts["end"][1:] + [(~fin(res["pnl_b"]) | ~fin(res["cost_b"]), "no_profit")])
    return w


def trade_table(windows: pd.DataFrame, quotes, fut, models, defs: pd.DataFrame | None = None, r: float = 0.0,
                hedge_every: int = HEDGE_EVERY, max_stale: int | None = MAX_STALE, lookback: int = LOOKBACK, min_days: int = MIN_DAYS,
                clip: float = CLIP, liquid_only: bool = True, no_history: str = "no_history", details: bool = False,
                tz: str = TZ, by_class: bool = True):
    """A20 (with the A20 note) from the tidy tables to the per-trade table, one period at a time.

    windows: root, day, slot, start, end, `rv` (realised variance of the window), one forecast column per model, and
             optionally a flag column `no_history` (true: a window without history, never traded by any model; its
             quotes and realised variance still count in the histories of later windows), session_end, period.
    quotes, fut, defs, max_stale, tz: see window_table. models: {name: forecast column} or a list of forecast columns;
    the reference REF and the oracle ORACLE are added from `rv`.

    Steps: window_table (with the expiry class and the primary flag of every window); the liquidity rule of each root
    on its windows that have an option of the primary sample; add_signals (median and scale of x inside the class);
    per_trade. A window is skipped, for every model, with the first of: "no_history"; "illiquid_root" (the root fails
    the liquidity rule, unless `liquid_only` is false; all its windows, primary or not); the window's status when it
    is not "ok" (a stub quote, wide_start or wide_end, among them: note 2, h). Else a model has no trade there for its
    own reason (no_forecast, short_history, zero_scale).

    Returns (trades, counts): the per-trade table (per_trade: one row per window and model, with `traded`, `reason`,
    `cls`, `primary`) and the number of windows by reason for each root and model (skip_counts). With `details` also
    the window table (every root, with signals and `skip`) and the liquidity table. measures(trades) is then on the
    primary sample; measures(trades, sample="rest") and measures_by(trades, "cls") give the rest."""
    win = window_table(windows, quotes, fut, defs, r, hedge_every, max_stale, tz)
    liq = liquidity_rule(win[win["primary"].to_numpy(bool)], roots=sorted(pd.unique(win["root"])))
    win = add_signals(win, models, lookback, min_days, clip, by_class)
    status = win["status"].to_numpy(dtype=object)
    skip = np.where(status == "ok", "", status)
    if liquid_only:
        skip = np.where(win["root"].isin(liq.index[~liq["passes"]]).to_numpy(), "illiquid_root", skip)
    if no_history in win.columns:
        skip = np.where((win[no_history] == True).to_numpy(), "no_history", skip)       # noqa: E712
    win["skip"] = skip
    trades = per_trade(win)
    counts = skip_counts(trades)
    return (trades, counts, win, liq) if details else (trades, counts)
