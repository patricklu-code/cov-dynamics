"""Trend following with the risk set by a covariance forecast (amendment A14 of results/CONFIRMATION_PLAN_2.md).

Parts: (1) continuous prices per root from the raw one-minute bars; (2) signals; (3) risk models and the scaling
from session to close-to-close; (4) sizing rules, costs, accounting; (5) measures and the paired block bootstrap.
Every open detail is fixed in results/p_trend/DESIGN_NOTES.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
TREND = ROOT / "data" / "trend"
PRICES = TREND / "prices.npz"
ROOTS = ["BTC", "ETH", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
PERIODS = {
    "dev": {"tick": "tick_daily", "bars": "v2_daily", "panel": "bars_1m_v2.npz", "ticks": ""},
    "hold": {"tick": "hold_tick_daily", "bars": "hold_daily", "panel": "bars_1m_hold.npz", "ticks": "hold"},
    "pre17": {"tick": "pre17_tick_daily", "bars": "pre17_daily", "panel": "bars_1m_pre17.npz", "ticks": "pre17"},
}
PERIOD_DATES = {"pre17": ("2020-11-02", "2022-10-31"), "hold": ("2022-11-01", "2024-10-31"), "dev": ("2024-11-01", "2026-10-30")}
BAR_JOBS = [("GLBX-20261129-MJMDLXU5AJ", "GLBX-20261129-XXK5TR6RPU"), ("GLBX-20261128-DC6PGDRFJK", "GLBX-20261128-QN9DARAVTR"), None]
FIRST_DAY, LAST_DAY = "2020-11-02", "2026-10-30"
FLAGS = ["no_price", "half_day", "late_open", "stale_close", "roll", "roll_prev_stale", "roll_old", "roll_zero", "first", "kept",
         "roll_other"]
BIT = {n: 1 << k for k, n in enumerate(FLAGS)}
W0, W1, S0 = 510, 795, 515          # window of bar stamps 08:30..13:14; session start 08:35 (minutes of the day)
STALE_K = 260                       # a last bar stamped before 12:55 (k < 261) is a stale close
ANN_WEEKDAY, ANN_TARGET, TARGET = 261.0, 252.0, 0.10
MODELS = ["daily_ewma", "base_persistence", "base_ewma", "base_har_arith", "base_dcc_wins99", "fin_riem_ar_xs", "r3_eig_aj",
          "r3_rob_slot", "r3_avg", "oracle"]
FILE_MODELS = [m for m in MODELS if m not in ("daily_ewma", "oracle")]
RULES = ["A", "B", "C"]
REFS = ["base_har_arith", "base_ewma"]


def md(df: pd.DataFrame, index: bool = True, fmt: str = "{:.4g}") -> str:
    """A markdown table of a data frame (no extra package)."""
    d = df.reset_index() if index else df
    cell = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def load_series(name: str):
    from spdcov.data import standard_series
    return standard_series(name)


# ------------------------------------------------------------------ 1. prices

def panel_contracts() -> dict[str, pd.Series]:
    """Per root: date -> instrument id of the panel's contract on the panel's kept days (v2, hold, pre17; ETH 2021-22: pre)."""
    out = {r: [] for r in ROOTS}
    for file in ("bars_1m_pre17.npz", "bars_1m_pre.npz", "bars_1m_hold.npz", "bars_1m_v2.npz"):
        z = np.load(ROOT / "data" / "panel" / file)
        roots = [str(r) for r in z["roots"]]
        for i, r in enumerate(roots):
            if file == "bars_1m_pre.npz" and r != "ETH":
                continue
            out[r].append(pd.Series(z["contract"][:, i].astype(np.int64), index=pd.DatetimeIndex(z["dates"])))
    return {r: pd.concat(v).sort_index() for r, v in out.items()}


def load_all_bars(root: str) -> pd.DataFrame:
    """All one-minute bars of a root, both ranks, 2020-11 to 2026-10: ts (Chicago), iid, px, vol, rank; one row per (ts, iid)."""
    from pipeline import panel as pp
    parts = []
    for rank in (0, 1):
        for jobs in BAR_JOBS:
            df = pp.load_root(root, rank, jobs=[jobs[rank]] if jobs else None)
            parts.append(pd.DataFrame({"ts": df.index, "iid": df["instrument_id"].to_numpy().astype(np.int64),
                                       "px": df["close"].to_numpy(float), "vol": df["volume"].to_numpy(float), "rank": rank}))
    d = pd.concat(parts, ignore_index=True).sort_values(["ts", "rank"], kind="stable")
    return d.drop_duplicates(["ts", "iid"], keep="first").reset_index(drop=True)


def window_table(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Per (day, instrument): price at 08:35 and 13:15 by the panel's rules, and the rank-0 instrument of each day."""
    ts = pd.DatetimeIndex(bars["ts"])
    mod = np.asarray(ts.hour * 60 + ts.minute)
    keep = (mod >= W0) & (mod < W1)
    w = pd.DataFrame({"day": ts.normalize().tz_localize(None)[keep], "iid": bars["iid"].to_numpy()[keep], "k": mod[keep] - S0 + 1,
                      "px": bars["px"].to_numpy()[keep], "rank": bars["rank"].to_numpy()[keep]})
    key = ["day", "iid"]
    g = w.groupby(key, sort=True)
    tab = pd.DataFrame({"p1315": g["px"].last(), "last_k": g["k"].last()})
    tab["pre"] = w[w.k <= 0].groupby(key)["px"].last()
    tab["first"] = w[w.k >= 1].groupby(key)["px"].first()
    tab["n"] = w[w.k >= 1].groupby(key)["k"].nunique()
    tab["n"] = tab["n"].fillna(0)
    tab["p0835"] = tab["pre"].fillna(tab["first"])
    tab["late_open"] = tab["pre"].isna()
    rank0 = w[w["rank"] == 0].groupby("day")["iid"].last()
    return tab, rank0


def chain(days: pd.DatetimeIndex, chosen: dict, tab: dict, stale=None, kept: set | None = None) -> dict:
    """Overnight and session log returns per day, chained inside one instrument (no return crosses a roll).

    chosen: day -> instrument (missing = no price); tab: (day, instrument) -> (p0835, p1315, late_open, last_k, n);
    stale(instrument, day) -> last close of the instrument in the 24 hours before 13:15 of `day`, or None."""
    n = len(days)
    out = {"ovn": np.zeros(n), "sess": np.zeros(n), "iid": np.full(n, -1, np.int64), "p0835": np.full(n, np.nan),
           "p1315": np.full(n, np.nan), "flags": np.zeros(n, np.int64)}
    by_day: dict = {}
    for (d, x) in tab:
        by_day.setdefault(d, []).append(x)
    prev_day, prev_iid = None, None
    for t, d in enumerate(days):
        c = chosen.get(d)
        row = tab.get((d, c)) if c is not None else None
        fl = 0
        if kept is not None and d in kept:
            fl |= BIT["kept"]
        if row is None:
            out["flags"][t] = fl | BIT["no_price"]
            continue
        p0, p1, late, last_k, ntr = row
        if late:
            fl |= BIT["late_open"]
        if last_k < STALE_K + 1:
            fl |= BIT["stale_close"] | BIT["half_day"]
        if ntr < 140:
            fl |= BIT["half_day"]
        out["sess"][t] = np.log(p1 / p0)
        out["iid"][t], out["p0835"][t], out["p1315"][t] = c, p0, p1
        if prev_day is None:
            fl |= BIT["first"]
        elif c == prev_iid:
            out["ovn"][t] = np.log(p0 / tab[(prev_day, c)][1])
        else:
            fl |= BIT["roll"]
            new_prev = tab.get((prev_day, c))
            pm = new_prev[1] if new_prev is not None else None
            if pm is None and stale is not None:
                pm = stale(c, prev_day)
                if pm is not None:
                    fl |= BIT["roll_prev_stale"]
            if pm is not None:
                out["ovn"][t] = np.log(p0 / pm)
            else:
                old = tab.get((d, prev_iid))
                if old is not None:
                    out["ovn"][t] = np.log(old[0] / tab[(prev_day, prev_iid)][1])
                    fl |= BIT["roll_old"]
                else:
                    # another instrument of the root with a price on both days (the one that traded most minutes today)
                    both = [(tab[(d, x)][4], x) for x in by_day.get(d, ()) if (prev_day, x) in tab]
                    if both:
                        x = max(both)[1]
                        out["ovn"][t] = np.log(tab[(d, x)][0] / tab[(prev_day, x)][1])
                        fl |= BIT["roll_other"]
                    else:
                        fl |= BIT["roll_zero"]
        out["flags"][t] = fl
        prev_day, prev_iid = d, c
    return out


def daily_history(root: str) -> dict:
    """Weekday close-to-close log returns 2019-01..2020-10 from the daily bars of both ranks (signal history only).
    hist_flags: 1 no price, 2 roll, 4 old instrument's return used, 8 zero return at a roll."""
    import databento as db
    days = pd.bdate_range("2019-01-01", "2020-10-30")
    base = ROOT / "data" / "raw" / "GLBX.MDP3" / "ohlcv-1d"
    empty = {"hist_days": days.to_numpy().astype("datetime64[D]"), "hist_ret": np.zeros(len(days)), "hist_flags": np.ones(len(days), np.int64),
             "last": {}}
    files = {rank: sorted(base.glob(f"*/glbx-mdp3-*.ohlcv-1d.{root}.v.{rank}.dbn.zst")) for rank in (0, 1)}
    if not files[0]:
        return empty
    parts = []
    for rank in (0, 1):
        for f in files[rank]:
            df = db.DBNStore.from_file(f).to_df()
            if len(df):
                parts.append(pd.DataFrame({"day": df.index.tz_localize(None).normalize(), "iid": df["instrument_id"].to_numpy().astype(np.int64),
                                           "px": df["close"].to_numpy(float), "rank": rank}))
    if not parts:
        return empty
    d = pd.concat(parts, ignore_index=True)
    d = d[d.day.dt.dayofweek < 5].sort_values(["day", "rank"]).drop_duplicates(["day", "iid"], keep="first")
    close = {(day, iid): px for day, iid, px in zip(d.day, d.iid, d.px)}
    chosen = d[d["rank"] == 0].groupby("day")["iid"].last().to_dict()
    ret, fl = np.zeros(len(days)), np.zeros(len(days), np.int64)
    prev_day, prev_iid = None, None
    for t, day in enumerate(days):
        c = chosen.get(day)
        if c is None:
            fl[t] = 1
            continue
        if prev_day is not None:
            if c == prev_iid:
                ret[t] = np.log(close[(day, c)] / close[(prev_day, c)])
            else:
                fl[t] = 2
                if (prev_day, c) in close:
                    ret[t] = np.log(close[(day, c)] / close[(prev_day, c)])
                elif (day, prev_iid) in close:
                    ret[t] = np.log(close[(day, prev_iid)] / close[(prev_day, prev_iid)])
                    fl[t] |= 4
                else:
                    fl[t] |= 8
        prev_day, prev_iid = day, c
    last = {iid: px for (day, iid), px in close.items() if day == prev_day} if prev_day is not None else {}
    return {"hist_days": days.to_numpy().astype("datetime64[D]"), "hist_ret": ret, "hist_flags": fl, "last": last}


def build_root(root: str, contract: pd.Series) -> dict:
    """The continuous series of one root over all weekdays FIRST_DAY..LAST_DAY (DESIGN_NOTES section 1)."""
    bars = load_all_bars(root)
    tab, rank0 = window_table(bars)
    days = pd.bdate_range(FIRST_DAY, LAST_DAY)
    chosen = {d: int(c) for d, c in rank0.items()}
    chosen.update({d: int(c) for d, c in contract.items()})
    rows = {k: (r.p0835, r.p1315, bool(r.late_open), int(r.last_k), int(r.n)) for k, r in zip(tab.index, tab.itertuples())}
    ts_ns = pd.DatetimeIndex(bars["ts"]).as_unit("ns").asi8
    iid_all, px_all = bars["iid"].to_numpy(), bars["px"].to_numpy()

    def stale(c: int, day: pd.Timestamp):
        hi = pd.Timestamp(day + pd.Timedelta(hours=13, minutes=15), tz="America/Chicago").as_unit("ns").value
        m = (iid_all == c) & (ts_ns < hi) & (ts_ns >= hi - 24 * 3600 * 10 ** 9)
        return float(px_all[m][-1]) if m.any() else None

    out = chain(days, chosen, rows, stale=stale, kept=set(contract.index))
    hist = daily_history(root)
    t0 = int(np.flatnonzero((out["flags"] & BIT["first"]) > 0)[0])
    pm = hist["last"].get(int(out["iid"][t0]))
    if pm is not None and t0 == 0:
        out["ovn"][t0] = np.log(out["p0835"][t0] / pm)
    out.update({"days": days.to_numpy().astype("datetime64[D]"), "hist_days": hist["hist_days"], "hist_ret": hist["hist_ret"],
                "hist_flags": hist["hist_flags"]})
    return out


def half_spreads(days: np.ndarray, p1315: np.ndarray) -> pd.DataFrame:
    """Per root and period: half of the median over kept days of (median quoted spread of the day / 13:15 price)."""
    px = pd.DataFrame(p1315, index=pd.DatetimeIndex(days), columns=ROOTS)
    rows = []
    for period, cfg in PERIODS.items():
        q = pd.read_csv(ROOT / "data" / "ticks" / cfg["ticks"] / "stats_quotes.csv", parse_dates=["date"])
        if period == "pre17":
            e = pd.read_csv(ROOT / "data" / "ticks" / "pre" / "stats_quotes.csv", parse_dates=["date"])
            q = pd.concat([q, e[e.root == "ETH"]])
        for r, g in q.groupby("root"):
            rel = g["median_spread"].to_numpy() / px[r].reindex(g["date"]).to_numpy()
            rel = rel[np.isfinite(rel) & (rel > 0)]
            rows.append({"period": period, "root": r, "days": len(rel), "half_spread": 0.5 * float(np.median(rel))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. signals (DESIGN_NOTES section 2)

VOL_SPAN, VOL_START = 32, 10
EWMAC = ((4, 16, 0.75), (8, 32, 0.53), (16, 64, 0.375), (32, 128, 0.265))
MOM = (21, 63, 126)
KF_FIRST, KF_EVERY, KF_BURN = 60, 20, 20
KF_START = (np.log(0.1), 0.0, np.log(1e-3))
KF_BOUNDS = ((-14.0, 4.0),) * 3
CAP = 2.0
FAMILIES = ["ewmac", "mom", "kalman"]


@njit(cache=True)
def ewma_vol(r: np.ndarray, span: int, start: int) -> np.ndarray:
    """sigma_t from an EWMA of squared returns (alpha = 2/(span+1)); NaN before the `start`-th return."""
    n = len(r)
    out = np.full(n, np.nan)
    if n < start:
        return out
    a = 2.0 / (span + 1.0)
    v = 0.0
    for t in range(start):
        v += r[t] * r[t]
    v /= start
    out[start - 1] = np.sqrt(v)
    for t in range(start, n):
        v = (1.0 - a) * v + a * r[t] * r[t]
        out[t] = np.sqrt(v)
    return out


@njit(cache=True)
def ewma(x: np.ndarray, span: int) -> np.ndarray:
    """EWMA with alpha = 2/(span+1), started at the first value."""
    a = 2.0 / (span + 1.0)
    out = np.empty(len(x))
    e = x[0]
    for t in range(len(x)):
        e = (1.0 - a) * e + a * x[t]
        out[t] = e
    return out


@njit(cache=True)
def llt_filter(y: np.ndarray, s_eps: float, s_eta: float, s_zeta: float):
    """Kalman filter of the local linear trend model. Returns (log likelihood from the third observation,
    filtered slope, filtered standard deviation of the slope)."""
    n = len(y)
    slope, sd = np.empty(n), np.empty(n)
    m, b = y[0], 0.0
    p11, p12, p22 = 1e6, 0.0, 1e6
    ll = 0.0
    for t in range(n):
        if t > 0:
            m = m + b
            p11 = p11 + 2.0 * p12 + p22 + s_eta
            p12 = p12 + p22
            p22 = p22 + s_zeta
        v = y[t] - m
        f = p11 + s_eps
        k1, k2 = p11 / f, p12 / f
        m, b = m + k1 * v, b + k2 * v
        p22 = p22 - k2 * p12
        p12 = p12 - k1 * p12
        p11 = p11 - k1 * p11
        if t >= 2:
            ll += -0.5 * (np.log(2.0 * np.pi * f) + v * v / f)
        slope[t], sd[t] = b, np.sqrt(max(p22, 1e-300))
    return ll, slope, sd


def llt_fit(y: np.ndarray) -> np.ndarray:
    """Maximum likelihood estimate of the three variances (returned as variances)."""
    from scipy.optimize import minimize
    res = minimize(lambda th: -llt_filter(y, np.exp(th[0]), np.exp(th[1]), np.exp(th[2]))[0], np.array(KF_START), method="L-BFGS-B",
                   bounds=KF_BOUNDS)
    return np.exp(res.x)


def kalman_signal(y: np.ndarray, first: int = KF_FIRST, every: int = KF_EVERY, burn: int = KF_BURN) -> np.ndarray:
    """Slope over its filtered standard deviation, parameters refitted every `every` observations on the past only,
    divided by the mean absolute value of the same quantity over the past under the parameters in force."""
    n = len(y)
    out = np.full(n, np.nan)
    for j in range(first - 1, n, every):
        var = llt_fit(y[:j + 1])
        hi = min(j + every, n)
        _, slope, sd = llt_filter(y[:hi], var[0], var[1], var[2])
        z = slope / sd
        scale = np.abs(z[burn:j + 1]).mean()
        out[j:hi] = z[j:hi] / scale if scale > 0 else 0.0
    return out


def root_signals(r: np.ndarray) -> dict[str, np.ndarray]:
    """Member signals (capped), family signals and the combined signal from one root's daily log returns."""
    n = len(r)
    sig = ewma_vol(r, VOL_SPAN, VOL_START)
    logp = np.cumsum(r)
    p = np.exp(logp)
    t = np.arange(n)
    members = {}
    for fast, slow, scalar in EWMAC:
        x = (ewma(p, fast) - ewma(p, slow)) / (p * sig) * scalar if n else np.empty(0)
        members[f"ewmac_{fast}_{slow}"] = np.where(t >= slow, x, np.nan)
    for L in MOM:
        x = np.full(n, np.nan)
        if n > L:
            x[L:] = (logp[L:] - logp[:-L]) / (sig[L:] * np.sqrt(L))
        members[f"mom_{L}"] = x
    kal = np.full(n, np.nan)
    if n > VOL_START + KF_FIRST:
        y = np.cumsum(r[VOL_START:] / sig[VOL_START - 1:-1])
        kal[VOL_START:] = kalman_signal(y)
    members["kalman"] = kal
    members = {k: np.clip(v, -CAP, CAP) for k, v in members.items()}
    fam = {f: _nanmean([v for k, v in members.items() if k.startswith(f)]) for f in FAMILIES}
    comb = np.clip(_nanmean(list(fam.values())), -CAP, CAP)
    return {"members": members, "families": fam, "combined": comb, "vol": sig}


def _nanmean(parts: list[np.ndarray]) -> np.ndarray:
    x = np.stack(parts)
    ok = np.isfinite(x)
    cnt = ok.sum(0)
    return np.where(cnt > 0, np.where(ok, x, 0.0).sum(0) / np.maximum(cnt, 1), np.nan)


def signal_panel(ret: np.ndarray, ok: np.ndarray) -> dict:
    """Signals on a (days, assets) grid: computed on each asset's days with a price, carried forward to every day;
    zero where nothing is defined yet. Row t holds the signal known at the close of day t."""
    days, n = ret.shape
    keys = FAMILIES + ["combined"]
    out = {k: np.zeros((days, n)) for k in keys}
    members = {}
    for i in range(n):
        idx = np.flatnonzero(ok[:, i])
        s = root_signals(ret[idx, i])
        last = np.maximum.accumulate(np.where(ok[:, i], np.arange(days), -1))     # last day with a price up to t
        pos = np.searchsorted(idx, last)                                           # its position among the priced days
        cols = {**s["families"], "combined": s["combined"]}
        for k in keys:
            v = np.where(last >= 0, cols[k][np.minimum(pos, max(len(idx) - 1, 0))] if len(idx) else np.nan, np.nan)
            out[k][:, i] = np.where(np.isfinite(v), v, 0.0)
        for k, v in s["members"].items():
            members.setdefault(k, []).append(v)
    out["cap_share"] = {k: float(np.mean([np.mean(np.abs(v[np.isfinite(v)]) >= CAP) if np.isfinite(v).any() else 0.0 for v in vs]))
                        for k, vs in members.items()}
    return out


# ------------------------------------------------------------------ 3. inputs and risk models (DESIGN_NOTES section 3)

@dataclass
class Inputs:
    dates: np.ndarray            # (W,) weekdays
    ovn: np.ndarray              # (W, n) overnight log returns
    sess: np.ndarray             # (W, n) session log returns
    has_price: np.ndarray        # (W, n)
    hist_ret: np.ndarray         # (H, n) daily log returns before dates[0] (signal history only)
    hist_ok: np.ndarray          # (H, n)
    kept: np.ndarray             # (T,) position in `dates` of each kept day of the period (rows of the series)
    cov: np.ndarray              # (T, n, n) realised session matrices
    forecasts: dict              # model -> (T, n, n) forecast of cov[j] from cov[:j], NaN where none
    half_spread: np.ndarray      # (n,)
    roots: list = field(default_factory=list)
    first_test: int = 200


def load_inputs(period: str, series: str) -> Inputs:
    from spdcov.data import forecast_path
    name = PERIODS[period][series]
    s = load_series(name)
    z = np.load(PRICES)
    dates, roots = z["dates"], [str(r) for r in z["roots"]]
    cols = [roots.index(r) for r in s.roots]
    kept = np.searchsorted(dates, s.dates.astype(dates.dtype))
    assert (dates[kept] == s.dates.astype(dates.dtype)).all()
    forecasts = {m: np.load(forecast_path(name, m))["F"] for m in FILE_MODELS}
    hs = pd.read_csv(TREND / "half_spread.csv")
    hs = hs[hs.period == period].set_index("root")["half_spread"].reindex(s.roots).to_numpy()
    assert np.isfinite(hs).all()
    return Inputs(dates, z["ovn"][:, cols], z["sess"][:, cols], (z["flags"][:, cols] & BIT["no_price"]) == 0, z["hist_ret"][:, cols],
                  (z["hist_flags"][:, cols] & 1) == 0, kept, s.cov, forecasts, hs, list(s.roots))


def scale_factors(r_kept: np.ndarray, cov: np.ndarray, window: int = 250, min_days: int = 20) -> np.ndarray:
    """k[j, i] = sum of squared kept-day returns / sum of realised session variance over kept days j-window..j-1."""
    T, n = r_kept.shape
    c2 = np.concatenate([np.zeros((1, n)), np.cumsum(r_kept ** 2, 0)])
    cd = np.concatenate([np.zeros((1, n)), np.cumsum(np.einsum("tii->ti", cov), 0)])
    k = np.full((T, n), np.nan)
    for j in range(min_days, T):
        lo = max(0, j - window)
        k[j] = (c2[j] - c2[lo]) / (cd[j] - cd[lo])
    return k


def daily_ewma(r_kept: np.ndarray, lam: float = 0.94, start: int = 20) -> np.ndarray:
    """S[j] = EWMA of outer products of the kept-day close-to-close returns before day j; NaN before `start`."""
    T, n = r_kept.shape
    S = np.full((T, n, n), np.nan)
    if T <= start:
        return S
    S[start] = r_kept[:start].T @ r_kept[:start] / start
    for j in range(start + 1, T):
        S[j] = lam * S[j - 1] + (1.0 - lam) * np.outer(r_kept[j - 1], r_kept[j - 1])
    return S


def har_standin(cov: np.ndarray) -> np.ndarray:
    """F~[j] = [C[j-1] + mean C[j-5..j-1] + mean C[j-22..j-1]] / 3 for j >= 22 (NaN before): the HAR form with fixed
    equal coefficients, used only to set the leverage constant of rule A on the days before the first test day."""
    T = len(cov)
    c = np.concatenate([np.zeros((1,) + cov.shape[1:]), np.cumsum(cov, 0)])
    F = np.full(cov.shape, np.nan)
    for j in range(22, T):
        F[j] = (cov[j - 1] + (c[j] - c[j - 5]) / 5.0 + (c[j] - c[j - 22]) / 22.0) / 3.0
    return F


def scale(F: np.ndarray, k: np.ndarray) -> np.ndarray:
    """D^(1/2) F D^(1/2) with D = diag(k), batched."""
    d = np.sqrt(k)
    return F * d[..., :, None] * d[..., None, :]


def model_matrices(inp: Inputs, r_kept: np.ndarray, k: np.ndarray) -> dict:
    """model -> (session matrices, close-to-close matrices) on the test rows."""
    j = np.arange(inp.first_test, len(inp.kept))
    out = {}
    for m, F in inp.forecasts.items():
        if not np.isfinite(F[j]).all():
            raise ValueError(f"{m}: missing forecast on a test row")
        out[m] = (F[j], scale(F[j], k[j]))
    S = daily_ewma(r_kept)[j]
    out["daily_ewma"] = (scale(S, 1.0 / k[j]), S)
    out["oracle"] = (inp.cov[j], scale(inp.cov[j], k[j]))
    return {m: out[m] for m in MODELS if m in out}


# ------------------------------------------------------------------ 4. sizing, costs, accounting (DESIGN_NOTES section 4)

def quad(w: np.ndarray, F: np.ndarray) -> np.ndarray:
    return np.einsum("ti,tij,tj->t", w, F, w)


def size(rule: str, s: np.ndarray, Fc: np.ndarray, L: float) -> np.ndarray:
    """Weights (days, n) from signals s (days, n) and close-to-close forecast matrices Fc (days, n, n)."""
    vol = np.sqrt(np.einsum("tii->ti", Fc))
    if rule == "A":
        return L * s / vol
    x = s / vol if rule == "B" else np.linalg.solve(Fc, (s * vol)[..., None])[..., 0]
    v = quad(x, Fc)
    g = np.where(v > 0, TARGET / np.sqrt(ANN_TARGET) / np.sqrt(np.where(v > 0, v, 1.0)), 0.0)
    return x * g[:, None]


def leverage_constant(inp: Inputs, sig_prev: np.ndarray, r_kept: np.ndarray, k: np.ndarray) -> float:
    """L of rule A: the HAR stand-in under rule A has 10% forecast volatility on average over kept days 22..first_test-1."""
    j = np.arange(22, inp.first_test)
    Fc = scale(har_standin(inp.cov[:inp.first_test])[j], k[j])
    u = sig_prev[inp.kept[j]] / np.sqrt(np.einsum("tii->ti", Fc))
    vol = np.sqrt(ANN_TARGET * quad(u, Fc))
    vol = vol[vol > 0]
    return float(TARGET / vol.mean())


def prepare(inp: Inputs) -> dict:
    """Everything that does not depend on the risk model: signals, kept-day returns, scaling factors, L."""
    ret = np.concatenate([inp.hist_ret, inp.ovn + inp.sess])
    ok = np.concatenate([inp.hist_ok, inp.has_price])
    H = len(inp.hist_ret)
    sp = signal_panel(ret, ok)
    prev = {}
    for key in FAMILIES + ["combined"]:
        full = np.concatenate([np.zeros((1, ret.shape[1])), sp[key]])[:-1]          # row t = signal at the close of day t-1
        prev[key] = full[H:]
    r_kept = (inp.ovn + inp.sess)[inp.kept]
    k = scale_factors(r_kept, inp.cov)
    L = leverage_constant(inp, prev["combined"], r_kept, k)
    return {"sig_prev": prev, "r_kept": r_kept, "k": k, "L": L, "cap_share": sp["cap_share"]}


def backtest(inp: Inputs, prep: dict | None = None, signal: str = "combined", models: list | None = None, rules: list | None = None) -> dict:
    """Weights and returns for every rule and model. Weight of a kept test day uses the signal at the previous
    weekday's close and the forecast row of the day; on other weekdays of the test span the weights are held."""
    prep = prepare(inp) if prep is None else prep
    j = np.arange(inp.first_test, len(inp.kept))
    kd = inp.kept[j]                                         # weekday positions of the kept test days
    span = np.arange(kd[0], kd[-1] + 1)                      # all weekdays, first to last test date
    slot = np.searchsorted(kd, span, side="right") - 1       # last kept test day at or before each weekday
    bucket = np.searchsorted(kd, span, side="left")          # first kept test day at or after each weekday
    s = prep["sig_prev"][signal][kd]
    mats = model_matrices(inp, prep["r_kept"], prep["k"])
    r_day = (inp.ovn + inp.sess)[span]
    out = {"dates": inp.dates[span], "kept_dates": inp.dates[kd], "bucket": bucket, "L": prep["L"], "signal": s, "roots": inp.roots, "res": {}}
    for rule in (rules or RULES):
        for m in (models or list(mats)):
            Fs, Fc = mats[m]
            w = size(rule, s, Fc, prep["L"])
            wd = w[slot]
            dw = np.abs(np.diff(wd, axis=0, prepend=wd[:1]))
            out["res"][(rule, m)] = {
                "w": w, "gross": (wd * r_day).sum(1), "cost": (dw * inp.half_spread).sum(1), "turn": dw.sum(1),
                "r_sess": (w * inp.sess[kd]).sum(1), "v_sess": quad(w, Fs), "r_c2c": (w * prep["r_kept"][j]).sum(1), "v_c2c": quad(w, Fc),
                "rv_sess": quad(w, inp.cov[j]), "lev": np.abs(w).sum(1), "maxw": np.abs(w).max(1),
            }
    out["cond"] = {m: np.linalg.cond(mats[m][1]) for m in (models or list(mats))}
    return out


# ------------------------------------------------------------------ 5. measures and bootstrap (DESIGN_NOTES section 5)

def sharpe(x: np.ndarray) -> float:
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(ANN_WEEKDAY)) if sd > 0 else float("nan")


def qlike_z(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    z2 = np.maximum(r * r / v, 1e-12)
    return z2 - np.log(z2) - 1.0


def max_drawdown(x: np.ndarray) -> float:
    c = np.concatenate([[0.0], np.cumsum(x)])
    return float((np.maximum.accumulate(c) - c).max())


def vol_of_vol(x: np.ndarray, window: int = 20) -> float:
    if len(x) < window + 1:
        return float("nan")
    v = pd.Series(x).rolling(window).std(ddof=0).to_numpy()[window - 1:] * np.sqrt(ANN_WEEKDAY)
    return float(v.std())


def measures(parts: list[dict]) -> dict:
    """Measures of one rule and model from the result dicts of one or several periods (concatenated in the order given)."""
    cat = lambda k: np.concatenate([p[k] for p in parts])
    gross, cost, turn = cat("gross"), cat("cost"), cat("turn")
    net = gross - cost
    rs, vs, rc, vc, rv = cat("r_sess"), cat("v_sess"), cat("r_c2c"), cat("v_c2c"), cat("rv_sess")
    w = cat("lev")
    out = {
        "sharpe_gross": sharpe(gross), "sharpe_net": sharpe(net), "ret_net_ann": float(net.mean() * ANN_WEEKDAY),
        "vol_net_ann": float(net.std() * np.sqrt(ANN_WEEKDAY)), "fvol_c2c_ann": float(np.sqrt(vc.mean() * ANN_TARGET)),
        "rv_over_target_sess": float(np.sqrt((rs ** 2).sum() / vs.sum())), "rv_over_target_c2c": float(np.sqrt((rc ** 2).sum() / vc.sum())),
        "var_z_sess": float((rs / np.sqrt(vs)).var()), "qlike_sess": float(qlike_z(rs, vs).mean()),
        "var_z_c2c": float((rc / np.sqrt(vc)).var()), "qlike_c2c": float(qlike_z(rc, vc).mean()),
        "qlike_rv_sess": float((rv / vs - np.log(rv / vs) - 1.0).mean()),
        "vol_of_vol20": float(np.mean([vol_of_vol(p["gross"] - p["cost"]) for p in parts])) if len(parts) > 1 else vol_of_vol(net),
        "worst_day": float(net.min()), "max_drawdown": max_drawdown(net), "turnover": float(turn.mean() * ANN_WEEKDAY),
        "cost_per_year": float(cost.mean() * ANN_WEEKDAY), "gross_lev_mean": float(w.mean()), "gross_lev_max": float(w.max()),
        "max_abs_w": float(cat("maxw").max()), "n_weekdays": int(len(net)), "n_kept": int(len(rs)),
    }
    return out


def block_indices(lengths: list[int], block: int = 20, n_boot: int = 5000, seed: int = 0) -> np.ndarray:
    """(n_boot, sum(lengths)) resampled positions: circular blocks of `block` days drawn inside each period."""
    rng = np.random.default_rng(seed)
    cols, off = [], 0
    for T in lengths:
        nb = int(np.ceil(T / block))
        starts = rng.integers(0, T, (n_boot, nb))
        idx = (starts[:, :, None] + np.arange(block)[None, None]) % T
        cols.append(idx.reshape(n_boot, -1)[:, :T] + off)
        off += T
    return np.concatenate(cols, axis=1)


def _bucket_sums(parts: list[dict], buckets: list[np.ndarray]) -> dict:
    """Per kept test day (all periods concatenated): sums over its weekdays of the weekday series."""
    out = {k: [] for k in ("n", "net1", "net2", "turn")}
    for p, b in zip(parts, buckets):
        T = len(p["r_sess"])
        net = p["gross"] - p["cost"]
        out["n"].append(np.bincount(b, minlength=T).astype(float))
        out["net1"].append(np.bincount(b, net, minlength=T))
        out["net2"].append(np.bincount(b, net ** 2, minlength=T))
        out["turn"].append(np.bincount(b, p["turn"], minlength=T))
    return {k: np.concatenate(v) for k, v in out.items()}


def boot_stats(parts: list[dict], buckets: list[np.ndarray], idx: np.ndarray | None) -> dict:
    """The bootstrapped statistics of one rule and model: arrays (n_boot,), or scalars for idx None (the sample itself)."""
    b = _bucket_sums(parts, buckets)
    cat = lambda k: np.concatenate([p[k] for p in parts])
    q, z = qlike_z(cat("r_sess"), cat("v_sess")), cat("r_sess") / np.sqrt(cat("v_sess"))
    qc, zc = qlike_z(cat("r_c2c"), cat("v_c2c")), cat("r_c2c") / np.sqrt(cat("v_c2c"))
    take = (lambda x: x[None, :]) if idx is None else (lambda x: x[idx])
    n = take(b["n"]).sum(1)
    mean = take(b["net1"]).sum(1) / n
    var = take(b["net2"]).sum(1) / n - mean ** 2
    out = {"sharpe_net": mean / np.sqrt(var) * np.sqrt(ANN_WEEKDAY), "qlike_sess": take(q).mean(1), "var_z_sess": take(z).var(1),
           "qlike_c2c": take(qc).mean(1), "var_z_c2c": take(zc).var(1), "turnover": take(b["turn"]).sum(1) / n * ANN_WEEKDAY}
    return out if idx is not None else {k: float(v[0]) for k, v in out.items()}


def paired(parts_m: list[dict], parts_ref: list[dict], buckets: list[np.ndarray], idx: np.ndarray) -> dict:
    """Model minus reference for each statistic, with the percentile interval of the paired block bootstrap; for
    QLIKE and turnover also the ratio minus one."""
    bm, br = boot_stats(parts_m, buckets, idx), boot_stats(parts_ref, buckets, idx)
    pm, pr = boot_stats(parts_m, buckets, None), boot_stats(parts_ref, buckets, None)
    out = {}
    for k in bm:
        lo, hi = np.quantile(bm[k] - br[k], [0.025, 0.975])
        out[k] = {"diff": pm[k] - pr[k], "lo": float(lo), "hi": float(hi)}
        if k.startswith("qlike") or k == "turnover":
            lo, hi = np.quantile(bm[k] / br[k] - 1.0, [0.025, 0.975])
            out[k + "_rel"] = {"diff": pm[k] / pr[k] - 1.0, "lo": float(lo), "hi": float(hi)}
    return out


# ------------------------------------------------------------------ 6. one period: run, tables, files

SERIES_KEYS = ("gross", "cost", "turn", "r_sess", "v_sess", "r_c2c", "v_c2c", "rv_sess", "lev", "maxw")
MEASURE_COLS = ["sharpe_gross", "sharpe_net", "rv_over_target_sess", "rv_over_target_c2c", "vol_net_ann", "var_z_sess", "qlike_sess",
                "var_z_c2c", "qlike_c2c", "qlike_rv_sess", "vol_of_vol20", "worst_day", "max_drawdown", "turnover", "cost_per_year"]


def run_period(period: str, series: str) -> dict:
    """The whole study on one period and series: every rule and model with the combined signal, and each signal
    family alone under rule A with base_har_arith."""
    inp = load_inputs(period, series)
    prep = prepare(inp)
    bt = backtest(inp, prep)
    fam = {f: backtest(inp, prep, signal=f, models=["base_har_arith"], rules=["A"]) for f in FAMILIES}
    return {"inp": inp, "prep": prep, "bt": bt, "fam": fam}


def measures_table(parts_by_key: dict) -> pd.DataFrame:
    """Rows (rule, model) from {(rule, model): [result dict per period]}."""
    rows = [{"rule": r, "model": m, **measures(parts)} for (r, m), parts in parts_by_key.items()]
    return pd.DataFrame(rows)


def paired_table(parts_by_key: dict, buckets: list[np.ndarray], n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Rows (rule, model, ref, stat): model minus reference with the bootstrap interval."""
    lengths = [len(p["r_sess"]) for p in next(iter(parts_by_key.values()))]
    idx = block_indices(lengths, 20, n_boot, seed)
    rows = []
    for (r, m), parts in parts_by_key.items():
        for ref in REFS:
            if m == ref or (r, ref) not in parts_by_key:
                continue
            for stat, v in paired(parts, parts_by_key[(r, ref)], buckets, idx).items():
                rows.append({"rule": r, "model": m, "ref": ref, "stat": stat, **v})
    return pd.DataFrame(rows)


def fmt_ci(d: float, lo: float, hi: float, pct: bool = False, nd: int = 2) -> str:
    k = 100.0 if pct else 1.0
    u = "%" if pct else ""
    return f"{d * k:+.{nd}f}{u} [{lo * k:+.{nd}f}, {hi * k:+.{nd}f}]"


def rule_tables_md(meas: pd.DataFrame, pair: pd.DataFrame) -> list[str]:
    """One markdown table per sizing rule: the measures of A14 and the paired differences with intervals."""
    L = []
    P = pair.set_index(["rule", "model", "ref", "stat"]) if len(pair) else None

    def ci(rule, m, ref, stat, pct=False):
        if P is None or (rule, m, ref, stat) not in P.index:
            return "-"
        x = P.loc[(rule, m, ref, stat)]
        return fmt_ci(x["diff"], x["lo"], x["hi"], pct)

    for rule in RULES:
        g = meas[meas.rule == rule]
        L += [f"### Rule {rule}", "",
              "| model | Sharpe gross | Sharpe net | net Sharpe - har_arith | net Sharpe - base_ewma | realised/target session | realised/target c2c | "
              "ann. vol net | var z session | QLIKE session | QLIKE session vs har_arith | var z c2c | QLIKE c2c | QLIKE rv session | vol of 20d vol | worst day | max drawdown | "
              "turnover /yr | turnover vs har_arith | cost /yr |", "|" + "---|" * 20]
        for _, x in g.iterrows():
            m = x["model"]
            L.append(f"| {m} | {x.sharpe_gross:.2f} | {x.sharpe_net:.2f} | {ci(rule, m, 'base_har_arith', 'sharpe_net')} | {ci(rule, m, 'base_ewma', 'sharpe_net')} | "
                     f"{x.rv_over_target_sess:.3f} | {x.rv_over_target_c2c:.3f} | {x.vol_net_ann:.4f} | {x.var_z_sess:.3f} | {x.qlike_sess:.3f} | "
                     f"{ci(rule, m, 'base_har_arith', 'qlike_sess_rel', True, )} | {x.var_z_c2c:.3f} | {x.qlike_c2c:.3f} | {x.qlike_rv_sess:.4f} | {x.vol_of_vol20:.4f} | "
                     f"{x.worst_day:.4f} | {x.max_drawdown:.4f} | {x.turnover:.1f} | {ci(rule, m, 'base_har_arith', 'turnover_rel', True)} | {x.cost_per_year:.4f} |")
        L.append("")
    return L


def write_period(out_dir: Path, period: str, series: str, run: dict) -> dict:
    """Files of one period and series: returns.npz, weights.npz, measures.csv/.md, paired.csv, families.csv,
    weights_summary.csv, info.json."""
    import json
    out_dir.mkdir(parents=True, exist_ok=True)
    bt, inp, prep = run["bt"], run["inp"], run["prep"]
    keys = list(bt["res"])
    np.savez_compressed(out_dir / "returns.npz", dates=bt["dates"], kept_dates=bt["kept_dates"], bucket=bt["bucket"],
                        keys=np.array([f"{r}|{m}" for r, m in keys]), **{k: np.stack([bt["res"][x][k] for x in keys]) for k in SERIES_KEYS})
    np.savez_compressed(out_dir / "weights.npz", keys=np.array([f"{r}|{m}" for r, m in keys]), w=np.stack([bt["res"][x]["w"] for x in keys]),
                        signal=bt["signal"], roots=np.array(bt["roots"]), kept_dates=bt["kept_dates"])
    by_key = {k: [v] for k, v in bt["res"].items()}
    meas = measures_table(by_key)
    pair = paired_table(by_key, [bt["bucket"]])
    meas.to_csv(out_dir / "measures.csv", index=False)
    pair.to_csv(out_dir / "paired.csv", index=False)
    fam = pd.DataFrame([{"family": f, **{k: v for k, v in measures([b["res"][("A", "base_har_arith")]]).items()
                                         if k in ("sharpe_gross", "sharpe_net", "vol_net_ann", "turnover", "cost_per_year")}} for f, b in run["fam"].items()])
    fam.to_csv(out_dir / "families.csv", index=False)
    ws = []
    for (r, m), v in bt["res"].items():
        c = bt["cond"][m]
        ws.append({"rule": r, "model": m, "gross_lev_mean": v["lev"].mean(), "gross_lev_min": v["lev"].min(), "gross_lev_max": v["lev"].max(),
                   "max_abs_w": v["maxw"].max(), "max_abs_w_root": bt["roots"][int(np.abs(v["w"]).max(0).argmax())],
                   "mean_net_exposure": v["w"].sum(1).mean(), "cond_median": float(np.median(c)), "cond_max": float(c.max())})
    ws = pd.DataFrame(ws)
    ws.to_csv(out_dir / "weights_summary.csv", index=False)
    lev = pd.DataFrame({m: bt["res"][("B", m)]["lev"] for m in bt["cond"]}, index=pd.DatetimeIndex(bt["kept_dates"]))
    lev_q = lev.groupby(lev.index.to_period("Q")).mean()
    lev_q.to_csv(out_dir / "gross_leverage_rule_B_by_quarter.csv")
    s = bt["signal"]
    info = {"period": period, "series": series, "name": PERIODS[period][series], "n_assets": len(inp.roots), "roots": inp.roots,
            "kept_days": int(len(inp.kept)), "test_days": int(len(bt["kept_dates"])), "weekdays_in_span": int(len(bt["dates"])),
            "first_test": str(bt["kept_dates"][0]), "last_test": str(bt["kept_dates"][-1]), "L_rule_A": prep["L"],
            "half_spread": dict(zip(inp.roots, inp.half_spread.tolist())),
            "combined_signal": {"mean_abs": float(np.abs(s).mean()), "share_at_cap": float((np.abs(s) >= CAP).mean()), "share_zero": float((s == 0).mean()),
                                "mean": float(s.mean())},
            "member_share_at_cap_full_history": prep["cap_share"],
            "scale_factor_mean_on_test_days": dict(zip(inp.roots, prep["k"][inp.first_test:].mean(0).tolist()))}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1))
    L = [f"# {period} / {series} (`{PERIODS[period][series]}`): measures per sizing rule and risk model", "",
         f"{info['test_days']} kept test days, {info['weekdays_in_span']} weekdays from {info['first_test']} to {info['last_test']}, {info['n_assets']} assets. "
         f"Rule A leverage constant L = {prep['L']:.5f}. Differences are model minus reference with the 95% interval of the paired block bootstrap "
         "(20-day blocks, 5000 resamples, seed 0). Definitions: `results/p_trend/DESIGN_NOTES.md`.", ""]
    L += rule_tables_md(meas, pair)
    L += ["### Signal families alone, rule A, base_har_arith", "", md(fam, index=False), ""]
    (out_dir / "measures.md").write_text("\n".join(L))
    return {"meas": meas, "pair": pair, "fam": fam, "ws": ws, "info": info, "lev_q": lev_q}


def load_parts(folder: Path) -> tuple[dict, np.ndarray, dict]:
    """{(rule, model): result dict} and the bucket vector from a returns.npz written by write_period."""
    z = np.load(folder / "returns.npz")
    keys = [tuple(str(k).split("|")) for k in z["keys"]]
    parts = {k: {name: z[name][i] for name in SERIES_KEYS} for i, k in enumerate(keys)}
    return parts, z["bucket"], {"dates": z["dates"], "kept_dates": z["kept_dates"]}
