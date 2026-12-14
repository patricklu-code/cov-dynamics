"""d_synth: the index-against-sectors trade of amendment A22 (spdcov/optdisp.py) end to end on a simulated market.

A smoke test of the code, not a result. No market data is read.

    py -m experiments.d_synth            # prints the tables and writes them into results/d_dispersion/MECHANICS.md

The market (make_world). Eleven sectors and an index. The true variance of sector i in window k of day d is
base_i * pattern[k] * level_i[d] * lognormal noise, the level a persistent daily series with a part common to all
sectors. One-minute returns have a one-factor correlation: the loading of sector i is sqrt(rho) * c_i, rho a
persistent daily series between `rho_lo` and `rho_hi`. The index return is the weighted sum of the sector returns plus
an independent residual (R-squared drawn per day in `r2`). Nights carry `out_share` of a session's variance.
The market's forecast of a window: the pattern times a slow average of each level over earlier days, and a slow, noisy
average of rho. Every option is priced by Black-76 on its fund's variance clock: total implied variance from now to
expiry = (1 + premium) * the market's forecast summed over the time left, so that holding the trade over a window is
charged (1 + premium_index) * the market's index variance less sum_i w_i^2 (1 + premium_sector) * the market's sector
variance. Expiries: Fridays 16:00 New York for every fund (monthly only for the funds of `monthly`); the funds of
`midweek` also have a Wednesday expiry, which the other sectors do not list, and the index an option that expires
every day at 16:00: the trade must take neither. Strikes on a grid (coarser on the
sectors), quoted spreads `spread_sector` and `spread_index` of the mid, a share `drop` of the option quote rows
missing and a share `wide` of them with a spread of 60% of the mid.
The weights given to the trade are the true ones plus a small error, so that a small weight is sometimes negative.
Models (forecast matrices), all with the same good variance forecast (the pattern times the level expected from
yesterday's): `m_true` with the true correlation of the window; `m_corr` with the correlation expected from
yesterday's rho; `m_flat` with a constant correlation; `m_noise` with a correlation that moves like rho but is
independent of it.
spdcov.optdisp adds each model's `var-only` signal, the reference with no model and the oracle.

identity_table: a Black-Scholes market with constant volatilities, the check of the payoff identity.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import optdisp as od
from spdcov import optvar as ov

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "results" / "d_dispersion" / "MECHANICS.md"
BEGIN, END = "<!-- d_synth:begin -->", "<!-- d_synth:end -->"
SECTORS, INDEX, TZ = od.SECTORS, od.INDEX, od.TZ
W_TRUE = np.array([0.30, 0.13, 0.11, 0.10, 0.06, 0.035, 0.085, 0.005, 0.025, 0.022, 0.09])    # sum 0.962; XLB small: its fitted weight is sometimes negative
VOLS = np.array([0.24, 0.20, 0.16, 0.22, 0.13, 0.28, 0.18, 0.20, 0.17, 0.20, 0.22])           # annualised, all hours
LOAD = np.array([1.08, 1.02, 0.94, 1.05, 0.88, 0.90, 1.06, 1.04, 0.86, 0.95, 1.00])           # c_i
S_INIT = np.array([230.0, 50.0, 150.0, 220.0, 80.0, 90.0, 140.0, 90.0, 80.0, 42.0, 100.0, 600.0])   # the index last
PATTERN = (1.6, 0.9, 0.7, 1.0)
MODELS = ["m_true", "m_corr", "m_flat", "m_noise"]
VO = od.VARONLY
PAIRS = [("m_true", "m_flat"), ("m_true", "m_true" + VO), ("m_corr", "m_flat"), ("m_corr", "m_corr" + VO), ("m_flat", "m_flat" + VO), ("m_noise", "m_noise" + VO),
         ("m_corr", ov.REF), (ov.ORACLE, ov.REF), (ov.ORACLE, None)]
WORLDS = {"base": {},
          "low": {"rho_lo": 0.0, "rho_hi": 0.20, "prem_index": 0.02, "prem_sector": 0.08, "iv_noise_sector": 0.02},
          "tiny": {"rho_lo": 0.0, "rho_hi": 0.06, "prem_index": 0.0, "prem_sector": 0.10, "iv_noise_sector": 0.05},
          "night": {"out_corr_shift": 0.30}}
TEXT = {"base": "World `base`: correlation between 0.2 and 0.8.",
        "low": "World `low`: correlation between 0.0 and 0.2, the sectors' premium (8%) above the index's (2%), 2% noise in the sectors' "
               "implied volatility: the implied cross term B is about a third of b_I.",
        "tiny": "World `tiny`: correlation between 0.0 and 0.06, no premium on the index, 10% on the sectors, 5% noise in the sectors' implied "
                "volatility: the implied cross term B is near zero and often negative.",
        "night": "World `night`: as `base`, with the correlation of the nights 0.30 above that of the sessions (true and priced), so that "
                 "B, which is read from the variance to expiry, is not the cross term the market charges for the window."}
WRITTEN, DIFF, NOTE = "as written: x = log(f / B), profit over B", "x = (f - B) / b_I, profit over b_I", "A22 note: x = (f - B) / b_I over b_I, leg of the start"
VARIANTS = {WRITTEN: ("B", "log", "both"), "x = log(f / B), profit over b_I": ("bI", "log", "both"), DIFF: ("bI", "diff", "both"),
            NOTE: ("bI", "diff", "start")}                    # unit, signal, signal leg; the last is what the driver runs


def _ar(rng, phi: float, sd: float, T: int) -> np.ndarray:
    x, e = np.zeros(T), sd * rng.normal(size=T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x


def corr_matrix(rho) -> np.ndarray:
    """One-factor correlation matrices (..., n, n) for the array rho (...): loadings clip(sqrt(rho) c_i, 0, 0.97)."""
    lam = np.clip(np.sqrt(np.asarray(rho, float))[..., None] * LOAD, 0.0, 0.97)
    R = lam[..., :, None] * lam[..., None, :]
    i = np.arange(len(LOAD))
    R[..., i, i] = 1.0
    return R


def cov_matrix(v, rho) -> np.ndarray:
    s = np.sqrt(np.asarray(v, float))
    return corr_matrix(rho) * s[..., :, None] * s[..., None, :]


def make_world(n_days: int = 600, seed: int = 0, n_slots: int = 4, L: int = 70, rho_lo: float = 0.2, rho_hi: float = 0.8, phi_r: float = 0.9,
               sd_r: float = 0.45, slot_sd: float = 0.15, out_share: float = 0.5, out_corr_shift: float = 0.0, prem_index: float = 0.08,
               prem_sector: float = 0.05, spread_index: float = 0.02, spread_sector: float = 0.08, fund_spread_index: float = 1e-4,
               fund_spread_sector: float = 2e-4, iv_noise_index: float = 0.002, iv_noise_sector: float = 0.006, mkt_noise: float = 0.15,
               halflife: float = 20.0, phi: float = 0.9, level_sd: float = 0.2, idio_sd: float = 0.08, noise_sd: float = 0.2, burn: int = 100,
               step_index: float = 0.002, step_sector: float = 0.005, each_index: int = 20, each_sector: int = 8, drop: float = 0.01,
               wide: float = 0.005, w_noise: float = 0.004, shrink: float = 0.05, monthly=("XLRE",), midweek=("XLE",), daily_index: bool = True,
               r2=(0.97, 0.995)) -> dict:
    """The tidy inputs of spdcov.optdisp.trade_table (see the module text): windows (day, slot, start, end, session_end
    and what only a simulated market knows), quotes (root, day, ts, expiry, strike, cp, bid, ask; a row for every
    listed option at every window boundary), fut (root, ts, bid, ask, mid; every minute of the session), panel
    (w, F, C, Cbar, var_only) and the truth (true matrices, the market's forecasts, premiums)."""
    rng = np.random.default_rng(seed)
    n, D, K, M = len(SECTORS), n_days, n_slots, n_slots * L
    funds = SECTORS + [INDEX]
    days = pd.bdate_range("2025-01-02", periods=D)
    at = lambda h, m: ov._ns(pd.DatetimeIndex([d + pd.Timedelta(hours=h, minutes=m) for d in days]).tz_localize(TZ))
    open_ns, exp_ns = at(9, 35), at(16, 0)
    sess_end_ns = open_ns + M * ov.NS_MINUTE
    stretch = np.append(open_ns[1:] - sess_end_ns[:-1], 1160 * ov.NS_MINUTE) / ov.NS_MINUTE          # minutes out of session after day d
    pattern = np.resize(np.asarray(PATTERN, float), K)
    pattern = pattern / pattern.mean()
    # levels of the variances and of the correlation
    l = _ar(rng, phi, level_sd, burn + D)[:, None] + np.stack([_ar(rng, phi, idio_sd, burn + D) for _ in range(n)], 1)
    level_all = np.exp(l)
    slow = pd.DataFrame(level_all).ewm(halflife=halflife).mean().shift(1).to_numpy()[burn:]          # earlier days only
    l_prev, level = l[burn - 1:-1], level_all[burn:]
    q_all = _ar(rng, phi_r, sd_r, burn + D)
    q_slow = pd.Series(q_all).ewm(halflife=halflife).mean().shift(1).to_numpy()[burn:]
    q_prev, q = q_all[burn - 1:-1], q_all[burn:]
    q_other = _ar(rng, phi_r, sd_r, burn + D)[burn:]
    rho_of = lambda x: rho_lo + (rho_hi - rho_lo) / (1.0 + np.exp(-x))
    rho = rho_of(q[:, None] + slot_sd * rng.normal(size=(D, K)))                                    # true, by window
    rho_day, rho_fc, rho_noise = rho_of(q), rho_of(phi_r * q_prev), rho_of(q_other)
    rho_mkt = rho_of(q_slow + mkt_noise * rng.normal(size=D))
    rho_bar = 0.5 * (rho_lo + rho_hi)
    base = VOLS ** 2 / 252.0 / (1.0 + out_share) / K                                                 # mean true variance of a window
    shape = base[None, None, :] * pattern[None, :, None]
    v = shape * level[:, None, :] * np.exp(noise_sd * rng.normal(size=(D, K, n)) - 0.5 * noise_sd ** 2)
    m = shape * slow[:, None, :]                                                                     # the market's forecast of each window
    fg = shape * np.exp(phi * l_prev)[:, None, :]                                                    # the good variance forecast
    # one-minute returns of the sessions
    lam = np.clip(np.sqrt(rho)[..., None] * LOAD, 0.0, 0.97)
    ret = (lam[:, :, None, :] * rng.normal(size=(D, K, L))[..., None] + np.sqrt(1.0 - lam ** 2)[:, :, None, :] * rng.normal(size=(D, K, L, n)))
    ret = ret * np.sqrt(v / L)[:, :, None, :]
    S_true = cov_matrix(v, rho)                                                                      # (D, K, n, n)
    core = np.einsum("i,dkij,j->dk", W_TRUE, S_true, W_TRUE)
    R2 = rng.uniform(r2[0], r2[1], size=D)
    resid = (1.0 / R2 - 1.0)[:, None] * core
    ret_I = ret @ W_TRUE + rng.normal(size=(D, K, L)) * np.sqrt(resid / L)[..., None]
    # the nights (before the open of day d): the level of the day before, the correlation of the day before plus the shift
    night_rho = lambda r: np.clip(r + out_corr_shift, 0.02, 0.95)
    on_true = out_share * base[None] * K * np.roll(level, 1, axis=0)
    lam_o = np.clip(np.sqrt(night_rho(np.roll(rho_day, 1)))[:, None] * LOAD, 0.0, 0.97)
    ovn = (lam_o * rng.normal(size=D)[:, None] + np.sqrt(1.0 - lam_o ** 2) * rng.normal(size=(D, n))) * np.sqrt(on_true)
    core_o = np.einsum("i,dij,j->d", W_TRUE, cov_matrix(on_true, night_rho(np.roll(rho_day, 1))), W_TRUE)
    ovn_I = ovn @ W_TRUE + rng.normal(size=D) * np.sqrt((1.0 / R2 - 1.0) * core_o)
    ovn[0], ovn_I[0] = 0.0, 0.0
    R_all = np.concatenate([ret.reshape(D, M, n), ret_I.reshape(D, M, 1)], 2)                        # (D, M, 12), the index last
    lp = np.log(S_INIT)[None, None, :] + np.cumsum(np.concatenate([ovn, ovn_I[:, None]], 1), 0)[:, None, :]
    lp = lp + np.concatenate([np.zeros((D, 1, n + 1)), np.cumsum(R_all, 1)], 1)
    lp[1:] += np.cumsum(R_all.sum(1), 0)[:-1, None, :]
    S = np.exp(lp)                                                                                   # (D, M + 1, 12)
    # the market's variance clocks, one per fund
    r2bar = 0.5 * (r2[0] + r2[1])
    mI = np.einsum("i,dkij,j->dk", W_TRUE, cov_matrix(m, rho_mkt[:, None]), W_TRUE) / r2bar
    on_m = out_share * m.sum(1)                                                                      # the night after the session of day d
    on_mI = np.einsum("i,dij,j->d", W_TRUE, cov_matrix(on_m, night_rho(rho_mkt)), W_TRUE) / r2bar
    mm, night = np.concatenate([m, mI[..., None]], 2), np.concatenate([on_m, on_mI[:, None]], 1)
    Dm = mm.sum(1)
    C0 = np.concatenate([np.zeros((1, n + 1)), np.cumsum(Dm + night, 0)[:-1]])                       # at the open of day d
    Cb = C0[:, None, :] + np.concatenate([np.zeros((D, 1, n + 1)), np.cumsum(mm, 1)], 1)             # at the window boundaries
    Cexp = C0 + Dm + night * ((exp_ns - sess_end_ns) / ov.NS_MINUTE / stretch)[:, None]              # at 16:00 of day d
    prem = np.r_[np.full(n, prem_sector), prem_index]
    # the options listed on each day
    fridays, wednesdays = np.flatnonzero(days.day_of_week == 4), np.flatnonzero(days.day_of_week == 2)
    Q = []
    for fi, fund in enumerate(funds):
        is_index = fi == n
        exp_days = fridays[::4] if fund in monthly else fridays
        first = np.searchsorted(exp_days, np.arange(D))
        pairs = [(d, exp_days[p + j]) for d, p in enumerate(first) for j in range(2) if p + j < len(exp_days)]
        if is_index and daily_index:
            pairs += [(d, d) for d in range(D) if days[d].day_of_week != 4]
        if fund in midweek:
            pairs += [(d, wednesdays[p]) for d, p in enumerate(np.searchsorted(wednesdays, np.arange(D))) if p < len(wednesdays)]
        pairs = np.array(sorted(set(pairs)), dtype=int).reshape(-1, 2)
        step, each = (step_index, each_index) if is_index else (step_sector, each_sector)
        spread, iv_noise = (spread_index, iv_noise_index) if is_index else (spread_sector, iv_noise_sector)
        i0 = np.rint(np.log(S[:, 0, fi] / S_INIT[fi]) / step).astype(int)
        g = np.stack(np.meshgrid(np.arange(len(pairs)), np.arange(-each, each + 1), [1, 0], np.arange(K + 1), indexing="ij"), -1).reshape(-1, 4)
        d_, e_, c_, j = pairs[g[:, 0], 0], pairs[g[:, 0], 1], g[:, 2], g[:, 3]
        strike = S_INIT[fi] * np.exp(step * (i0[d_] + g[:, 1]))
        t_ns, x_ns = open_ns[d_] + j * L * ov.NS_MINUTE, exp_ns[e_]
        T = ov._years(t_ns, x_ns)
        eps = iv_noise * rng.normal(size=(D, K + 1))                                                 # one shift of the vol level per stamp
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = np.sqrt((1.0 + prem[fi]) * (Cexp[e_, fi] - Cb[d_, j, fi]) / T) * np.exp(eps[d_, j])
        mid = ov.price(S[d_, j * L, fi], strike, T, sig, np.where(c_ == 1, 1, -1))
        sp = np.where(rng.random(len(mid)) < (0.0 if is_index else wide), 0.60, spread)
        with np.errstate(invalid="ignore"):
            keep = (T > 0) & np.isfinite(mid) & (mid > 1e-12 * S_INIT[fi]) & (rng.random(len(mid)) >= (0.1 * drop if is_index else drop))
        Q.append(pd.DataFrame({"root": fund, "day": days[d_[keep]], "ts": ov._stamp(t_ns[keep]), "expiry": ov._stamp(x_ns[keep]), "strike": strike[keep],
                               "cp": np.where(c_[keep] == 1, "C", "P"), "bid": mid[keep] * (1.0 - 0.5 * sp[keep]), "ask": mid[keep] * (1.0 + 0.5 * sp[keep])}))
    # the funds' own quotes, every minute of the session
    ts = ov._stamp((open_ns[:, None] + np.arange(M + 1)[None] * ov.NS_MINUTE).ravel())
    half = 0.5 * np.r_[np.full(n, fund_spread_sector), fund_spread_index] * S_INIT
    F = [pd.DataFrame({"root": fund, "ts": ts, "bid": (S[:, :, fi] - half[fi]).ravel(), "ask": (S[:, :, fi] + half[fi]).ravel(), "mid": S[:, :, fi].ravel()})
         for fi, fund in enumerate(funds)]
    # windows, weights, matrices
    k = np.arange(K)
    N = D * K
    slot = np.tile(k, D)
    w_day = W_TRUE[None] + w_noise * rng.normal(size=(D, n))
    w = np.repeat(w_day, K, axis=0)
    Craw = np.einsum("dklm,dkln->dkmn", ret, ret).reshape(N, n, n)
    C = (1.0 - shrink) * Craw + shrink * Craw * np.eye(n)[None]
    flat = lambda a: a.reshape(N, *a.shape[2:])
    Fm = {"m_true": flat(cov_matrix(fg, rho)), "m_corr": flat(cov_matrix(fg, rho_fc[:, None])), "m_flat": flat(cov_matrix(fg, np.full((D, 1), rho_bar))),
          "m_noise": flat(cov_matrix(fg, rho_noise[:, None]))}
    panel = {"w": w, "F": Fm, "C": C, "Cbar": od.earlier_mean_matrix(C, slot), "var_only": list(MODELS)}
    rv = (R_all.reshape(D, K, L, n + 1) ** 2).sum(2).reshape(N, n + 1)                               # one-minute realised variances, the index last
    win = pd.DataFrame({"day": np.repeat(days, K), "slot": slot,
                        "start": ov._stamp((open_ns[:, None] + k[None] * L * ov.NS_MINUTE).ravel()),
                        "end": ov._stamp((open_ns[:, None] + (k[None] + 1) * L * ov.NS_MINUTE).ravel()),
                        "session_end": ov._stamp(np.repeat(sess_end_ns, K)),
                        "rv_index": rv[:, n], "wCw": np.einsum("ti,tij,tj->t", w, Craw, w), "rho_true": rho.ravel(), "rho_mkt": np.repeat(rho_mkt, K)})
    return {"windows": win, "quotes": pd.concat(Q, ignore_index=True), "fut": pd.concat(F, ignore_index=True), "panel": panel, "funds": funds,
            "rv": rv, "m": flat(m), "mI": mI.ravel(), "prem": prem, "S_true": flat(S_true), "L": L}


def md(df: pd.DataFrame, fmt: dict | None = None, default: str = "{:.3f}") -> str:
    """A markdown table of a data frame with its index."""
    d = df.reset_index() if df.index.names != [None] or not isinstance(df.index, pd.RangeIndex) else df
    fmt = fmt or {}

    def cell(c, x):
        if isinstance(x, (bool, np.bool_)):
            return "yes" if x else "no"
        if isinstance(x, (float, np.floating)):
            return "" if not np.isfinite(x) else fmt.get(c, default).format(x)
        return str(x)

    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(c, x) for c, x in zip(d.columns, row)) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def ci(d: float, lo: float, hi: float) -> str:
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def tail_table(trades: pd.DataFrame, models, sample="all") -> pd.DataFrame:
    """How stable the unit is: per signal, over its trades in the sample: trades, mean and standard deviation of the
    profit of the LONG trade in the table's unit, its largest absolute value, the mean profit of the signal's trades,
    and the share of the sum of |profit| of the signal's trades that comes from the 1% of trades with the largest
    |profit| (0.01 if all trades were alike)."""
    t = ov.in_sample(trades, sample)
    rows = []
    for m in models:
        g = t[(t["model"] == m) & t["traded"]]
        lng, gr = g["long_b"].to_numpy(float), np.abs(g["gross_b"].to_numpy(float))
        top = np.sort(gr)[::-1][:max(1, int(np.ceil(0.01 * len(gr))))].sum() / gr.sum() if len(gr) and gr.sum() > 0 else np.nan
        rows.append({"model": m, "trades": len(g), "mean_long": lng.mean() if len(g) else np.nan, "sd_long": lng.std() if len(g) else np.nan,
                     "max_abs_long": np.abs(lng).max() if len(g) else np.nan, "mean_gross": g["gross_b"].mean() if len(g) else np.nan, "top1pct_share": top})
    return pd.DataFrame(rows).set_index("model")


def run_world(name: str, n_boot: int = ov.N_BOOT, n_days: int = 600, seed: int = 0, log=print) -> dict:
    """One world through spdcov.optdisp: the variants of unit, signal and signal leg on the same legs. The tables of
    the world are those of the rules of the A22 note (NOTE); the others are kept for the comparison."""
    t0 = time.time()
    w = make_world(n_days=n_days, seed=seed, **WORLDS[name])
    panel, n = w["panel"], len(SECTORS)
    # max_stale=0: this market writes a row for every option at every boundary, so a missing row is a missing quote
    windows, wt, order = od._sorted(w["windows"], panel["w"])
    assert (order == np.arange(len(order))).all()
    legs, chosen = od.leg_stage(windows, w["quotes"], w["fut"], wt, SECTORS, INDEX, max_stale=0)
    wins = {leg: od.trade_windows(legs, windows, wt, SECTORS, INDEX, signal_leg=leg) for leg in od.LEGS}
    arr = wins["start"][1]
    log(f"  [{time.time() - t0:.0f}s] {name}: legs built ({len(w['quotes']):,} option quote rows, {len(w['fut']):,} fund quote rows)")
    out = {"name": name, "rows": {"windows": len(windows), "quotes": len(w["quotes"]), "fut": len(w["fut"])}}
    res = {}
    for label, (unit, signal, leg) in VARIANTS.items():
        trades, counts, win = od.trades_from_windows(wins[leg][0], arr, panel, wt, unit=unit, signal=signal)
        res[label] = {"trades": trades, "counts": counts, "win": win, "meas": ov.measures(trades), "meas_all": ov.measures(trades, sample="all"),
                      "tail": tail_table(trades, [ov.ORACLE, "m_corr", ov.REF])}
    trades, win = res[NOTE]["trades"], res[NOTE]["win"]
    win_w = res[WRITTEN]["win"]
    out["variants"] = res
    out["pair"] = ov.paired_table(trades, PAIRS, n_boot=n_boot)
    out["pair_all"] = ov.paired_table(trades, PAIRS, n_boot=n_boot, sample="all")
    out["by_cls"] = ov.measures_by(trades, "cls", common=False)
    out["counts"] = res[NOTE]["counts"].groupby(level="model", sort=False).sum()
    out["leg_counts"] = od.leg_counts(arr, SECTORS, INDEX)
    out["stats"] = od.period_stats(win)
    out["chosen"] = chosen
    # what the leg of the start changes (same unit and signal), and the rule without the class
    _, _, win_nc = od.trades_from_windows(wins["start"][0], arr, panel, wt, by_class=False, unit="bI", signal="diff")
    zo, zs = res[DIFF]["win"]["z_" + ov.ORACLE].to_numpy(float), win["z_" + ov.ORACLE].to_numpy(float)
    both = np.isfinite(zo) & np.isfinite(zs)
    ok_w, ok_n = (res[DIFF]["win"]["skip"] == "").to_numpy(), (win["skip"] == "").to_numpy()
    out["start_leg"] = {"windows_that_trade_leg_at_both_ends": int(ok_w.sum()), "windows_that_trade_leg_of_the_start": int(ok_n.sum()),
                        "of_them_with_a_sector_not_closed": int((win["not_closed"].to_numpy()[ok_n] > 0).sum()),
                        "of_them_closed_leg_below_two_thirds": int((win["leg_share"].to_numpy()[ok_n] < od.MIN_WEIGHT - od.EPS).sum()),
                        "windows_with_both_z": int(both.sum()), "z_differs": int((np.abs(zo - zs)[both] > 1e-12).sum()),
                        "max_abs_z_diff": float(np.abs(zo - zs)[both].max()) if both.any() else np.nan}
    # by class: what the market charges for the window's cross term (on the leg) against B; the oracle's mean position
    w2 = wt ** 2
    charge = (1.0 + w["prem"][n]) * w["mI"] - np.where(arr["leg"], w2 * (1.0 + w["prem"][:n])[None] * w["m"], 0.0).sum(1)
    x1 = w["rv"][:, n] - np.where(arr["leg"], w2 * w["rv"][:, :n], 0.0).sum(1)                       # one-minute realised cross term on the leg
    ok = win.assign(charge=charge, x1=x1, z_noclass=win_nc["z_" + ov.ORACLE].to_numpy(float))
    ok = ok[(ok["skip"] == "").to_numpy()].copy()
    ok["log_charge_over_B"] = ov.log_ratio(ok["charge"], ok["B"])
    ok["hours"] = ok["T0"] * 365.0 * 24.0
    ok["B_over_bI"] = ok["B_signal"] / ok["bI"]
    ok["weekday"] = pd.to_datetime(ok["day"]).dt.day_name().str.slice(0, 3)
    ok["err5"], ok["err1"] = (ok["payoff"] - (ok["rvx_hedge"] - ok["B"])) / ok["bI"], (ok["payoff"] - (ok["x1"] - ok["B"])) / ok["bI"]
    ok["pay_bI"], ok["tgt_bI"] = ok["payoff"] / ok["bI"], (ok["x1"] - ok["B"]) / ok["bI"]
    ok["errc"] = (ok["payoff"] - (ok["x1"] - ok["charge"])) / ok["bI"]
    g = ok.groupby("cls")
    by_t = g.agg(weekday=("weekday", "first"), windows=("B", "size"), primary=("primary", "mean"), hours_to_expiry=("hours", "mean"),
                 B_over_bI=("B_over_bI", "mean"), log_charge_over_B=("log_charge_over_B", "mean"), x_oracle=("x_" + ov.ORACLE, "median"),
                 z_oracle=("z_" + ov.ORACLE, "mean"), z_se=("z_" + ov.ORACLE, "sem"), n_z=("z_" + ov.ORACLE, "count"),
                 z_oracle_no_class_rule=("z_noclass", "mean"),
                 long_bI=("pnl_b", "mean"), sd_long_bI=("pnl_b", "std"), cost_bI=("cost_b", "mean"))
    by_t.index = by_t.index.astype(int)
    by_t["primary"] = by_t["primary"].astype(bool)
    out["by_t"] = by_t
    ident = g.agg(windows=("B", "size"), sd_payoff=("pay_bI", "std"), mean_err_1min=("err1", "mean"), sd_err_1min=("err1", "std"), sd_err_hedge_grid=("err5", "std"),
                  mean_err_vs_charge=("errc", "mean"))
    ident["corr_payoff_target"] = [np.corrcoef(d["pay_bI"], d["tgt_bI"])[0, 1] for _, d in g]
    ident.index = ident.index.astype(int)
    out["ident"] = ident
    # B near zero: what x = log(f / B) and the profit over B do there (the rules as first written), against the difference over b_I
    has = np.isfinite(win_w["B"].to_numpy(float)) & (win_w["status"] == "ok").to_numpy()
    r = (win_w["B"] / win_w["bI"]).to_numpy(float)
    edges = [-np.inf, 0.0, 0.05, 0.10, 0.20, np.inf]
    names = ["B <= 0", "0 to 0.05", "0.05 to 0.10", "0.10 to 0.20", "above 0.20"]
    xo, zo_ = win_w["x_" + ov.ORACLE].to_numpy(float), win_w["z_" + ov.ORACLE].to_numpy(float)
    xm = win_w["x_m_corr"].to_numpy(float)
    xd = res[DIFF]["win"]["x_" + ov.ORACLE].to_numpy(float)
    pI = np.abs(win_w["payoff"].to_numpy(float) / win_w["bI"].to_numpy(float))
    sd = lambda v, msk: float(np.nanstd(v[msk])) if msk.any() and np.isfinite(v[msk]).sum() > 1 else np.nan
    pb, cb = np.abs(win_w["payoff"].to_numpy(float) / win_w["B"].to_numpy(float)), win_w["cost"].to_numpy(float) / win_w["B"].to_numpy(float)
    at_clip = np.where(np.isfinite(zo_), (np.abs(zo_) >= ov.CLIP - 1e-12).astype(float), np.nan)
    rows = []
    for a, b_, nm in zip(edges[:-1], edges[1:], names):
        msk = has & (r > a) & (r <= b_)
        mean = lambda v: float(np.nanmean(v[msk])) if msk.any() and np.isfinite(v[msk]).any() else np.nan
        rows.append({"B / b_I": nm, "windows": int(msk.sum()), "share": float(msk.sum() / max(has.sum(), 1)), "x_oracle": mean(xo), "sd_x_oracle": sd(xo, msk),
                     "x_m_corr": mean(xm), "z_oracle": mean(zo_), "z_oracle_at_clip": mean(at_clip), "abs_payoff_over_B": mean(pb), "cost_over_B": mean(cb),
                     "x_diff_oracle": mean(xd), "sd_x_diff_oracle": sd(xd, msk), "abs_payoff_over_bI": mean(pI)})
    out["near_zero"] = pd.DataFrame(rows).set_index("B / b_I")
    m0 = res[NOTE]["meas"]
    by_all = lambda t: ov.measures(t, sample="all")
    checks = {"oracle makes money before costs (primary; all windows)": (bool(m0.loc[ov.ORACLE, "mean_gross"] > 0 and m0.loc[ov.ORACLE, "sharpe_gross"] > 0),
                                                                        bool(by_all(trades).loc[ov.ORACLE, "sharpe_gross"] > 0)),
              "largest |mean z of the oracle| in a class, with and without the class rule": (round(float(by_t["z_oracle"].abs().max()), 3),
                                                                                           round(float(by_t["z_oracle_no_class_rule"].abs().max()), 3)),
              "the index's daily option is never taken (every chosen expiry is a Friday)":
                  bool((pd.to_datetime(win.loc[win["expiry"].notna(), "expiry"]).dt.tz_convert(TZ).dt.day_of_week == 4).all()),
              "days on which the earliest sector expiry is not the common one": int((chosen["first_day"] != chosen["expiry_day"]).sum()),
              "net = gross - |z| cost, largest difference": float(np.abs(trades.loc[trades["traded"], "gross_b"] - trades.loc[trades["traded"], "net_b"]
                                                                  - trades.loc[trades["traded"], "z"].abs() * trades.loc[trades["traded"], "cost_b"]).max())}
    out["checks"] = checks
    log(f"  [{time.time() - t0:.0f}s] {name}: done")
    return out


def identity_table(n: int = 10_000, seed: int = 1, L: int = 70, rho: float = 0.5, r2: float = 0.985) -> pd.DataFrame:
    """The payoff identity in a Black-Scholes market: constant volatilities, the one-factor correlation `rho`, the index
    the weighted sum plus a residual; every option priced at its fund's implied volatility at both ends (implied
    variance = true variance / kappa). Per kappa, time to expiry at the start, strike (at the money, or the nearest
    of the strike grid) and hedge interval: the trade's payoff (mean, standard deviation), the target X - B with X the
    realised cross term from one-minute returns, the error payoff - (X - B) (mean, standard deviation), the error
    against the cross term of the returns on the hedge grid, and the correlation of the payoff with the target; all
    in units of B. n windows of L minutes."""
    rng = np.random.default_rng(seed)
    nS, dt = len(SECTORS), 1.0 / ov.YEAR_MINUTES
    lam = np.clip(np.sqrt(rho) * LOAD, 0.0, 0.97)
    Sig = cov_matrix(VOLS ** 2 * dt, rho)
    core = W_TRUE @ Sig @ W_TRUE
    tv = np.r_[VOLS ** 2 * dt, core / r2]                                # true variance per minute, the index last
    wt = np.r_[-W_TRUE ** 2, 1.0]                                        # the trade in units of each leg's dollar gamma
    step = np.r_[np.full(nS, 0.005), 0.002]
    rows = []
    for kappa in (1.0, 1.5):
        r = (lam * rng.normal(size=(n, L))[..., None] + np.sqrt(1.0 - lam ** 2) * rng.normal(size=(n, L, nS))) * (VOLS * np.sqrt(dt))
        rI = r @ W_TRUE + rng.normal(size=(n, L)) * np.sqrt((1.0 / r2 - 1.0) * core)
        R = np.concatenate([r, rI[..., None]], 2)
        S = S_INIT * np.exp(np.concatenate([np.zeros((n, 1, nS + 1)), np.cumsum(R, 1)], 1))          # (n, L + 1, 12)
        iv = np.sqrt(tv / kappa / dt)
        b = iv ** 2 * L * dt
        B = float(wt @ b)
        X1 = (R ** 2).sum(1) @ wt
        off = rng.random((n, nS + 1)) - 0.5
        for hours, label in ((2.92, "2.9 hours (expiry day, last window)"), (6.42, "6.4 hours (expiry day, first window)"), (30.4, "1 day"),
                             (102.4, "4 days"), (720.0, "30 days")):
            T0 = hours * 60.0 * dt
            tau = (T0 - np.arange(L + 1) * dt)[None]
            for grid in (False, True):
                K = S_INIT[None] * np.exp(step[None] * off) if grid else np.broadcast_to(S_INIT, (n, nS + 1))
                for he in (1, 5):
                    pay, rvx = np.zeros(n), np.zeros(n)
                    for f in range(nS + 1):
                        q = lambda s, t, cp: (lambda p: (p, p))(ov.price(s, K[:, f], t, iv[f], cp))
                        o = ov.hedged_straddle(S[:, :, f], S[:, :, f], tau, K[:, f], q(S[:, 0, f], T0, 1), q(S[:, 0, f], T0, -1),
                                               q(S[:, -1, f], tau[0, -1], 1), q(S[:, -1, f], tau[0, -1], -1), 0.0, he)
                        pay, rvx = pay + wt[f] * o["pnl_var"], rvx + wt[f] * o["rv_hedge"]
                    tgt = X1 - B
                    rows.append({"true / implied": kappa, "to expiry": label, "strike": "grid" if grid else "at the money", "hedge (min)": he,
                                 "payoff": pay.mean() / B, "sd": pay.std() / B, "target": tgt.mean() / B, "sd_target": tgt.std() / B,
                                 "error": (pay - tgt).mean() / B, "sd_error": (pay - tgt).std() / B, "sd_error_hedge_grid": (pay - (rvx - B)).std() / B,
                                 "corr": float(np.corrcoef(pay, tgt)[0, 1])})
    return pd.DataFrame(rows).set_index(["true / implied", "to expiry", "strike", "hedge (min)"])


MF = {"mean_abs_z": "{:.2f}", "sharpe_gross": "{:.2f}", "sharpe_net": "{:.2f}", "days": "{:.0f}", "trades": "{:.0f}"}
COLS = ["trades", "days", "mean_abs_z", "mean_long", "mean_gross", "mean_net", "sharpe_gross", "sharpe_net", "rank_corr"]


def paired_md(p: pd.DataFrame) -> str:
    p = p.copy()
    p["value"] = [ci(a, b, c) for a, b, c in zip(p["diff"], p["lo"], p["hi"])]
    return md(p.pivot(index=["model", "ref"], columns="stat", values="value")[ov.STATS])


def report(res: dict) -> list[str]:
    v = res["variants"]
    L = [f"### {TEXT[res['name']]}", "",
         "Primary sample (Thursday and Friday), the rules of the A22 note: x = (f - B) / b_I on the sectors quoted at the start; profit per trade in "
         "units of b_I; Sharpe ratio of the daily sum; rank correlation of z with the payoff of the long trade before costs.", "", md(v[NOTE]["meas"][COLS], MF), "",
         "All windows (every expiry class):", "", md(v[NOTE]["meas_all"][COLS], MF), "",
         "Paired differences, primary sample (model less ref; an empty ref: the model's own value; block bootstrap over days, 20-day blocks, 95%):", "",
         paired_md(res["pair"]), "", "Paired differences, all windows:", "", paired_md(res["pair_all"]), "",
         "By expiry class (calendar days to the expiry; windows with a trade): hours from the start to the expiry; B / b_I (B of the signal); mean log "
         "of (what the market charges for the window's cross term / B, both on the closed leg); median x and mean z of the oracle with the class rule, "
         "and its mean z without it; mean and standard deviation of the long trade's payoff and mean cost, in units of b_I:", "",
         md(res["by_t"], {"hours_to_expiry": "{:.1f}"}), "",
         "The payoff identity on this market, by class, in units of b_I: standard deviation of the payoff; payoff less (one-minute realised cross "
         "term on the closed leg less B), mean and standard deviation; the same against the cross term of the returns on the five-minute hedge grid; "
         "the mean of the payoff less (one-minute cross term less what the market charges for the window); correlation of the payoff with "
         "(one-minute cross term less B):", "", md(res["ident"]), "",
         "B / b_I and the residual (`unexplained`: share of the index's realised variance that w' C w does not account for):", "", md(res["stats"]), "",
         "B near zero, the rules as first written (windows with a status ok): mean and standard deviation of the oracle's x = log(f / B), its mean z, "
         "the share of its positions at the clip, mean |payoff| / B and mean cost / B; then the same windows with x = (f - B) / b_I and the payoff "
         "over b_I:", "", md(res["near_zero"]), "",
         "The variants of unit, signal and signal leg, primary sample (oracle, `m_corr`, reference); the last is what the driver runs:", ""]
    rows = []
    for label, r in v.items():
        for m in (ov.ORACLE, "m_corr", ov.REF):
            a, t = r["meas"].loc[m], r["tail"].loc[m]
            rows.append({"variant": label, "model": m, "trades": int(a["trades"]), "mean_gross": a["mean_gross"], "mean_net": a["mean_net"],
                         "sharpe_gross": a["sharpe_gross"], "sharpe_net": a["sharpe_net"], "rank_corr": a["rank_corr"]})
    L += [md(pd.DataFrame(rows).set_index(["variant", "model"]), MF), "",
          "The same variants on all windows, and how the profit is spread over the trades (`sd_long`, `max_abs_long`: of the long trade's payoff in "
          "the variant's unit; `top1pct_share`: share of the sum of |profit| that comes from the 1% largest trades):", ""]
    rows = []
    for label, r in v.items():
        for m in (ov.ORACLE, "m_corr", ov.REF):
            a, t = r["meas_all"].loc[m], r["tail"].loc[m]
            rows.append({"variant": label, "model": m, "trades": int(a["trades"]), "mean_gross": a["mean_gross"], "sharpe_gross": a["sharpe_gross"],
                         "rank_corr": a["rank_corr"], "sd_long": t["sd_long"], "max_abs_long": t["max_abs_long"], "top1pct_share": t["top1pct_share"]})
    L += [md(pd.DataFrame(rows).set_index(["variant", "model"]), MF), "",
          f"The leg of the start against the leg at both ends (same unit and signal; z of the oracle): {res['start_leg']}.", "",
          "Windows by signal and reason (traded, or the first reason for which there is no trade):", "", md(res["counts"]), "",
          "Funds by the status of their straddle (a sector that is not `ok` is out of the payoff of that window):", "", md(res["leg_counts"]), "",
          f"Input rows: {res['rows']}.", f"Checks: {res['checks']}.", ""]
    return L


def write_notes(lines: list[str]) -> None:
    """Put the tables between the markers of MECHANICS.md (appended at the end when the markers are not there)."""
    block = "\n".join([BEGIN] + lines + [END])
    text = NOTES.read_text() if NOTES.exists() else ""
    if BEGIN in text and END in text:
        text = text[:text.index(BEGIN)] + block + text[text.index(END) + len(END):]
    else:
        text = text.rstrip("\n") + ("\n\n" if text else "") + block + "\n"
    NOTES.parent.mkdir(parents=True, exist_ok=True)
    NOTES.write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=600)
    ap.add_argument("--n-boot", type=int, default=ov.N_BOOT)
    ap.add_argument("--n-identity", type=int, default=10_000)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--no-identity", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    lines = [f"Written by `experiments/d_synth.py` (seed {a.seed}; eleven sectors and an index, {a.days} days, 4 windows of 70 minutes, Friday expiries; "
             "option spread 8% of mid on the sectors and 2% on the index, 1% of the sectors' option quote rows missing and 0.5% with a 60% spread; "
             f"bootstrap {a.n_boot:,} resamples). A smoke test of the code, not a result.", ""]
    if not a.no_identity:
        it = identity_table(n=a.n_identity)
        lines += ["### The payoff identity in a Black-Scholes market", "",
                  f"{a.n_identity:,} windows of 70 minutes, constant volatilities, correlation 0.5, index R-squared 0.985; every option priced at its "
                  "implied volatility at both ends; `true / implied` is the true variance over the implied one (the expected payoff is that less 1, "
                  "in units of B). `target`: one-minute realised cross term less B. `error`: payoff less target. `sd_error_hedge_grid`: against the "
                  "cross term of the returns between hedge times. Strike `grid`: the nearest of a grid of 0.5% (sectors) and 0.2% (index). Units of B.", "",
                  md(it), ""]
        print(f"[{time.time() - t0:.0f}s] identity done", flush=True)
    for name in a.worlds.split(","):
        res = run_world(name, n_boot=a.n_boot, n_days=a.days, seed=a.seed, log=lambda s: print(s, flush=True))
        lines += report(res)
        print(f"[{time.time() - t0:.0f}s] world {name} done", flush=True)
    print("\n".join(lines))
    if not a.no_write and a.worlds == ",".join(WORLDS) and not a.no_identity:
        write_notes(lines)
        print(f"written to {NOTES}")


if __name__ == "__main__":
    main()
