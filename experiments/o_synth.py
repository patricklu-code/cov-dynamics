"""o_synth: the options variance trade of amendment A20 (spdcov/optvar.py) end to end on a synthetic world.

A smoke test of the code, not a result. No market data is read.

    py -m experiments.o_synth            # prints the tables and writes them into results/o_options/MECHANICS.md

The world (make_world), per root: the true variance of window k of day d is pattern[k] * level[d] * lognormal noise,
the level a persistent daily series; one-minute futures prices are Gaussian with that variance. The market's forecast
of a window is pattern[k] * (a slow average of the level over earlier days). Every option is priced by Black-76 on a
variance clock: total implied variance from now to expiry = (1 + premium) * the market's forecast summed over the
time left (session windows, and `out_share` of a day's session variance spread evenly over the hours out of session),
so that holding a straddle over a window costs the market's forecast of that window plus the premium, and one stamp
has one quote per option. Quoted spreads: `spread` of the mid on each option leg, a fixed futures spread.
The inputs have the form of the real ones: a window table, a table of option quotes by minute (root, day, ts, expiry,
strike, cp, bid, ask; here only the minutes at which a window starts or ends, for every listed strike) and a
one-minute futures table (bid, ask, mid).
Models: good (the pattern times the level expected from yesterday's level), poor (the pattern only); spdcov.optvar
adds the reference with no model and the oracle.

World A has an expiry every weekday at 15:00 (after the 13:15 session end), so the option always expires the same
day. World B has expiries on Fridays only, at 09:30 and at 15:00: from Monday to Thursday the 09:30 series is the
nearest expiry after the day's session, on Friday it expires inside the session and the rule must take the 15:00
series. The time to expiry runs from hours to four days and b (implied variance per calendar minute times the window
length) moves with the day of the week: the expiry class of the A20 note is the weekday, and the primary sample is
Thursday and Friday. World C is world A with six roots in two groups whose returns are correlated inside the group:
the check of amendment A21 (spdcov/optbook.py), where the true matrix of every window is known. A21 was withdrawn in
full by the "A20/A21 note 2" of the plan after this check failed twice; world C stays as the record of why.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import optbook as ob
from spdcov import optvar as ov

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "results" / "o_options" / "MECHANICS.md"
BEGIN, END = "<!-- o_synth:begin -->", "<!-- o_synth:end -->"
TZ = "America/Chicago"
PATTERN = (1.6, 0.9, 0.7, 1.0)
VOLS = (0.10, 0.20, 0.40)                       # annualised volatility of the roots, all hours
MODELS = {"good": "f_good", "poor": "f_poor"}
PAIRS = [("good", "poor"), ("good", ov.REF), ("poor", ov.REF), ("oracle", ov.REF)]
WORLDS = {"A": {"expiry_weekdays": (0, 1, 2, 3, 4), "am_series": False}, "B": {"expiry_weekdays": (4,), "am_series": True},
          "C": {"expiry_weekdays": (0, 1, 2, 3, 4), "am_series": False, "n_roots": 6, "groups": ((0, 1, 2), (3, 4, 5)), "rho": 0.9}}
RUN = {"drop": 0.01, "flag_days": 20}           # the run of main(): missing quote rows, days flagged as without history


def make_world(n_roots: int = 3, n_days: int = 300, n_slots: int = 4, L: int = 70, seed: int = 0, expiry_weekdays=(0, 1, 2, 3, 4),
               am_series: bool = False, out_share: float = 0.5, premium: float = 0.05, spread: float = 0.03, fut_spread: float = 1e-4,
               iv_noise: float = 0.002, phi: float = 0.9, level_sd: float = 0.25, noise_sd: float = 0.3, halflife: float = 20.0,
               burn: int = 100, strikes_each_side: int = 25, drop: float = 0.0, flag_days: int = 0, groups=None, rho: float = 0.0) -> dict:
    """The tidy inputs of spdcov.optvar.trade_table (see the module text): windows (root, day, slot, start, end,
    session_end, rv, f_good, f_poor, no_history: true on the first `flag_days` days), quotes (root, day, ts, expiry,
    strike, cp, bid, ask; rows at the window boundaries, a share `drop` of them missing), fut (root, ts, bid, ask,
    mid; every minute of the session). Session 08:35 to 08:35 + n_slots * L minutes Chicago time; PM expiries 15:00,
    AM expiries 09:30.
    groups, rho: the one-minute returns of the roots of a group (a tuple of root positions) have correlation `rho`,
    those of different groups none. For amendment A21 the world also gives, on the windows `index` (day, slot) and
    the roots `roots`: F_true (the true covariance matrix of each window's returns), F_good (the same correlations with
    the good model's variances), C (the realised matrices from the one-minute returns) and the correlation matrix R."""
    rng = np.random.default_rng(seed)
    groups = [tuple(g) for g in (groups or [])]
    common = {}
    if rho > 0 and groups:
        grng = np.random.default_rng(seed + 7919)              # its own stream: the worlds without groups do not change
        common = {r: z for g in groups for z in [grng.normal(size=(n_days, n_slots, L))] for r in g}
    RET, V, FG = [], [], []
    days = pd.bdate_range("2025-01-02", periods=n_days)
    open_ns = ov._ns(pd.DatetimeIndex([d + pd.Timedelta(hours=8, minutes=35) for d in days]).tz_localize(TZ))
    M = n_slots * L
    sess_end_ns = open_ns + M * ov.NS_MINUTE
    pm_ns = ov._ns(pd.DatetimeIndex([d + pd.Timedelta(hours=15) for d in days]).tz_localize(TZ))
    am_ns = ov._ns(pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=30) for d in days]).tz_localize(TZ))
    stretch = np.append(open_ns[1:] - sess_end_ns[:-1], 1160 * ov.NS_MINUTE) / ov.NS_MINUTE     # minutes out of session after day d
    is_exp = np.isin(days.day_of_week, expiry_weekdays)
    exp_days = np.flatnonzero(is_exp)
    pattern = np.resize(np.asarray(PATTERN, float), n_slots)
    pattern = pattern / pattern.mean()
    W, F, O = [], [], []
    for r in range(n_roots):
        root, vol = f"R{r + 1}", VOLS[r % len(VOLS)]
        base = vol ** 2 / 252.0 / (1.0 + out_share) / n_slots                    # mean true variance of a window
        l = np.zeros(burn + n_days)
        eta = level_sd * rng.normal(size=burn + n_days)
        for t in range(1, burn + n_days):
            l[t] = phi * l[t - 1] + eta[t]
        level = np.exp(l)
        slow = pd.Series(level).ewm(halflife=halflife).mean().shift(1).to_numpy()[burn:]      # earlier days only
        l_prev, level = l[burn - 1:-1], level[burn:]
        v = base * pattern[None] * level[:, None] * np.exp(noise_sd * rng.normal(size=(n_days, n_slots)) - 0.5 * noise_sd ** 2)
        m = base * pattern[None] * slow[:, None]                                 # the market's forecast of each window
        f_good = base * pattern[None] * np.exp(phi * l_prev)[:, None]
        f_poor = base * pattern[None] * np.ones((n_days, 1))
        # one-minute futures mid of the sessions
        std = rng.normal(size=(n_days, n_slots, L))
        if r in common:
            std = np.sqrt(rho) * common[r] + np.sqrt(1.0 - rho) * std
        ret = std * np.sqrt(v / L)[:, :, None]
        RET.append(ret), V.append(v), FG.append(f_good)
        ovn = rng.normal(size=n_days) * np.sqrt(out_share * base * n_slots * np.roll(level, 1))
        ovn[0] = 0.0
        S_init = 100.0 * (r + 1)
        lp = np.log(S_init) + np.cumsum(ovn)[:, None] + np.concatenate([np.zeros((n_days, 1)), np.cumsum(ret.reshape(n_days, M), 1)], 1)
        lp[1:] += np.cumsum(ret.reshape(n_days, M).sum(1))[:-1, None]
        S = np.exp(lp)                                                           # (days, M + 1)
        half = 0.5 * fut_spread * S_init
        ts = open_ns[:, None] + np.arange(M + 1)[None] * ov.NS_MINUTE
        F.append(pd.DataFrame({"root": root, "ts": ov._stamp(ts.ravel()), "bid": (S - half).ravel(), "ask": (S + half).ravel(), "mid": S.ravel()}))
        # the market's cumulative variance clock
        Dm = m.sum(1)
        C0 = np.concatenate([[0.0], np.cumsum((1.0 + out_share) * Dm)[:-1]])     # at the open of day d
        Cb = C0[:, None] + np.concatenate([np.zeros((n_days, 1)), np.cumsum(m, 1)], 1)       # at the window boundaries (days, n_slots + 1)
        C_pm = C0 + Dm + out_share * Dm * (pm_ns - sess_end_ns) / ov.NS_MINUTE / stretch
        C_am = C0 + m[:, 0] * (am_ns - open_ns) / ov.NS_MINUTE / L
        eps = iv_noise * rng.normal(size=(n_days, n_slots + 1))                  # one shift of the vol level per stamp
        # windows
        k = np.arange(n_slots)
        win = pd.DataFrame({"root": root, "day": np.repeat(days, n_slots), "slot": np.tile(k, n_days),
                            "start": ov._stamp((open_ns[:, None] + k[None] * L * ov.NS_MINUTE).ravel()),
                            "end": ov._stamp((open_ns[:, None] + (k[None] + 1) * L * ov.NS_MINUTE).ravel()),
                            "session_end": ov._stamp(np.repeat(sess_end_ns, n_slots)),
                            "rv": (ret ** 2).sum(2).ravel(), "f_good": f_good.ravel(), "f_poor": f_poor.ravel(),
                            "no_history": np.repeat(np.arange(n_days) < flag_days, n_slots), "v_true": v.ravel(), "m_mkt": m.ravel()})
        # the options listed on each day: the next two expiry days (PM, and AM when there is that series), strikes around the open
        step = 0.001 * vol / 0.10
        i0 = np.rint(np.log(S[:, 0] / S_init) / step).astype(int)
        first = np.searchsorted(exp_days, np.arange(n_days))
        pairs = np.array([(d, exp_days[p + j]) for d, p in enumerate(first) for j in range(2) if p + j < len(exp_days)], dtype=int).reshape(-1, 2)
        g = np.stack(np.meshgrid(np.arange(len(pairs)), [0, 1] if am_series else [0], np.arange(-strikes_each_side, strikes_each_side + 1), [1, 0],
                                 indexing="ij"), -1).reshape(-1, 4)
        # the quote table: every listed option at every window boundary of the day; a share `drop` of the rows is missing
        nb = n_slots + 1
        gi, j = np.repeat(np.arange(len(g)), nb), np.tile(np.arange(nb), len(g))
        d_, e_, am_, c_ = pairs[g[gi, 0], 0], pairs[g[gi, 0], 1], g[gi, 1] == 1, g[gi, 3]
        K = S_init * np.exp(step * (i0[d_] + g[gi, 2]))
        t_ns, x_ns = open_ns[d_] + j * L * ov.NS_MINUTE, np.where(am_, am_ns[e_], pm_ns[e_])
        T = ov._years(t_ns, x_ns)
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = np.sqrt((1.0 + premium) * (np.where(am_, C_am[e_], C_pm[e_]) - Cb[d_, j]) / T) * np.exp(eps[d_, j])
        mid = ov.price(S[d_, j * L], K, T, sig, np.where(c_ == 1, 1, -1))
        with np.errstate(invalid="ignore"):
            keep = (T > 0) & np.isfinite(mid) & (mid > 1e-12 * S_init) & (rng.random(len(mid)) >= drop)
        O.append(pd.DataFrame({"root": root, "day": days[d_[keep]], "ts": ov._stamp(t_ns[keep]), "expiry": ov._stamp(x_ns[keep]), "strike": K[keep],
                               "cp": np.where(c_[keep] == 1, "C", "P"), "bid": mid[keep] * (1.0 - 0.5 * spread), "ask": mid[keep] * (1.0 + 0.5 * spread)}))
        W.append(win)
    R = np.eye(n_roots)
    for g in groups:
        for a in g:
            for c in g:
                if a != c:
                    R[a, c] = rho
    flat = lambda x: np.stack(x, -1).reshape(n_days * n_slots, n_roots)                     # (windows in day, slot order; roots)
    corr = lambda v: R[None] * np.sqrt(v[:, :, None] * v[:, None, :])
    C = np.einsum("dklm,dkln->dkmn", np.stack(RET, -1), np.stack(RET, -1)).reshape(n_days * n_slots, n_roots, n_roots)
    index = pd.DataFrame({"day": np.repeat(days, n_slots), "slot": np.tile(np.arange(n_slots), n_days)})
    return {"windows": pd.concat(W, ignore_index=True), "fut": pd.concat(F, ignore_index=True), "quotes": pd.concat(O, ignore_index=True),
            "premium": premium, "L": L, "roots": [f"R{r + 1}" for r in range(n_roots)], "index": index, "R": R,
            "F_true": corr(flat(V)), "F_good": corr(flat(FG)), "C": C}


def md(df: pd.DataFrame, fmt: dict | None = None, default: str = "{:.3f}") -> str:
    """A markdown table of a data frame with its index."""
    d = df.reset_index()
    fmt = fmt or {}

    def cell(c, x):
        if isinstance(x, (float, np.floating)):
            return fmt.get(c, default).format(x)
        return str(x)

    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(c, x) for c, x in zip(d.columns, row)) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def run_world(name: str, n_boot: int = ov.N_BOOT, **kw) -> dict:
    """One world through spdcov.optvar: measures on the primary sample, on the rest and by expiry class, paired
    differences, checks, the table by class; for a world with groups also the two measures of A21 (spdcov.optbook)."""
    w = make_world(**{**WORLDS[name], **kw})
    # max_stale=0: this world writes a row for every option at every boundary, so a row that is missing is a missing quote
    # (on the vendor's records a missing row means the quote did not change: A20/A21 note 2, g, the default of optvar)
    trades, counts, win, liq = ov.trade_table(w["windows"], w["quotes"], w["fut"], MODELS, details=True, max_stale=0)
    meas = ov.measures(trades)
    rest = ov.measures(trades, sample="rest") if ov.in_sample(trades, "rest")["traded"].any() else None
    by_cls = ov.measures_by(trades, "cls", common=False)
    pair = ov.paired_table(trades, PAIRS, n_boot=n_boot)
    t = trades[trades["traded"]]
    # costs: net = gross - |z| cost in every row; the cost of a trade per unit of |z| is the same for every model
    cost_id = float(np.abs(t["gross_b"] - t["net_b"] - t["z"].abs() * t["cost_b"]).max())
    cz = pd.DataFrame([{"model": mo, "cost_per_trade": (g["z"].abs() * g["cost_b"]).mean(), "mean_abs_z": g["z"].abs().mean(),
                        "cost_per_unit_z": (g["z"].abs() * g["cost_b"]).sum() / g["z"].abs().sum(),
                        "corr_cost_absz": np.corrcoef(g["gross_b"] - g["net_b"], g["z"].abs())[0, 1]}
                       for mo, g in t[t["primary"]].groupby("model", sort=False)]).set_index("model")
    has = win["expiry"].notna().to_numpy()
    exp_local = win["expiry"].dt.tz_convert(TZ)
    same_day = has & (exp_local.dt.normalize().dt.tz_localize(None) == pd.to_datetime(win["day"])).to_numpy()
    # by expiry class: b against what the market charges for the window, and the mean position
    ok = win[win["skip"] == ""].copy()
    ok["log_charge_over_b"] = np.log((1.0 + w["premium"]) * ok["m_mkt"] / ok["b"])
    ok["T0_over_window"] = ok["T0"] / ok["win_years"]
    by_t = ok.groupby("cls").agg(windows=("b", "size"), primary=("primary", "mean"), T0_over_window=("T0_over_window", "mean"),
                                 log_charge_over_b=("log_charge_over_b", "mean"), z_oracle=("z_oracle", "mean"), z_good=("z_good", "mean"),
                                 z_ref=("z_ref", "mean"), n_z=("z_oracle", "count"), long_b=("pnl_b", "mean"), sd_long_b=("pnl_b", "std"), cost_b=("cost_b", "mean"))
    by_t.index = by_t.index.astype(int)
    by_t["primary"] = by_t["primary"].astype(bool)
    checks = {"oracle_makes_money": bool(meas.loc[ov.ORACLE, "mean_gross"] > 0 and meas.loc[ov.ORACLE, "sharpe_gross"] > 0),
              "good_beats_poor": bool(meas.loc["good", "mean_gross"] > meas.loc["poor", "mean_gross"] and meas.loc["good", "sharpe_gross"] > meas.loc["poor", "sharpe_gross"]
                                      and meas.loc["good", "rank_corr"] > meas.loc["poor", "rank_corr"]),
              "net_equals_gross_minus_absz_cost_max_abs_diff": cost_id,
              "every_model_net_below_gross": bool((meas["mean_net"] < meas["mean_gross"]).all()),
              "expiry_after_session_end": bool((ov._ns(win["expiry"])[has] > ov._ns(win["session_end"])[has]).all()),
              "expiry_day_takes_the_1500_series": bool((exp_local[same_day].dt.hour == 15).all()),
              "oracle_mean_z_below_0.15_in_every_class": bool((by_t["z_oracle"].abs() < 0.15).all()),
              "largest_abs_oracle_mean_z_of_a_class": float(by_t["z_oracle"].abs().max())}
    by_reason = counts.groupby(level="model", sort=False).sum().loc[list(MODELS) + [ov.REF, ov.ORACLE]]
    res = {"name": name, "meas": meas, "rest": rest, "by_cls": by_cls, "pair": pair, "liq": liq, "checks": checks, "cz": cz, "by_t": by_t,
           "counts": by_reason, "samples": ov.sample_counts(win), "trades": trades, "win": win,
           "rows": {"windows": len(w["windows"]), "quotes": len(w["quotes"]), "fut": len(w["fut"])}}
    if WORLDS[name].get("groups"):
        res["a21"] = run_a21(w, win, trades, n_boot)
    return res


def run_a21(w: dict, win: pd.DataFrame, trades: pd.DataFrame, n_boot: int) -> dict:
    """The two measures of A21 on a world with groups of correlated roots, where the true matrix is known."""
    roots, index = w["roots"], w["index"]
    groups = {f"group {k + 1}": tuple(roots[i] for i in g) for k, g in enumerate(WORLDS["C"]["groups"])}
    has = ((win["skip"] == "") & win["primary"]).to_numpy()
    payoff, cost, b = (ob.panel(win, c, index, roots, has) for c in ("pnl_b", "cost_b", "b"))
    diag = w["F_true"] * np.eye(len(roots))[None]
    static = ob.earlier_mean_matrix(w["C"], index["slot"].to_numpy())
    mats = {"true": w["F_true"], "good": w["F_good"], "diagonal": diag, ob.STATIC: static}
    compare = [("true", ob.NONE), ("good", ob.NONE), ("diagonal", ob.NONE), (ob.STATIC, ob.NONE), ("true", ob.STATIC), ("good", "true")]
    day = index["day"].to_numpy()
    pv = ob.pair_variance(payoff, b, mats, day, roots, groups, compare, n_boot=n_boot)
    # the setting of the theory: the payoff less its expected value given the window's true variance, which is
    # (true variance - what the market charges for the window) / b; only a simulated world knows it
    charge = (1.0 + w["premium"]) * win["m_mkt"]
    mu = ob.panel(win.assign(mu=(win["v_true"] - charge) / win["b"]), "mu", index, roots, has)
    short = [("true", ob.NONE), ("diagonal", ob.NONE), (ob.STATIC, ob.NONE)]
    pv0 = ob.pair_variance(payoff - mu, b, mats, day, roots, groups, short, n_boot=n_boot)
    # the payoff the theory assumes: the realised variance as hedged (five-minute returns) less what the market charges, over b
    rvp = ob.panel(win.assign(rvp=(win["rv_hedge"] - charge) / win["b"]), "rvp", index, roots, has)
    pv_rv = ob.pair_variance(rvp - mu, b, mats, day, roots, groups, short, n_boot=n_boot)
    # the same noise with the edge cut to a tenth (in this world the edge of a window is several times its risk, so the
    # Sharpe ratio over days is set by how much the expected payoff varies from window to window, not by the risk Q measures)
    edge = "expected payoff, true matrix"
    zs, Fs = {edge: mu, edge + ", edge / 10": mu}, {edge: w["F_true"], edge + ", edge / 10": w["F_true"]}
    st_rv, pr_rv, _, _ = ob.book_table({edge: mu}, rvp, cost, Fs, b, day, n_boot=n_boot)
    st_sm, pr_sm, _, _ = ob.book_table({edge + ", edge / 10": mu}, rvp - 0.9 * mu, cost, Fs, b, day, n_boot=n_boot)
    st_rv, pr_rv = pd.concat([st_rv, st_sm]), pd.concat([pr_rv, pr_sm], ignore_index=True)
    bk = ob.books(np.where(np.isfinite(rvp), mu, np.nan), w["F_true"], b)
    okb = bk["status"] == "ok"
    m_ret = float(np.nanmedian(win["win_years"])) * ov.YEAR_MINUTES / ov.HEDGE_EVERY          # returns in a window as hedged
    risk = {k: float(np.nansum(bk[k] * (rvp - mu), 1)[okb].var()) for k in ob.BOOKS}           # predicted: 2 / m for both books
    edge_w = {k: np.nansum(bk[k] * mu, 1)[okb] for k in ob.BOOKS}                              # expected payoff of the unit-risk book
    zt = {m: ob.panel(trades[trades["model"] == m], "z", index, roots, (trades["traded"] & trades["primary"])[trades["model"] == m].to_numpy())
          for m in ("good", ov.ORACLE)}
    names = {"expected payoff, true matrix": (mu, w["F_true"]), "oracle z, true matrix": (zt[ov.ORACLE], w["F_true"]),
             "good z, true matrix": (zt["good"], w["F_true"]), "good z, good matrix": (zt["good"], w["F_good"]), "good z, diagonal matrix": (zt["good"], diag)}
    stats, paired, status, _ = ob.book_table({k: v[0] for k, v in names.items()}, payoff, cost, {k: v[1] for k, v in names.items()}, b, day, n_boot=n_boot)
    # measure 1 as changed by the A21 note: s = payoff - (f / b - 1) with the model's own f; var(s_i - h s_j) / var(s_i)
    fv, fg = ob.panel(win, "v_true", index, roots), ob.panel(win, "f_good", index, roots)
    fm, mm = {"true": fv, "good": fg, "diagonal": fv}, {"true": w["F_true"], "good": w["F_good"], "diagonal": diag}
    hr = ob.hedge_ratios(payoff, fm, b, mm, day, roots, static, groups, base="true", n_boot=n_boot)
    hr_rv = ob.hedge_ratios(rvp, fm, b, mm, day, roots, static, groups, base="true", n_boot=n_boot)
    ha, hv = hr[hr["group"] == "all"].set_index("model"), hr_rv[hr_rv["group"] == "all"].set_index("model")
    # why the ratio as written is not the 0.72 of the note: the market does not charge b for the window, so s keeps a level
    charge_p = ob.panel(win.assign(ch=(1.0 + w["premium"]) * win["m_mkt"]), "ch", index, roots, has)
    slot = index["slot"].to_numpy()

    def less_slot_mean(s):
        out = s.copy()
        for k in np.unique(slot):
            out[slot == k] -= np.nanmean(s[slot == k], 0)
        return out

    rows = []
    for pname, pay in (("straddle", payoff), ("realised variance", rvp)):
        for mname, f, F in (("true", fv, w["F_true"]), ("good", fg, w["F_good"])):
            s = ob.surprise(pay, f, b)
            for vname, sv in (("as written: s = p - (f / b - 1)", s), ("s less its mean by root and slot over the period", less_slot_mean(s)),
                              ("p - (f - what the market charges) / b (not observable)", pay - (f - charge_p) / b)):
                r = ob.pair_variance(sv, b, {"m": F}, day, roots, groups, [("m", ob.NONE)], n_boot=n_boot)
                r = r[r["group"] == "all"].iloc[0]
                rows.append({"payoff": pname, "model": mname, "s": vname, "mean of s": float(np.nanmean(sv)), "var of s": r["var_ref"],
                             "ratio": r["ratio"], "lo": r["lo"], "hi": r["hi"]})
    variants = pd.DataFrame(rows)
    cb = pd.DataFrame({"slot": slot, "x": np.nanmean(charge_p / b, 1)}).groupby("slot")["x"].mean()
    vr = variants.set_index(["payoff", "model", "s"])["ratio"]
    top = lambda t: t[t["group"] == "all"].set_index(["hedge", "ref"])
    allp, allp0, allrv = top(pv), top(pv0), top(pv_rv)
    sd, sd_rv = stats["sharpe_gross"].unstack("book"), st_rv["sharpe_gross"].unstack("book")
    rho4 = float(w["R"][0, 1] ** 4)
    key = ("true", ob.NONE)
    a20 = ["oracle z, true matrix", "good z, true matrix"]
    checks = {"A21 note, straddle, s as written: ratio with the true matrix (the note expects 0.72)": round(float(ha.loc["true", "ratio"]), 3),
              "A21 note, straddle, s less its mean by root and slot: ratio with the true matrix": round(float(vr["straddle", "true", "s less its mean by root and slot over the period"]), 3),
              "A21 note, straddle, p less the true expected payoff (not observable): ratio with the true matrix": round(float(vr["straddle", "true", "p - (f - what the market charges) / b (not observable)"]), 3),
              "A21 note, realised variance, s as written: ratio with the true matrix (the note expects 0.35), and 1 - rho^4": (round(float(hv.loc["true", "ratio"]), 3), round(1.0 - float(w["R"][0, 1] ** 4), 3)),
              "A21 note: a diagonal matrix leaves exactly 1": bool(ha.loc["diagonal", "ratio"] == 1.0),
              "A21 note: what the market charges over b, mean by slot": [round(float(x), 2) for x in cb],
              "variance_payoff: ratio of the true-matrix hedge, and 1 - rho^4": (round(float(allrv.loc[key, "ratio"]), 3), round(1.0 - rho4, 3)),
              "variance_payoff: true-matrix hedge cuts the pair variance": bool(allrv.loc[key, "hi"] < 1.0),
              "variance_payoff: variance of the unit-risk books about their expected payoff (diag, full), and 2 / m":
                  (round(risk["diag"], 4), round(risk["full"], 4), round(2.0 / m_ret, 4)),
              "variance_payoff: expected payoff of the unit-risk book, mean over windows (diag, full)":
                  (round(float(edge_w["diag"].mean()), 3), round(float(edge_w["full"].mean()), 3)),
              "variance_payoff: full has the larger expected payoff per unit of risk in every window": bool((edge_w["full"] >= edge_w["diag"] - 1e-9).all()),
              "variance_payoff: full not worse than diag over days (true matrix, z the expected payoff)": bool(sd_rv.iloc[0]["full"] >= sd_rv.iloc[0]["diag"]),
              "variance_payoff, edge / 10: full not worse than diag over days": bool(sd_rv.iloc[1]["full"] >= sd_rv.iloc[1]["diag"]),
              "straddle less its expected value: true-matrix hedge cuts the pair variance": bool(allp0.loc[key, "hi"] < 1.0),
              "straddle as written: true-matrix hedge cuts the pair variance": bool(allp.loc[key, "hi"] < 1.0),
              "straddle as written: full not worse than diag (true matrix, z the expected payoff)": bool(sd.loc["expected payoff, true matrix", "full"]
                                                                                                         >= sd.loc["expected payoff, true matrix", "diag"]),
              "straddle as written: full not worse than diag (true matrix, the z of A20)": bool((sd.loc[a20, "full"] >= sd.loc[a20, "diag"]).all()),
              "diagonal matrix: the hedge leaves the variance unchanged": bool(all(t.loc[("diagonal", ob.NONE), "ratio"] == 1.0 for t in (allp, allp0, allrv))),
              "diagonal matrix: full equals diag": bool(abs(sd.loc["good z, diagonal matrix", "full"] - sd.loc["good z, diagonal matrix", "diag"]) < 1e-9),
              "windows with a singular Q": int(status["singular"].sum()) if "singular" in status.columns else 0}
    return {"hr": hr, "hr_rv": hr_rv, "variants": variants, "pv": pv, "pv0": pv0, "pv_rv": pv_rv, "stats": stats, "st_rv": st_rv, "pr_rv": pr_rv, "paired": paired, "status": status, "checks": checks}


MEAS_FMT = {"mean_abs_z": "{:.2f}", "sharpe_gross": "{:.2f}", "sharpe_net": "{:.2f}"}
TEXT = {"A": "World A: an expiry every weekday at 15:00, so every straddle expires the day it is traded (class 0, all primary).",
        "B": "World B: Friday expiries only, 09:30 and 15:00 (Monday to Thursday the 09:30 series is the nearest; on Friday it expires inside the "
             "session and the 15:00 series is taken). Classes: Friday 0, Thursday 1, Wednesday 2, Tuesday 3, Monday 4; primary sample: Thursday and Friday.",
        "C": "World C: as world A with six roots in two groups of three; one-minute returns have correlation 0.9 inside a group and 0 between groups "
             "(amendment A21)."}


def ci(d: float, lo: float, hi: float) -> str:
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def report(res: dict) -> list[str]:
    L = [f"### {TEXT[res['name']]}", "",
         "Primary sample. Profit per trade in units of b; Sharpe ratio of the daily sum over roots and windows (252 days; a day without a trade "
         "counts as zero); rank correlation of z with the profit of a long straddle before costs. Days from the first day on which every model has a "
         "trade.", "", md(res["meas"], MEAS_FMT), ""]
    if res["rest"] is not None:
        L += ["The rest (a later expiry), same measures:", "", md(res["rest"], MEAS_FMT), ""]
    L += ["Paired differences on the primary sample (model minus ref; block bootstrap over days, 20-day blocks, 5,000 resamples, seed 0, 95% interval):", ""]
    p = res["pair"].copy()
    p["value"] = [ci(a, b, c) for a, b, c in zip(p["diff"], p["lo"], p["hi"])]
    L += [md(p.pivot(index=["model", "ref"], columns="stat", values="value")[ov.STATS]), "",
          "Costs per model over its primary trades (units of b): cost of a trade, mean |z|, cost per unit of |z|, correlation of the cost paid with |z|:", "",
          md(res["cz"]), "",
          "By expiry class (calendar days from the trade day to the expiry day), windows with a straddle: time to expiry over window length, mean log of "
          "(what the market charges for the window / b), mean z of the oracle, of the good model and of the reference (n_z windows with an oracle "
          "position), mean and standard deviation of the long straddle's profit and mean cost of one straddle, in units of b:", "",
          md(res["by_t"]), ""]
    if len(res["by_t"]) > 1:
        keep = res["by_cls"].loc[(slice(None), ["good", ov.ORACLE]), ["trades", "days", "mean_abs_z", "mean_gross", "mean_net", "sharpe_gross", "sharpe_net", "rank_corr"]]
        L += ["Measures by class, good model and oracle (each class as a strategy of its own, every day of the run):", "", md(keep, MEAS_FMT), ""]
    L += ["Windows by reason, all roots together (traded, or the first reason for which there is no trade):", "", md(res["counts"]), "",
          "Windows by root: with an option, in the primary sample and the rest, by class, with a profit:", "", md(res["samples"].drop(columns=["off_panel", "off_panel_primary"])), "",
          "Liquidity rule (on the windows with an option of the primary sample): "
          + "; ".join(f"{r}: {int(x.windows)} windows, share {x.share:.3f}, spread/mid {x.spread:.3f}, {'passes' if x.passes else 'fails'}" for r, x in res["liq"].iterrows()) + ".",
          f"Input rows: {res['rows']}.", f"Checks: {res['checks']}.", ""]
    if "a21" in res:
        a = res["a21"]
        def ratios(pv):
            pv = pv.copy()
            pv["ratio [95%]"] = [f"{r:.3f} [{lo:.3f}, {hi:.3f}]" for r, lo, hi in zip(pv["ratio"], pv["lo"], pv["hi"])]
            return md(pv.set_index(["group", "hedge", "ref"])[["pairs", "cells", "var", "var_ref", "ratio [95%]"]])

        pr = a["paired"].copy()
        pr["difference [95%]"] = [ci(d, lo, hi) for d, lo, hi in zip(pr["diff"], pr["lo"], pr["hi"])]
        fmt = {"sharpe_gross": "{:.2f}", "sharpe_net": "{:.2f}", "roots": "{:.2f}"}
        prv = a["pr_rv"].copy()
        prv["difference [95%]"] = [ci(d, lo, hi) for d, lo, hi in zip(prv["diff"], prv["lo"], prv["hi"])]
        def hedge_table(h):
            h = h.copy()
            for c in ("ratio", "static", "vs_static", "vs_base"):
                h[c + " [95%]"] = [f"{r:.3f} [{lo:.3f}, {hi:.3f}]" if np.isfinite(r) else "" for r, lo, hi in zip(h[c], h[c + "_lo"], h[c + "_hi"])]
            return md(h.set_index(["group", "model"])[["pairs", "cells", "var_s", "ratio [95%]", "cells_static", "static [95%]", "vs_static [95%]", "vs_base [95%]"]])

        L += ["A21, measure 1 as changed by the A21 note: s = payoff - (f / b - 1) with the model's own forecast f, and the variance of s_i - h s_j "
              "over the variance of s_i, pooled over the ordered pairs of a group (`ratio`; below 1: the hedge leaves less variance). Models: `true` "
              "(the true variances and the true matrix), `good` (the good model's variances with the true correlations), `diagonal` (the true "
              "variances, no covariance). `static`: the model's s with h from the mean realised matrix of the 60 earlier days of the slot; "
              "`vs_static`: the model's ratio over the static one on the same cells; `vs_base`: the model's ratio over that of `true`.", "",
              "On the straddle's payoff:", "", hedge_table(a["hr"]), "",
              "On the realised variance as hedged (five-minute returns) less what the market charges, over b:", "", hedge_table(a["hr_rv"]), "",
              "The ratio as written is NOT the 0.72 (straddle) and 0.35 (realised variance) that the A21 note quotes: those two figures were "
              "computed on the payoff less its true expected value, (f - what the market charges) / b, and the market of this world does not "
              "charge b for the window (it prices the session's minutes above the calendar average), so s as written keeps a level of about "
              "1 - charge / b, different by slot, and h times that level adds variance. The same pairs with three definitions of s "
              "(variance of s_i - h s_j over that of s_i; all pairs):", "",
              md(a["variants"].assign(**{"ratio [95%]": [f"{r:.3f} [{lo:.3f}, {hi:.3f}]" for r, lo, hi in zip(a["variants"]["ratio"], a["variants"]["lo"], a["variants"]["hi"])]})
                 .set_index(["payoff", "model", "s"])[["mean of s", "var of s", "ratio [95%]"]]), "",
              "The rest of this block is the record of the checks that led to the A21 note: measure 1 as A21 was first written, and measure 2, "
              "which the note withdrew (not used on real data).", "",
              "A21, measure 1 as first written. Variance of the hedged payoff of the pairs, hedge over ref (below 1: the hedge leaves less variance). `true`: h from "
              "the true matrix of the window; `diagonal`: the true variances and no covariance (h = 0); `static`: the mean realised matrix of the 60 "
              "earlier days of the slot; `good`: the true correlations with the good model's variances; `none`: no hedge. Three payoffs.", "",
              "(i) The payoff the theory is about: the realised variance as hedged (five-minute returns) less its true expected value, over b:", "",
              ratios(a["pv_rv"]), "",
              "(ii) The straddle's payoff less its expected value given the window's true variance (known only in a simulated world):", "", ratios(a["pv0"]), "",
              "(iii) The straddle's payoff as A21 is written:", "", ratios(a["pv"]), "",
              "A21, measure 2 (withdrawn): books over the roots with a position, scaled to predicted risk 1; Sharpe ratio of the daily sum before and after costs. "
              "`expected payoff`: z is the payoff's expected value given the window's true variance, for which `full` is the best book when the risk "
              "is Q.", "", "(i) On the payoff the theory is about (realised variance as hedged less what the market charges, over b). `edge / 10`: the same noise "
              "with the expected payoff cut to a tenth (costs unchanged, so read its rows before costs only):", "",
              md(a["st_rv"], fmt), "", md(prv.set_index(["a", "b", "stat"])[["difference [95%]"]]), "",
              "(iii) On the straddle's payoff, as A21 is written (the last four rows use the z of A20):", "",
              md(a["stats"], {"sharpe_gross": "{:.2f}", "sharpe_net": "{:.2f}", "roots": "{:.2f}"}), "",
              "Paired differences of the Sharpe ratios (same bootstrap):", "", md(pr.set_index(["a", "b", "stat"])[["difference [95%]"]]), "",
              "Windows by status of the book: " + "; ".join(f"{m}: {({k: int(v) for k, v in r[r > 0].items()})}" for m, r in a["status"].iterrows()) + ".",
              f"Checks: {a['checks']}.", ""]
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
    ap.add_argument("--n-boot", type=int, default=ov.N_BOOT)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--worlds", default="".join(WORLDS))
    a = ap.parse_args()
    t0 = time.time()
    lines = [f"Written by `experiments/o_synth.py` (seed {a.seed}; 3 roots (world C: 6), 300 days, 4 windows of 70 minutes; premium 5%, option spread 3% "
             f"of mid, futures spread 1 basis point, 0.2% noise in the vol level per stamp, {100 * RUN['drop']:.0f}% of the option quote rows missing, the "
             f"first {RUN['flag_days']} days flagged as without history). A smoke test of the code, not a result.", ""]
    for name in a.worlds:
        res = run_world(name, n_boot=a.n_boot, seed=a.seed, **RUN)
        lines += report(res)
        print(f"[{time.time() - t0:.0f}s] world {name} done", flush=True)
    print("\n".join(lines))
    if not a.no_write and a.worlds == "".join(WORLDS):
        write_notes(lines)
        print(f"written to {NOTES}")


if __name__ == "__main__":
    main()
