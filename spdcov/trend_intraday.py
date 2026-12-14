"""Resizing the trend book inside the day (amendment A15 of results/CONFIRMATION_PLAN_2.md).

The book is the A14 rule B book with base_har_arith on ticks (frozen spdcov/trend.py, imported, not changed). In
window k of a kept test day it is m_k w_d, m_k = sqrt(share_k w'F_d w / w'F_k w) clipped to [0.25, 2]. Every open
detail is fixed in results/p_trend/DESIGN_NOTES.md, section A15.

Parts: (1) inputs of an intraday name; (2) shares and multipliers; (3) accounting and costs; (4) measures and the
paired block bootstrap; (5) one period: run and files; (6) the descriptive diagnostics of A15.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import trend as tr

ROOT = tr.ROOT
INTRA = {"dev": {70: "tick_w70", 35: "tick_w35"}, "hold": {70: "hold_tick_w70", 35: "hold_tick_w35"},
         "pre17": {70: "pre17_tick_w70", 35: "pre17_tick_w35"}}
FILE_ARMS = ["base_persistence", "base_ewma", "base_har_arith", "fin_riem_ar_xs", "r3_rob_slot", "r3_avg"]
ARMS = ["none"] + FILE_ARMS + ["oracle_window"]          # oracle_window uses the window it sizes: look-ahead by construction
CLIP = (0.25, 2.0)
SHARE_DAYS = 60
BOOK = ("B", "base_har_arith")
ORDER = ["pre17", "hold", "dev"]
PERIOD_LABEL = {"pre17": "2020-22", "hold": "2022-24", "dev": "2024-26"}
A14_FINAL = ROOT / "results" / "p_trend" / "final"


# ------------------------------------------------------------------ 1. inputs

@dataclass
class Intra:
    name: str
    L: int                      # minutes per window
    K: int                      # windows per day
    cov: np.ndarray             # (T, K, n, n) realised window matrices of every kept day
    wret: np.ndarray            # (T, K, n) window log returns from the panel's one-minute returns
    forecasts: dict             # arm -> (T, K, n, n), NaN where no forecast
    dates: np.ndarray
    roots: list


def window_returns(ret: np.ndarray, L: int) -> np.ndarray:
    """(days, minutes, n) one-minute returns -> (days, K, n) sums over consecutive windows of L minutes."""
    days, M, n = ret.shape
    if M % L:
        raise ValueError(f"{M} minutes are not a multiple of {L}")
    return ret.reshape(days, M // L, L, n).sum(2)


def load_intra(period: str, L: int) -> Intra:
    from spdcov.data import forecast_path, panel_for
    name = INTRA[period][L]
    s = tr.load_series(name)
    K = s.per_day
    T = len(s.cov) // K
    n = s.cov.shape[1]
    assert (np.arange(len(s.cov)) == s.day * K + s.slot).all() and s.window == L and K * L == 280
    p = panel_for(name)
    assert list(p.roots) == list(s.roots) and (p.dates == s.dates).all()
    fc = {}
    for a in FILE_ARMS:
        f = forecast_path(name, a)
        if f.exists():
            fc[a] = np.load(f)["F"].reshape(T, K, n, n)
    return Intra(name, L, K, s.cov.reshape(T, K, n, n), window_returns(p.ret, L), fc, s.dates, list(s.roots))


# ------------------------------------------------------------------ 2. shares and multipliers (DESIGN_NOTES A15.2)

def shares(w: np.ndarray, cov: np.ndarray, days: np.ndarray, n_prev: int = SHARE_DAYS) -> np.ndarray:
    """share[a, k]: share of window k in the realised variance of the direction w[a] over the kept days
    days[a]-n_prev .. days[a]-1 (ratio of sums). NaN where fewer than n_prev earlier days exist or the sum is not positive."""
    out = np.full((len(days), cov.shape[1]), np.nan)
    for a, j in enumerate(days):
        if j < n_prev:
            continue
        g = np.einsum("a,ikab,b->k", w[a], cov[j - n_prev:j], w[a])
        tot = g.sum()
        if tot > 0:
            out[a] = g / tot
    return out


def multipliers(w: np.ndarray, Fd: np.ndarray, Fk: np.ndarray, share: np.ndarray) -> dict:
    """m (J, K) = sqrt(share q / f) clipped to CLIP, q = w'F_d w, f = w'F_k w; m = 1 where that is not defined.
    Also: raw (unclipped), ok (defined), fv (the forecast variance of window k for the unresized book: f, or share q where
    f is not usable), q."""
    q = tr.quad(w, Fd)
    f = np.einsum("ja,jkab,jb->jk", w, Fk, w)
    with np.errstate(all="ignore"):
        raw = np.sqrt(share * q[:, None] / f)
    ok = np.isfinite(raw) & (f > 0) & (q > 0)[:, None]
    m = np.where(ok, np.clip(np.where(ok, raw, 1.0), *CLIP), 1.0)
    fv = np.where(ok, f, np.nan_to_num(share) * q[:, None])
    return {"m": m, "raw": np.where(ok, raw, np.nan), "ok": ok, "fv": fv, "q": q}


def arm_multipliers(w: np.ndarray, Fd: np.ndarray, cov: np.ndarray, forecasts: dict, days: np.ndarray, n_prev: int = SHARE_DAYS) -> tuple[dict, np.ndarray]:
    """Multipliers of every arm on the kept days `days` (rows of cov and of the forecasts); w and Fd are aligned with `days`."""
    share = shares(w, cov, days, n_prev)
    out = {"none": multipliers(w, Fd, share[:, :, None, None] * Fd[:, None], share)}
    out["none"].update(m=np.ones(share.shape), raw=np.ones(share.shape))
    for a, F in forecasts.items():
        out[a] = multipliers(w, Fd, F[days], share)
    out["oracle_window"] = multipliers(w, Fd, cov[days], share)
    return {a: out[a] for a in ARMS if a in out}, share


# ------------------------------------------------------------------ 3. accounting and costs (DESIGN_NOTES A15.3)

def account(w: np.ndarray, slot: np.ndarray, pos: np.ndarray, ovn: np.ndarray, sess: np.ndarray, wret: np.ndarray, m: np.ndarray, h: np.ndarray) -> dict:
    """Weekday series of one arm.
    w (J, n): weights of the kept test days; slot (S,): for each weekday of the span the kept test day whose weight is held;
    pos (J,): weekday position of each kept test day; ovn, sess (S, n): overnight and session returns of the weekdays;
    wret (J, K, n): window returns of the kept test days; m (J, K): multipliers; h (n,): half-spreads."""
    wd = w[slot]
    gross = (wd * (ovn + sess)).sum(1)
    pw = np.einsum("jn,jkn->jk", w, wret)                       # window profit of the unresized book
    r_ovn = (w * ovn[pos]).sum(1)
    r_sess = (m * pw).sum(1)
    gross[pos] = r_ovn + r_sess
    mlast = np.ones(len(wd))
    mlast[pos] = m[:, -1]
    dw = np.zeros(wd.shape)
    dw[1:] = np.abs(wd[1:] - mlast[:-1, None] * wd[:-1])        # the 13:15 trade, booked on the next weekday
    steps = np.abs(m[:, 0] - 1.0) + np.abs(np.diff(m, axis=1)).sum(1)   # 08:35 and between windows, in units of |w|
    turn, cost = dw.sum(1), (dw * h).sum(1)
    turn[pos] += steps * np.abs(w).sum(1)
    cost[pos] += steps * (np.abs(w) * h).sum(1)
    return {"gross": gross, "cost": cost, "turn": turn, "r_sess": r_sess, "r_ovn": r_ovn, "pw": pw}


# ------------------------------------------------------------------ 4. measures and bootstrap

def measures(parts: list[dict]) -> dict:
    """Measures of one arm from the result dicts of one or several periods (concatenated in the order given)."""
    cat = lambda k: np.concatenate([p[k] for p in parts])
    gross, cost, turn = cat("gross"), cat("cost"), cat("turn")
    net = gross - cost
    r, v, q = cat("r_sess"), cat("v_sess"), cat("q")
    m, raw, ok = (np.concatenate([p[k].ravel() for p in parts]) for k in ("m", "raw", "ok"))
    with np.errstate(invalid="ignore"):
        lo, hi = ok & (raw <= CLIP[0]), ok & (raw >= CLIP[1])
    return {
        "sharpe_gross": tr.sharpe(gross), "sharpe_net": tr.sharpe(net), "ret_net_ann": float(net.mean() * tr.ANN_WEEKDAY),
        "vol_net_ann": float(net.std() * np.sqrt(tr.ANN_WEEKDAY)),
        "rv_over_fc": float(np.sqrt((r ** 2).sum() / v.sum())), "var_z": float((r / np.sqrt(v)).var()),
        "rv_over_daily_fc": float(np.sqrt((r ** 2).sum() / q.sum())), "var_z_daily_fc": float((r / np.sqrt(q)).var()),
        "turnover": float(turn.mean() * tr.ANN_WEEKDAY), "cost_per_year": float(cost.mean() * tr.ANN_WEEKDAY),
        "m_mean": float(m.mean()), "m_p05": float(np.quantile(m, 0.05)), "m_p95": float(np.quantile(m, 0.95)),
        "share_at_lower_clip": float(lo.mean()), "share_at_upper_clip": float(hi.mean()), "share_m_default": float((~ok).mean()),
        "worst_day": float(net.min()), "max_drawdown": tr.max_drawdown(net), "n_weekdays": int(len(net)), "n_kept": int(len(r)),
    }


def boot_stats(parts: list[dict], buckets: list[np.ndarray], idx: np.ndarray | None) -> dict:
    """Bootstrapped statistics of one arm: arrays (n_boot,), or scalars for idx None (the sample itself)."""
    s = {k: [] for k in ("n", "g1", "g2", "n1", "n2", "turn", "cost")}
    for p, b in zip(parts, buckets):
        T = len(p["r_sess"])
        net = p["gross"] - p["cost"]
        s["n"].append(np.bincount(b, minlength=T).astype(float))
        for key, x in (("g1", p["gross"]), ("g2", p["gross"] ** 2), ("n1", net), ("n2", net ** 2), ("turn", p["turn"]), ("cost", p["cost"])):
            s[key].append(np.bincount(b, x, minlength=T))
    s = {k: np.concatenate(v) for k, v in s.items()}
    cat = lambda k: np.concatenate([p[k] for p in parts])
    r, v = cat("r_sess"), cat("v_sess")
    z = r / np.sqrt(v)
    take = (lambda x: x[None, :]) if idx is None else (lambda x: x[idx])
    n = take(s["n"]).sum(1)

    def sh(a, b):
        mean = take(s[a]).sum(1) / n
        return mean / np.sqrt(take(s[b]).sum(1) / n - mean ** 2) * np.sqrt(tr.ANN_WEEKDAY)

    out = {"sharpe_net": sh("n1", "n2"), "sharpe_gross": sh("g1", "g2"),
           "rv_over_fc": np.sqrt(take(r ** 2).sum(1) / take(v).sum(1)), "var_z": take(z).var(1),
           "turnover": take(s["turn"]).sum(1) / n * tr.ANN_WEEKDAY, "cost_per_year": take(s["cost"]).sum(1) / n * tr.ANN_WEEKDAY}
    out["cost_in_sharpe"] = out["sharpe_gross"] - out["sharpe_net"]
    return out if idx is not None else {k: float(x[0]) for k, x in out.items()}


def paired(parts_m: list[dict], parts_ref: list[dict], buckets: list[np.ndarray], idx: np.ndarray) -> dict:
    """Arm minus reference per statistic with the percentile interval; for var_z and rv_over_fc also the ratio minus one."""
    bm, br = boot_stats(parts_m, buckets, idx), boot_stats(parts_ref, buckets, idx)
    pm, pr = boot_stats(parts_m, buckets, None), boot_stats(parts_ref, buckets, None)
    out = {}
    for k in bm:
        lo, hi = np.quantile(bm[k] - br[k], [0.025, 0.975])
        out[k] = {"diff": pm[k] - pr[k], "lo": float(lo), "hi": float(hi)}
        if k in ("var_z", "rv_over_fc"):
            lo, hi = np.quantile(bm[k] / br[k] - 1.0, [0.025, 0.975])
            out[k + "_rel"] = {"diff": pm[k] / pr[k] - 1.0, "lo": float(lo), "hi": float(hi)}
    return out


def measures_table(parts_by_arm: dict) -> pd.DataFrame:
    return pd.DataFrame([{"arm": a, **measures(parts)} for a, parts in parts_by_arm.items()])


def paired_table(parts_by_arm: dict, buckets: list[np.ndarray], n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Rows (arm, ref, stat): every arm minus `none`, each forecast arm minus the base_har_arith arm."""
    lengths = [len(p["r_sess"]) for p in next(iter(parts_by_arm.values()))]
    idx = tr.block_indices(lengths, 20, n_boot, seed)
    rows = []
    for a, parts in parts_by_arm.items():
        for ref in ("none", "base_har_arith"):
            if a == ref or ref not in parts_by_arm or (ref == "base_har_arith" and a not in FILE_ARMS):
                continue
            for stat, x in paired(parts, parts_by_arm[ref], buckets, idx).items():
                rows.append({"arm": a, "ref": ref, "stat": stat, **x})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 5. one period: run and files

PART_KEYS = ("gross", "cost", "turn", "r_sess", "v_sess", "q", "m", "raw", "ok")


def run_period(period: str, L: int) -> dict:
    """The resized books of one period and window length. The book, its weights and the weekday grid are those of the
    frozen A14 code (rule B, base_har_arith, ticks)."""
    inp = tr.load_inputs(period, "tick")
    prep = tr.prepare(inp)
    bt = tr.backtest(inp, prep, models=[BOOK[1]], rules=[BOOK[0]])
    w = bt["res"][BOOK]["w"]
    j = np.arange(inp.first_test, len(inp.kept))
    kd = inp.kept[j]
    span = np.arange(kd[0], kd[-1] + 1)
    slot = np.searchsorted(kd, span, side="right") - 1
    pos = kd - kd[0]
    it = load_intra(period, L)
    assert it.roots == inp.roots and (it.dates.astype(inp.dates.dtype) == inp.dates[inp.kept]).all()
    Fd = inp.forecasts[BOOK[1]][j]
    mult, share = arm_multipliers(w, Fd, it.cov, it.forecasts, j)
    arms = {}
    for a, mu in mult.items():
        acc = account(w, slot, pos, inp.ovn[span], inp.sess[span], it.wret[j], mu["m"], inp.half_spread)
        v = mu["q"] if a == "none" else (mu["m"] ** 2 * mu["fv"]).sum(1)
        arms[a] = {**acc, "v_sess": v, "q": mu["q"], "m": mu["m"], "raw": mu["raw"], "ok": mu["ok"]}
    # checks (no portfolio return of a resized book involved)
    checks = {"window_returns_vs_A14_session_max_abs_diff": float(np.abs(it.wret.sum(1) - inp.sess[inp.kept]).max())}
    pers = it.forecasts.get("base_persistence")
    if pers is not None:
        flat_c, flat_f = it.cov.reshape(-1, *it.cov.shape[2:]), pers.reshape(-1, *pers.shape[2:])
        checks["persistence_file_equals_previous_window_max_abs_diff"] = float(np.abs(flat_f[1:] - flat_c[:-1]).max())
    f14 = A14_FINAL / f"{period}_tick"
    if (f14 / "returns.npz").exists():
        p14, b14, meta = tr.load_parts(f14)
        ref = p14[BOOK]
        none = arms["none"]
        checks["none_vs_A14"] = {k: float(np.abs(none[k] - ref[k]).max()) for k in ("gross", "cost", "turn", "r_sess", "v_sess")}
        checks["none_vs_A14"]["net"] = float(np.abs((none["gross"] - none["cost"]) - (ref["gross"] - ref["cost"])).max())
        checks["none_vs_A14"]["r_ovn"] = float(np.abs(none["r_ovn"] - (ref["r_c2c"] - ref["r_sess"])).max())
        checks["none_vs_A14"]["dates_equal"] = bool((meta["dates"] == bt["dates"]).all() and (b14 == bt["bucket"]).all())
        z = np.load(f14 / "weights.npz")
        k14 = [str(k) for k in z["keys"]].index("|".join(BOOK))
        checks["weights_vs_A14_max_abs_diff"] = float(np.abs(z["w"][k14] - w).max())
    checks["m_default_count"] = {a: int((~x["ok"]).sum()) for a, x in arms.items()}
    return {"period": period, "L": L, "K": it.K, "name": it.name, "arms": arms, "dates": bt["dates"], "kept_dates": bt["kept_dates"],
            "bucket": bt["bucket"], "share": share, "pw": arms["none"]["pw"], "r_ovn": arms["none"]["r_ovn"],
            "g": np.einsum("ja,jkab,jb->jk", w, it.cov[j], w), "q": arms["none"]["q"], "rv_day": tr.quad(w, inp.cov[j]),
            "w": w, "roots": inp.roots, "half_spread": inp.half_spread, "checks": checks}


def write_period(out_dir: Path, run: dict) -> dict:
    """returns.npz, measures.csv, paired.csv, checks.json of one period and window length."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = list(run["arms"])
    np.savez_compressed(out_dir / "returns.npz", arms=np.array(arms), dates=run["dates"], kept_dates=run["kept_dates"], bucket=run["bucket"],
                        share=run["share"], pw=run["pw"], r_ovn=run["r_ovn"], g=run["g"], rv_day=run["rv_day"],
                        **{k: np.stack([run["arms"][a][k] for a in arms]) for k in PART_KEYS})
    by_arm = {a: [x] for a, x in run["arms"].items()}
    meas = measures_table(by_arm)
    pair = paired_table(by_arm, [run["bucket"]])
    meas.to_csv(out_dir / "measures.csv", index=False)
    pair.to_csv(out_dir / "paired.csv", index=False)
    info = {"period": run["period"], "window_minutes": run["L"], "windows_per_day": run["K"], "name": run["name"], "arms": arms,
            "test_days": int(len(run["kept_dates"])), "weekdays_in_span": int(len(run["dates"])), "clip": list(CLIP), "share_days": SHARE_DAYS,
            "share_mean_by_window": run["share"].mean(0).tolist(), "checks": run["checks"]}
    (out_dir / "checks.json").write_text(json.dumps(info, indent=1))
    return {"meas": meas, "pair": pair, "info": info}


def load_parts(folder: Path) -> tuple[dict, np.ndarray, dict]:
    """{arm: result dict}, the bucket vector and the other arrays of a returns.npz written by write_period."""
    z = np.load(folder / "returns.npz")
    parts = {str(a): {k: z[k][i] for k in PART_KEYS} for i, a in enumerate(z["arms"])}
    extra = {k: z[k] for k in ("dates", "kept_dates", "share", "pw", "r_ovn", "g", "rv_day")}
    return parts, z["bucket"], extra


def fmt_ci(d: float, lo: float, hi: float, pct: bool = False, nd: int = 2) -> str:
    return tr.fmt_ci(d, lo, hi, pct, nd)


def table_md(meas: pd.DataFrame, pair: pd.DataFrame, scope: str = "") -> list[str]:
    """The A15 table of one scope: one row per arm."""
    P = pair.set_index(["arm", "ref", "stat"]) if len(pair) else None

    def ci(a, ref, stat, pct=False):
        if P is None or (a, ref, stat) not in P.index:
            return "-"
        x = P.loc[(a, ref, stat)]
        return fmt_ci(x["diff"], x["lo"], x["hi"], pct)

    L = []
    for _, x in meas.iterrows():
        a = x["arm"]
        L.append(f"| {scope + ' | ' if scope else ''}{a} | {x.sharpe_gross:.2f} | {x.sharpe_net:.2f} | {ci(a, 'none', 'sharpe_net')} | {ci(a, 'none', 'sharpe_gross')} | "
                 f"{ci(a, 'base_har_arith', 'sharpe_net')} | {x.rv_over_fc:.3f} | {x.var_z:.3f} | {ci(a, 'none', 'var_z_rel', True, )} | {x.turnover:.0f} | "
                 f"{100 * x.cost_per_year:.2f}% | {x.m_mean:.2f} | {x.m_p05:.2f} | {x.m_p95:.2f} | {100 * x.share_at_lower_clip:.1f}% | {100 * x.share_at_upper_clip:.1f}% |")
    return L


TABLE_HEAD = ["arm", "Sharpe gross", "Sharpe net", "net - none", "gross - none", "net - base_har_arith arm", "realised/forecast session", "var z session",
              "var z vs none", "turnover /yr", "cost /yr", "m mean", "m 5%", "m 95%", "at 0.25", "at 2"]


def table_head(scope: bool = False) -> list[str]:
    cols = (["scope"] if scope else []) + TABLE_HEAD
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


# ------------------------------------------------------------------ 6. diagnostics (DESIGN_NOTES A15.4)

def fifths(x: np.ndarray, n: int = 5) -> np.ndarray:
    """Equal-count bins 0..n-1 by rank (ties in the order of the data)."""
    rank = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return rank * n // len(x)


def by_fifth(key: np.ndarray, cols: dict, rms: dict | None = None) -> pd.DataFrame:
    """Per fifth of `key`: number of days, mean key, mean of each column of `cols`, root mean square of each of `rms`."""
    f = fifths(key)
    rows = []
    for k in range(5):
        s = f == k
        row = {"fifth": k + 1, "days": int(s.sum()), "key_mean": float(key[s].mean())}
        row.update({name: float(x[s].mean()) for name, x in cols.items()})
        row.update({name: float(np.sqrt((x[s] ** 2).mean())) for name, x in (rms or {}).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def a14_day_arrays(period: str, key: tuple = BOOK) -> dict:
    """Kept-test-day arrays of one A14 rule and model on ticks: ratio, net, session leg, overnight leg, cost (returns in units of capital)."""
    parts, bucket, meta = tr.load_parts(A14_FINAL / f"{period}_tick")
    p = parts[key]
    pos = np.searchsorted(meta["dates"], meta["kept_dates"])
    return {"ratio": np.sqrt(p["rv_sess"] / p["v_sess"]), "net": p["gross"][pos] - p["cost"][pos], "sess": p["r_sess"], "ovn": p["r_c2c"] - p["r_sess"],
            "cost": p["cost"][pos], "rv": p["rv_sess"], "v": p["v_sess"]}


def diag_a(days: dict) -> pd.DataFrame:
    """Profit of the unresized book by fifth of realised over forecast portfolio volatility (basis points a day)."""
    bp = 1e4
    return by_fifth(days["ratio"], {"net_bp": bp * days["net"], "session_bp": bp * days["sess"], "overnight_bp": bp * days["ovn"], "cost_bp": bp * days["cost"]}).rename(
        columns={"key_mean": "ratio_mean"})


def diag_b(extra: dict, q: np.ndarray) -> dict:
    """(b) 70-minute windows: profit and ratio of windows 2..K by fifth of the window-1 ratio; session profit and day ratio
    by fifth of the absolute overnight return over forecast volatility."""
    bp = 1e4
    share0 = extra["share"][:, 0]
    rho1 = np.sqrt(extra["g"][:, 0] / (share0 * q))
    rest = np.sqrt(extra["g"][:, 1:].sum(1) / ((1.0 - share0) * q))
    rho_d = np.sqrt(extra["rv_day"] / q)
    w1 = by_fifth(rho1, {"profit_rest_bp": bp * extra["pw"][:, 1:].sum(1), "profit_window1_bp": bp * extra["pw"][:, 0]},
                  {"ratio_rest_rms": rest, "ratio_day_rms": rho_d}).rename(columns={"key_mean": "ratio_window1_mean"})
    a = np.abs(extra["r_ovn"]) / np.sqrt(q)
    ov = by_fifth(a, {"session_profit_bp": bp * extra["pw"].sum(1), "overnight_profit_bp": bp * extra["r_ovn"]}, {"ratio_day_rms": rho_d}).rename(
        columns={"key_mean": "abs_overnight_over_fc_mean"})
    return {"window1": w1, "overnight": ov, "corr_rho1_rest": float(np.corrcoef(rho1, rest)[0, 1]), "corr_absovn_rhoday": float(np.corrcoef(a, rho_d)[0, 1])}


def split_ratios(rv: np.ndarray, v: np.ndarray, r: np.ndarray) -> dict:
    """mean w'Cw / mean w'Fw and mean R^2 / mean w'Cw (ratios of sums), and their product."""
    a, b = float(rv.sum() / v.sum()), float((r ** 2).sum() / rv.sum())
    return {"realised_over_forecast_var": a, "sq_return_over_realised_var": b, "sq_return_over_forecast_var": a * b}


def with_signal(prep: dict, s: np.ndarray, key: str = "alt") -> dict:
    """A copy of the prepared inputs of A14 with one more signal array (weekdays x assets) under `key`."""
    return {**prep, "sig_prev": {**prep["sig_prev"], key: s}}
