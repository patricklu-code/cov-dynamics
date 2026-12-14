"""Descriptive diagnostics of A15 (DESIGN_NOTES A15.4), saved to results/p_trend/intraday/diag/.

    python -m experiments.p_intra_diag [--periods pre17 hold dev] [--intra results/p_trend/intraday/final] [--draws 200]

(a) profit of the unresized A14 book by fifth of realised over forecast portfolio volatility; (b) profit of windows
2 to 4 by fifth of the window-1 ratio, and session profit by fifth of the absolute overnight return; (c) the split of
the shortfall of the A14 forecasts under rule B, with a random-sign book next to it; (d) the oracle of A14 with
random signs and with all-long books. Reads the stored A14 and A15 return files; (c) and (d) rerun the frozen A14
backtest with other signals. Uses only functions of spdcov/trend.py and spdcov/trend_intraday.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import trend as tr
from spdcov import trend_intraday as ti

BASE = Path(__file__).resolve().parents[1] / "results" / "p_trend" / "intraday"
FORECAST_MODELS = [m for m in tr.MODELS if m != "oracle"]
PAIR = ["base_har_arith", "oracle"]


def cat(dicts: list[dict]) -> dict:
    return {k: np.concatenate([d[k] for d in dicts]) for k in dicts[0]}


def scope_frames(per_period: dict, fn) -> pd.DataFrame:
    """fn applied to each period and to the pooled days; rows get a `scope` column."""
    out = [fn(v).assign(scope=ti.PERIOD_LABEL[p]) for p, v in per_period.items()]
    if len(per_period) > 1:
        out.append(fn(cat(list(per_period.values()))).assign(scope="pooled"))
    d = pd.concat(out, ignore_index=True)
    return d[["scope"] + [c for c in d.columns if c != "scope"]]


def sharpe_from_sums(s1, s2, n):
    mean = s1 / n
    return mean / np.sqrt(s2 / n - mean ** 2) * np.sqrt(tr.ANN_WEEKDAY)


def summarise(x: np.ndarray) -> dict:
    lo, hi = np.quantile(x, [0.025, 0.975])
    return {"mean": float(x.mean()), "p2.5": float(lo), "p97.5": float(hi)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=ti.ORDER)
    ap.add_argument("--intra", default=str(BASE / "final"))
    ap.add_argument("--out", default=str(BASE / "diag"))
    ap.add_argument("--draws", type=int, default=200)
    args = ap.parse_args()
    t0 = time.time()
    periods = [p for p in ti.ORDER if p in args.periods]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    intra = Path(args.intra)
    scopes = [ti.PERIOD_LABEL[p] for p in periods] + (["pooled"] if len(periods) > 1 else [])
    L = ["# A15 diagnostics (descriptive)", "",
         f"Periods: {', '.join(ti.PERIOD_LABEL[p] for p in periods)}. Book: A14 rule B with `base_har_arith` on ticks unless stated. Profit in basis points of capital a day.",
         "Fifth 1 = lowest ratio. Definitions: `results/p_trend/DESIGN_NOTES.md`, section A15.4. No intervals: these tables describe, they do not test.", ""]

    # ---- (a)
    days = {p: ti.a14_day_arrays(p) for p in periods}
    a = scope_frames(days, ti.diag_a)
    a.to_csv(out / "a_profit_by_fifth_of_day_ratio.csv", index=False)
    L += ["## (a) Profit of the unresized book by fifth of realised over forecast portfolio volatility of the day", "",
          "`ratio_mean`: mean of sqrt(w'Cw / w'Fw) in the fifth. Net = overnight leg + session leg - cost booked on the day.", "", tr.md(a, index=False), ""]

    # ---- (b)
    ex = {}
    for p in periods:
        folder = intra / f"{p}_w70" if (intra / f"{p}_w70").exists() else intra / "w70"
        parts, _, extra = ti.load_parts(folder)
        ex[p] = {**{k: extra[k] for k in ("share", "pw", "r_ovn", "g", "rv_day")}, "q": parts["none"]["q"]}
    b1 = scope_frames(ex, lambda e: ti.diag_b(e, e["q"])["window1"])
    b2 = scope_frames(ex, lambda e: ti.diag_b(e, e["q"])["overnight"])
    corr = {ti.PERIOD_LABEL[p]: {k: v for k, v in ti.diag_b(e, e["q"]).items() if k.startswith("corr")} for p, e in ex.items()}
    if len(periods) > 1:
        e = cat(list(ex.values()))
        corr["pooled"] = {k: v for k, v in ti.diag_b(e, e["q"]).items() if k.startswith("corr")}
    b1.to_csv(out / "b_windows_2_to_4_by_fifth_of_window_1_ratio.csv", index=False)
    b2.to_csv(out / "b_session_by_fifth_of_abs_overnight.csv", index=False)
    (out / "b_correlations.json").write_text(json.dumps(corr, indent=1))
    L += ["## (b) What the first window and the overnight leg reveal (70-minute windows)", "",
          "By fifth of the window-1 ratio sqrt(w'C_1 w / (share_1 w'F_d w)): gross profit of windows 2 to 4 of the unresized book, profit of window 1,",
          "and the root mean square of the realised over forecast ratio of windows 2 to 4 and of the whole day.", "", tr.md(b1, index=False), "",
          "By fifth of |overnight portfolio return| / forecast session volatility: session and overnight profit, root mean square day ratio.", "", tr.md(b2, index=False), "",
          "Correlations across days (window-1 ratio with the ratio of windows 2 to 4; absolute overnight return over forecast with the day ratio): "
          + "; ".join(f"{s}: {c['corr_rho1_rest']:.2f}, {c['corr_absovn_rhoday']:.2f}" for s, c in corr.items()) + ".", ""]

    # prediction 5
    sc = "pooled" if len(periods) > 1 else scopes[0]
    drop = lambda d, col: float(d[(d.scope == sc) & (d.fifth == 1)][col].iloc[0] - d[(d.scope == sc) & (d.fifth == 5)][col].iloc[0])
    p5 = {"scope": sc, "drop_windows_2_to_4_bp": drop(b1, "profit_rest_bp"), "drop_day_net_bp": drop(a, "net_bp"), "drop_day_session_bp": drop(a, "session_bp"),
          "drop_day_overnight_bp": drop(a, "overnight_bp")}
    p5["ratio_to_day_net"] = p5["drop_windows_2_to_4_bp"] / p5["drop_day_net_bp"]
    p5["ratio_to_day_session"] = p5["drop_windows_2_to_4_bp"] / p5["drop_day_session_bp"]
    (out / "prediction_5.json").write_text(json.dumps(p5, indent=1))
    L += [f"Prediction 5 ({sc}): mean profit of the lowest fifth minus the highest fifth. Windows 2 to 4 by window-1 ratio: {p5['drop_windows_2_to_4_bp']:+.2f} bp. "
          f"Day net by day ratio: {p5['drop_day_net_bp']:+.2f} bp (session leg {p5['drop_day_session_bp']:+.2f}, overnight leg {p5['drop_day_overnight_bp']:+.2f}). "
          f"Ratio: {p5['ratio_to_day_net']:.2f} of the day net drop, {p5['ratio_to_day_session']:.2f} of the session-leg drop.", ""]

    # ---- (c) trend book
    rows = []
    for m in FORECAST_MODELS:
        d = {p: ti.a14_day_arrays(p, ("B", m)) for p in periods}
        for s, x in list(zip([ti.PERIOD_LABEL[p] for p in periods], d.values())) + ([("pooled", cat(list(d.values())))] if len(periods) > 1 else []):
            rows.append({"model": m, "scope": s, "book": "trend", **ti.split_ratios(x["rv"], x["v"], x["sess"]),
                         "realised_over_target_vol": float(np.sqrt((x["sess"] ** 2).sum() / x["v"].sum()))})
    c_trend = pd.DataFrame(rows)

    # ---- (c), (d): random signs and all-long books through the frozen A14 backtest
    ctx = {}
    for p in periods:
        inp = tr.load_inputs(p, "tick")
        ctx[p] = (inp, tr.prepare(inp))
    rng = np.random.default_rng(0)
    B = args.draws
    csum = {(p, m): np.zeros((B, 3)) for p in periods for m in FORECAST_MODELS}             # rv, v, r^2
    dsum = {(p, r, m): np.zeros((B, 3)) for p in periods for r in ("A", "B") for m in PAIR}   # sum, sum of squares, count of gross
    for b in range(B):
        for p in periods:
            inp, prep = ctx[p]
            s = prep["sig_prev"]["combined"]
            bt = tr.backtest(inp, ti.with_signal(prep, s * rng.choice([-1.0, 1.0], size=s.shape)), signal="alt", rules=["A", "B"])
            for m in FORECAST_MODELS:
                x = bt["res"][("B", m)]
                csum[(p, m)][b] = x["rv_sess"].sum(), x["v_sess"].sum(), (x["r_sess"] ** 2).sum()
            for r in ("A", "B"):
                for m in PAIR:
                    g = bt["res"][(r, m)]["gross"]
                    dsum[(p, r, m)][b] = g.sum(), (g ** 2).sum(), len(g)
    rows = []
    for m in FORECAST_MODELS:
        for s in scopes:
            x = sum(csum[(p, m)] for p in periods) if s == "pooled" else csum[(periods[scopes.index(s)], m)]
            a_, b_ = x[:, 0] / x[:, 1], x[:, 2] / x[:, 0]
            rows.append({"model": m, "scope": s, "book": f"random signs ({B} draws)",
                         **{f"realised_over_forecast_var_{k}": v for k, v in summarise(a_).items()}, **{f"sq_return_over_realised_var_{k}": v for k, v in summarise(b_).items()},
                         **{f"sq_return_over_forecast_var_{k}": v for k, v in summarise(a_ * b_).items()}})
    c_rand = pd.DataFrame(rows)
    c_trend.to_csv(out / "c_split_trend_book.csv", index=False)
    c_rand.to_csv(out / "c_split_random_signs.csv", index=False)
    j = c_trend.merge(c_rand, on=["model", "scope"])
    show = pd.DataFrame({
        "model": j.model, "scope": j.scope, "realised/forecast var, trend": j.realised_over_forecast_var.map("{:.3f}".format),
        "random signs": [f"{a_:.3f} [{l:.3f}, {h:.3f}]" for a_, l, h in zip(j["realised_over_forecast_var_mean"], j["realised_over_forecast_var_p2.5"], j["realised_over_forecast_var_p97.5"])],
        "sq. return/realised var, trend": j.sq_return_over_realised_var.map("{:.3f}".format),
        "random signs ": [f"{a_:.3f} [{l:.3f}, {h:.3f}]" for a_, l, h in zip(j["sq_return_over_realised_var_mean"], j["sq_return_over_realised_var_p2.5"], j["sq_return_over_realised_var_p97.5"])],
        "product, trend": j.sq_return_over_forecast_var.map("{:.3f}".format),
        "random signs  ": [f"{a_:.3f} [{l:.3f}, {h:.3f}]" for a_, l, h in zip(j["sq_return_over_forecast_var_mean"], j["sq_return_over_forecast_var_p2.5"], j["sq_return_over_forecast_var_p97.5"])],
        "realised/target vol, trend": j.realised_over_target_vol.map("{:.3f}".format)})
    L += ["## (c) The split of the shortfall of the A14 forecasts under rule B (session accounting, ticks)", "",
          "First ratio: sum of w'Cw over sum of w'Fw (the forecast against the realised portfolio variance; C = realised daily matrix). Second ratio: sum of squared",
          "session returns over sum of w'Cw (the realised variance against the squared return). Product = (realised over target volatility of A14)^2. Random signs: the",
          f"combined signal times an independent random sign per day and asset, rule B with the same model, {B} draws: mean [2.5%, 97.5%].", "", tr.md(show, index=False), ""]

    # ---- (d)
    rows = []
    for r in ("A", "B"):
        for s in scopes:
            ps = periods if s == "pooled" else [periods[scopes.index(s)]]
            x = {m: sum(dsum[(p, r, m)] for p in ps) for m in PAIR}
            sh = {m: sharpe_from_sums(x[m][:, 0], x[m][:, 1], x[m][:, 2]) for m in PAIR}
            ret = {m: x[m][:, 0] / x[m][:, 2] * tr.ANN_WEEKDAY for m in PAIR}
            for name, v in (("sharpe_gross_forecast", sh[PAIR[0]]), ("sharpe_gross_oracle", sh[PAIR[1]]), ("sharpe_gross_oracle_minus_forecast", sh[PAIR[1]] - sh[PAIR[0]]),
                            ("return_a_year_forecast", ret[PAIR[0]]), ("return_a_year_oracle", ret[PAIR[1]]), ("return_a_year_oracle_minus_forecast", ret[PAIR[1]] - ret[PAIR[0]])):
                rows.append({"rule": r, "scope": s, "stat": name, **summarise(v), "share_of_draws_above_zero": float((v > 0).mean())})
    d_rand = pd.DataFrame(rows)
    d_rand.to_csv(out / "d_oracle_random_signs.csv", index=False)
    rows = []
    for book in ("trend (A14)", "all long, signal +1", "all long, signal |combined|"):
        res = {}
        for p in periods:
            inp, prep = ctx[p]
            s = prep["sig_prev"]["combined"]
            if book.startswith("trend"):
                res[p] = tr.backtest(inp, prep, models=PAIR, rules=["A", "B"])["res"]
            else:
                alt = np.ones(s.shape) if book.endswith("+1") else np.abs(s)
                res[p] = tr.backtest(inp, ti.with_signal(prep, alt), signal="alt", models=PAIR, rules=["A", "B"])["res"]
        for r in ("A", "B"):
            for s in scopes:
                ps = periods if s == "pooled" else [periods[scopes.index(s)]]
                g = {m: np.concatenate([res[p][(r, m)]["gross"] for p in ps]) for m in PAIR}
                rows.append({"book": book, "rule": r, "scope": s, "sharpe_gross_forecast": tr.sharpe(g[PAIR[0]]), "sharpe_gross_oracle": tr.sharpe(g[PAIR[1]]),
                             "sharpe_gross_oracle_minus_forecast": tr.sharpe(g[PAIR[1]]) - tr.sharpe(g[PAIR[0]]),
                             "return_a_year_forecast": float(g[PAIR[0]].mean() * tr.ANN_WEEKDAY), "return_a_year_oracle": float(g[PAIR[1]].mean() * tr.ANN_WEEKDAY)})
    d_long = pd.DataFrame(rows)
    d_long.to_csv(out / "d_oracle_trend_and_all_long.csv", index=False)
    L += ["## (d) The day oracle of A14 with other signals (gross, ticks)", "",
          "Forecast = `base_har_arith`, oracle = the day's realised matrix, both through the A14 sizing rules. The oracle's gain with the trend signal, with random",
          f"signs ({B} draws: mean and 2.5/97.5 percentiles over draws) and with all-long books.", "", "Trend signal and all-long books:", "", tr.md(d_long, index=False, fmt="{:.3f}"), "",
          "Random signs:", "", tr.md(d_rand, index=False, fmt="{:.3f}"), ""]
    (out / "DIAG.md").write_text("\n".join(L))
    print(f"diagnostics written to {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
