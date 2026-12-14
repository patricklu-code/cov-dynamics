"""Stage 1 of the trend study (A14): one continuous price series per root, 2020-11 to 2026-10.

    python -m experiments.p_trend_prices [--jobs 8]

Reads the raw one-minute bars of both ranks (and the daily bars of 2019-01..2020-10 when present), writes
data/trend/prices.npz, data/trend/half_spread.csv and the check tables under results/p_trend/prices/.
No portfolio or strategy return is computed here. Rules: results/p_trend/DESIGN_NOTES.md, section 1.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from spdcov import trend as tr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p_trend" / "prices"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tr.TREND.mkdir(parents=True, exist_ok=True)
    contracts = tr.panel_contracts()
    res = Parallel(n_jobs=args.jobs)(delayed(tr.build_root)(r, contracts[r]) for r in tr.ROOTS)
    print(f"built {len(res)} roots in {time.time() - t0:.0f}s", flush=True)
    days = res[0]["days"]
    stack = lambda k: np.stack([r[k] for r in res], axis=1)
    arrays = {k: stack(k) for k in ("ovn", "sess", "iid", "p0835", "p1315", "flags")}
    daily = arrays["ovn"] + arrays["sess"]
    logp = np.cumsum(daily, axis=0)
    # anchor: the index equals the actual 13:15 price on the last day with a price
    for i in range(len(tr.ROOTS)):
        ok = np.flatnonzero(np.isfinite(arrays["p1315"][:, i]))
        logp[:, i] += np.log(arrays["p1315"][ok[-1], i]) - logp[ok[-1], i]
    hist = {"hist_dates": res[0]["hist_days"], "hist_ret": np.stack([r["hist_ret"] for r in res], axis=1),
            "hist_flags": np.stack([r["hist_flags"] for r in res], axis=1)}
    np.savez_compressed(tr.PRICES, dates=days, roots=np.array(tr.ROOTS), logp=logp, flag_names=np.array(tr.FLAGS), **arrays, **hist)
    has_hist = bool(len(hist["hist_dates"]))
    print(f"saved {tr.PRICES}; daily history rows {len(hist['hist_dates'])}", flush=True)

    # ---- checks
    flags = arrays["flags"]
    bit = {n: 1 << k for k, n in enumerate(tr.FLAGS)}
    dates = pd.DatetimeIndex(days)
    rows = []
    for name, (a, b) in tr.PERIOD_DATES.items():
        m = (dates >= a) & (dates <= b)
        for i, r in enumerate(tr.ROOTS):
            f = flags[m, i]
            rows.append({"period": name, "root": r, "weekdays": int(m.sum()), "with_price": int(((f & bit["no_price"]) == 0).sum()),
                         **{n: int(((f & bit[n]) > 0).sum()) for n in tr.FLAGS}})
    counts = pd.DataFrame(rows)
    counts.to_csv(OUT / "days_and_flags.csv", index=False)
    rolls = pd.DataFrame({r: pd.Series((flags[:, i] & bit["roll"]) > 0, index=dates).groupby(dates.year).sum() for i, r in enumerate(tr.ROOTS)}).T
    rolls.to_csv(OUT / "rolls_per_year.csv")

    # session return against the panel and the realised matrices; variance ratios
    chk = []
    for period, cfg in tr.PERIODS.items():
        for series in ("tick", "bars"):
            s = tr.load_series(cfg[series])
            pos = np.searchsorted(days, s.dates)
            assert (days[pos] == s.dates).all()
            cols = [tr.ROOTS.index(r) for r in s.roots]
            sess = arrays["sess"][pos][:, cols]
            c2c = daily[pos][:, cols]
            diag = np.einsum("tii->ti", s.cov)
            row = {"period": period, "series": series}
            if series == "bars":
                from spdcov.data import panel_for
                p = panel_for(cfg["bars"])
                assert list(p.roots) == list(s.roots)
                d = np.abs(sess - p.ret.sum(1))
                for j, r in enumerate(s.roots):
                    chk.append({**row, "root": r, "check": "max_abs_diff_session_vs_panel", "value": float(d[:, j].max()),
                                "extra": int((d[:, j] > 1e-9).sum())})
            for j, r in enumerate(s.roots):
                x = sess[:, j] ** 2 - diag[:, j]
                chk.append({**row, "root": r, "check": "mean_sq_session_over_mean_realised_var", "value": float((sess[:, j] ** 2).mean() / diag[:, j].mean()),
                            "extra": float(x.mean() / (x.std() / np.sqrt(len(x))))})
                chk.append({**row, "root": r, "check": "c2c_over_session_variance", "value": float((c2c[:, j] ** 2).sum() / (sess[:, j] ** 2).sum()),
                            "extra": float((c2c[:, j] ** 2).sum() / diag[:, j].sum())})
    chk = pd.DataFrame(chk)
    chk.to_csv(OUT / "checks.csv", index=False)

    hs = tr.half_spreads(days, arrays["p1315"])
    hs.to_csv(tr.TREND / "half_spread.csv", index=False)
    hs.to_csv(OUT / "half_spread.csv", index=False)

    # ---- PRICES.md
    L = ["# Stage 1: continuous prices per root", "",
         f"Written {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC by `experiments/p_trend_prices.py`. Rules: `results/p_trend/DESIGN_NOTES.md`, section 1. "
         "No strategy or portfolio return was computed. Files: `data/trend/prices.npz` (instance), tables in this folder.", "",
         f"Weekdays 2020-11-02 to 2026-10-30: {len(days)}. Roots: {len(tr.ROOTS)}. Daily history before 2020-11 "
         + (f"present: {len(hist['hist_dates'])} weekday rows from {hist['hist_dates'][0]} to {hist['hist_dates'][-1]} (`ohlcv-1d`, quote $0.00, used only as signal history)."
            if has_hist else "absent."), "",
         "## Days with a price per root and period (`days_and_flags.csv`)", ""]
    piv = counts.pivot(index="root", columns="period", values="with_price").reindex(tr.ROOTS)[list(tr.PERIOD_DATES)]
    wk = counts.groupby("period")["weekdays"].first()
    L += ["Weekdays per period: " + ", ".join(f"{p} {int(wk[p])}" for p in tr.PERIOD_DATES) + ".", "", tr.md(piv), ""]
    L += ["## Flags, all six years (`days_and_flags.csv`)", "",
          tr.md(counts.groupby("root")[tr.FLAGS].sum().reindex(tr.ROOTS)), "",
          "`roll`: the contract differs from the previous day's. `roll_prev_stale`: the new contract had no bar in 08:30-13:14 on the previous day and its last "
          "close of the preceding 24 hours was used. `roll_old`: the old contract's own overnight return was used. `roll_zero`: overnight return set to zero. "
          "`first`: first day of the series (overnight return from the daily history, or zero).", "",
          "`roll_other`: neither was available; the overnight return of another contract of the root with a price on both days was used.", "",
          "## Rolls per root and year (`rolls_per_year.csv`)", "", tr.md(rolls), ""]
    fb = [{"root": r, "date": str(dates[t].date()), "rule": n, "kept": bool(flags[t, i] & bit["kept"]), "overnight": round(float(arrays["ovn"][t, i]), 5)}
          for n in ("roll_prev_stale", "roll_old", "roll_other", "roll_zero") for i, r in enumerate(tr.ROOTS) for t in np.flatnonzero((flags[:, i] & bit[n]) > 0)]
    pd.DataFrame(fb).to_csv(OUT / "roll_fallbacks.csv", index=False)
    L += ["## Roll days on which the new contract had no 13:15 price on the previous day (`roll_fallbacks.csv`)", "",
          tr.md(pd.DataFrame(fb), index=False) if fb else "None.", ""]
    a = chk[chk.check == "max_abs_diff_session_vs_panel"]
    L += ["## Session return against the panel (kept days; `checks.csv`)", "",
          "Largest absolute difference between the session log return and the sum of the panel's 280 one-minute returns, per period (max over roots), "
          "and the number of root-days differing by more than 1e-9:", ""]
    for p, g in a.groupby("period", sort=False):
        w = g.loc[g.value.idxmax()]
        L.append(f"- {p}: {g.value.max():.3e} (root {w.root}); root-days above 1e-9: {int(g.extra.sum())}")
    b = chk[chk.check == "mean_sq_session_over_mean_realised_var"]
    L += ["", "## Squared session returns against the diagonal of the realised matrices", "",
          "Ratio of the mean squared session return to the mean realised variance, kept days; in brackets the t statistic of the mean difference "
          "(sampling error of squared returns). Rows are roots, columns period and series.", ""]
    t = b.assign(cell=[f"{v:.2f} ({e:+.1f})" for v, e in zip(b.value, b.extra)], col=b.period + "_" + b.series)
    L += [tr.md(t.pivot(index="root", columns="col", values="cell").reindex(tr.ROOTS)), ""]
    c = chk[chk.check == "c2c_over_session_variance"]
    L += ["## Close-to-close over session variance per root (kept days)", "",
          "Sum of squared daily returns over sum of squared session returns; in brackets over the sum of realised session variances.", ""]
    t = c.assign(cell=[f"{v:.2f} ({e:.2f})" for v, e in zip(c.value, c.extra)], col=c.period + "_" + c.series)
    L += [tr.md(t.pivot(index="root", columns="col", values="cell").reindex(tr.ROOTS)), ""]
    L += ["## Half-spread in return terms (`half_spread.csv`)", "",
          "Half of the median over kept days of (median quoted spread of the day in the session / 13:15 price), in basis points.", "",
          tr.md(hs.assign(bp=hs.half_spread * 1e4).pivot(index="root", columns="period", values="bp").reindex(tr.ROOTS)[list(tr.PERIODS)].round(3)), ""]
    (OUT / "PRICES.md").write_text("\n".join(L))
    (OUT / "run.json").write_text(json.dumps({"seconds": time.time() - t0, "daily_history": has_hist}, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
