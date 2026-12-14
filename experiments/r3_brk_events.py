"""r3_brk_events: sustained surprises of a causal reference forecast, without hindsight (A5, part 1).

    py -m experiments.r3_brk_events [--configs <dev names>] [--jobs 6] [--reps 3000]

For every development series and every reference forecast

    fin_riem_ar_xs, base_ewma   the stored forecasts (test rows only: 2025-08-27 on)
    own_ewma                    a Euclidean exponentially weighted mean of the earlier matrices with a half-life of
                                10 days, computed here over the whole series (no parameter chosen from data). It
                                exists from day 20 on and is the only reference that covers 2025-04-03.

the surprise of every window is split in level, variance and correlation parts (spdcov.breaks.surprise_parts) and
standardised in two ways:

    P (pivotal)  z = (x - mean) / sd of the same statistic simulated for a Wishart measurement of the forecast
                 itself with the effective number of returns of the series (matched to the half-sample matrices of
                 the first 200 days), recomputed at the first row of every 20-day block
    R (running)  z = normal score of x within the values of the same time of day over the 60 days before (at
                 least 20): spdcov.breaks.running_rank_z. Under no change z is standard normal by construction.
    S (scale)    z = (x - median) / (half the 16%-84% range) of the same trailing values; used only to show how
                 heavy the tails are and for the 3-of-5 comparison

Four streams: level up (z), level down (-z), variances, correlations. An event of a stream is an alarm of the
one-sided CUSUM g_t = max(0, g_{t-1} + z_t - k), k = 0.5, with the threshold h set so that independent standard
normal z give one false alarm per 1000 trading days per stream (experiments.r3_brk_common.EVENT, event_h; the
pivotal z is capped at 2.5). Alarms whose onsets are fewer than 5 trading days apart are one event (the first).
The onset of an event is the first window of the CUSUM run that led to the alarm. A second definition for
comparison only: at least 3 of the last 5 windows beyond the 99% point (pivotal: of the simulated distribution;
running: scale z > 2.326).

History of the definition (no loss was looked at in between): the first version used the scale z capped at 2.5
with h = 5 for every series. Its z is far from normal (5% to 10% of the windows above 2.326), so the CUSUM fired
every few days on the intraday series. The normal score and a false-alarm rate per calendar time replaced it.

No loss of any forecasting model is read here. Outputs in results/r3_breaks/events/: <config>.npz (statistics and
z per row), <config>.json (effective m, null summaries, exceedance rates, events), events.csv, EVENTS.md.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments import r3_brk_common as C
from spdcov import breaks as bk
from spdcov import robust as rb

OUT = C.OUT / "events"
REFS = C.EVENT_REFS + ("own_ewma",)
STREAMS = ("level_up", "level_down", "var", "corr")
OWN_HL_DAYS, OWN_BURN_DAYS = 10.0, 20
BLOCK_DAYS = 20
Z99 = 2.326


def own_ewma(cov: np.ndarray, half_life: float) -> np.ndarray:
    """F[t] = exponentially weighted mean of cov[:t] (weights 0.5^((t - 1 - u) / half_life)); F[0] = NaN."""
    lam = 0.5 ** (1.0 / half_life)
    f = np.full_like(cov, np.nan)
    acc, w = np.zeros_like(cov[0]), 0.0
    for t in range(1, len(cov)):
        acc = lam * acc + cov[t - 1]
        w = lam * w + 1.0
        f[t] = acc / w
    return f


def effective_returns(data: C.Data) -> dict:
    from experiments.a1_common import halves
    a, b, ok = halves(data.name, data.series)
    first = (data.day < 200) & ok
    d2 = (rb.whitened_logeig(a[first], b[first]) ** 2).sum(-1)
    med = float(np.median(d2))
    return {"d2_halves_median": med, "m_first_order": float(rb.effective_m(med, data.n)),
            "m_matched": bk.match_m(med, data.n, data.shrink, seed=C.SEED), "rows_used": int(first.sum())}


def reference(data: C.Data, ref: str) -> np.ndarray:
    """(T, n, n) forecast, NaN where the reference has none."""
    f = np.full_like(data.cov, np.nan)
    if ref == "own_ewma":
        g = own_ewma(data.cov, OWN_HL_DAYS * data.per_day)
        keep = data.day >= OWN_BURN_DAYS
        f[keep] = g[keep]
        return f
    ft = C.load_forecast(data.name, ref, data.idx)
    if ft is None:
        raise SystemExit(f"{data.name}: no stored forecast {ref}")
    f[data.idx] = ft
    return f


def standardise(data: C.Data, f: np.ndarray, m: int, reps: int) -> tuple[dict, dict, list]:
    """Raw parts, z (pivotal and running) per stream and the null summaries per block."""
    T = data.T
    have = np.isfinite(f[:, 0, 0])
    rows = np.flatnonzero(have)
    parts = {k: np.full(T, np.nan) for k in ("level", "var", "corr", "vlevel", "shape")}
    p = bk.surprise_parts(f[rows], data.cov[rows])
    for k in parts:
        parts[k][rows] = p[k]
    zP = {k: np.full(T, np.nan) for k in bk.PARTS}
    exP = {k: np.zeros(T, bool) for k in bk.PARTS}
    nulls = []
    block = data.day // BLOCK_DAYS
    for b in np.unique(block[rows]):
        r = rows[block[rows] == b]
        nl = bk.null_parts(f[r[0]], m, data.shrink, reps=reps, seed=C.SEED + int(b))
        rec = {"block": int(b), "first_row": int(r[0]), "date": str(data.dates[r[0]])}
        for k in bk.PARTS:
            mu, sd = float(nl[k].mean()), float(nl[k].std())
            zP[k][r] = (parts[k][r] - mu) / sd
            if k == "level":
                lo, hi = np.quantile(nl[k], [0.005, 0.995])
                exP[k][r] = (parts[k][r] < lo) | (parts[k][r] > hi)
                rec[k] = {"mean": mu, "sd": sd, "q005": float(lo), "q995": float(hi)}
            else:
                q99 = float(np.quantile(nl[k], 0.99))
                exP[k][r] = parts[k][r] > q99
                rec[k] = {"mean": mu, "sd": sd, "q99": q99}
        nulls.append(rec)
    zR, zS = {}, {}
    for k in bk.PARTS:
        med, sc = bk.running_baseline(parts[k], data.slot, C.EVENT["win_days"], C.EVENT["min_days"])
        zS[k] = (parts[k] - med) / np.maximum(sc, 1e-12)
        zR[k] = bk.running_rank_z(parts[k], data.slot, C.EVENT["win_days"], C.EVENT["min_days"])
    four = lambda d: {"level_up": d["level"], "level_down": -d["level"], "var": d["var"], "corr": d["corr"]}  # noqa: E731
    z = {"P": four(zP), "R": four(zR), "S": four(zS)}
    ex = {"P": {"level_up": exP["level"] & (zP["level"] > 0), "level_down": exP["level"] & (zP["level"] < 0), "var": exP["var"], "corr": exP["corr"]},
          "R": {s: np.nan_to_num(z["S"][s], nan=-np.inf) > Z99 for s in STREAMS}}
    return parts, {"z": z, "exceed": ex}, nulls


def find_events(data: C.Data, z: np.ndarray, zcap: float = np.inf) -> list[dict]:
    e = C.EVENT
    c = bk.cusum(z, e["k"], C.event_h(data.per_day), zcap)
    on, al = bk.merge_onsets(c["onsets"], c["alarms"], e["merge_days"] * data.per_day)
    return [(int(o), int(a)) for o, a in zip(on, al)]


def find_kofm(exceed: np.ndarray, per_day: int) -> list[tuple[int, int]]:
    al = bk.k_of_m(exceed, 3, 5)
    on = np.array([a - 4 + int(np.argmax(exceed[max(a - 4, 0): a + 1])) if a >= 4 else int(np.argmax(exceed[: a + 1])) for a in al], int)
    if len(al) == 0:
        return []
    on, al = bk.merge_onsets(on, al, C.EVENT["merge_days"] * per_day)
    return [(int(o), int(a)) for o, a in zip(on, al)]


def describe(data: C.Data, stream: str, onset: int, alarm: int) -> dict:
    p0 = int(data.idx[0])
    return {"type": stream, "row": onset, "onset": onset - p0, "alarm_row": alarm, "alarm": alarm - p0,
            "onset_date": str(data.dates[onset]), "onset_slot": int(data.slot[onset]), "onset_day": int(data.day[onset]),
            "alarm_date": str(data.dates[alarm]), "alarm_slot": int(data.slot[alarm]), "delay_windows": alarm - onset,
            "delay_minutes": float((alarm - onset + 1) * data.window), "in_test": bool(onset >= p0)}


def run_config(config: str, reps: int) -> dict:
    t0 = time.time()
    data = C.Data(config)
    eff = effective_returns(data)
    m = max(int(round(eff["m_matched"])), data.n + 2 if not data.shrink else 4)
    arrays, out = {}, {"config": config, "n": data.n, "per_day": data.per_day, "window_minutes": data.window, "shrink": data.shrink,
                       "effective_returns": eff, "m_used": m, "event": {**C.EVENT, "h": C.event_h(data.per_day)}, "refs": {}, "events": {}}
    test = np.zeros(data.T, bool)
    test[data.idx] = True
    for ref in REFS:
        f = reference(data, ref)
        parts, st, nulls = standardise(data, f, m, reps)
        have = np.isfinite(parts["level"])
        scored = have & test                                  # exceedance rates are quoted on the test rows
        info = {"rows": int(have.sum()), "first_date": str(data.dates[np.flatnonzero(have)[0]]), "nulls": nulls, "exceed_share_test": {},
                "median_over_null_mean_test": {}, "z_quantiles_test": {}}
        for k in bk.PARTS:
            arrays[f"{ref}|{k}"] = parts[k]
            mu = np.mean([nl[k]["mean"] for nl in nulls])
            info["median_over_null_mean_test"][k] = float(np.nanmedian(parts[k][scored]) / mu) if k != "level" else float(np.nanmedian(parts[k][scored]) - mu)
        info["level_sd_over_null_sd_test"] = float(np.nanstd(parts["level"][scored]) / np.mean([nl["level"]["sd"] for nl in nulls]))
        out["events"][ref] = {}
        for cal in ("P", "R"):
            ok = scored & np.isfinite(st["z"][cal]["corr"])
            info["exceed_share_test"][cal] = {s: float(st["exceed"][cal][s][ok].mean()) for s in STREAMS}
            info["z_quantiles_test"][cal] = {s: [float(q) for q in np.nanquantile(st["z"][cal][s][ok], [0.5, 0.9, 0.99])] for s in STREAMS}
            info.setdefault("rows_with_z_test", {})[cal] = int(ok.sum())
            evs, alt = [], []
            for s in STREAMS:
                arrays[f"{ref}|z{cal}_{s}"] = st["z"][cal][s]
                evs += [describe(data, s, o, a) for o, a in find_events(data, st["z"][cal][s], C.EVENT["pivotal_zcap"] if cal == "P" else np.inf)]
                alt += [describe(data, s, o, a) for o, a in find_kofm(st["exceed"][cal][s], data.per_day)]
            out["events"][ref][cal] = sorted(evs, key=lambda e: e["row"])
            out["events"][ref][cal + "_kofm"] = sorted(alt, key=lambda e: e["row"])
        out["refs"][ref] = info
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{config}.npz", **arrays)
    out["seconds"] = round(time.time() - t0, 1)
    C.write_json(C.events_path(config), out)
    print(f"{config}: m {m} ({eff['m_first_order']:.0f} first order), {out['seconds']}s  " + "  ".join(
        f"{ref} P {len(out['events'][ref]['P'])} R {len(out['events'][ref]['R'])}" for ref in REFS), flush=True)
    return out


# ---------------------------------------------------------------------------------------------- tables

def near_known(data_days: np.ndarray, onsets_day: np.ndarray, d0: int, lo: int = -2, hi: int = 5):
    """Signed distance in trading days from the break day d0 to the nearest onset, and whether one lies in [lo, hi]."""
    if len(onsets_day) == 0:
        return None, False
    d = onsets_day - d0
    j = int(np.argmin(np.abs(d)))
    return int(d[j]), bool(((d >= lo) & (d <= hi)).any())


def write_tables(res: list[dict]) -> None:
    rows = []
    for r in res:
        for ref in REFS:
            for cal, evs in r["events"][ref].items():
                for e in evs:
                    rows.append({"config": r["config"], "ref": ref, "calibration": cal, **e})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "events.csv", index=False)
    L = ["# Events without hindsight (A5, part 1)", "",
         "Written by experiments/r3_brk_events.py. Definitions: the module docstring. No model loss was read to produce this file.", "",
         "## 1. Effective number of returns per window", "",
         "| series | n | window (min) | shrink | median d2 of the half-sample matrices | m, first-order formula | m, matched by simulation (used) |", "|---|---|---|---|---|---|---|"]
    for r in res:
        e = r["effective_returns"]
        L.append(f"| {r['config']} | {r['n']} | {r['window_minutes']:g} | {r['shrink']:g} | {e['d2_halves_median']:.2f} | {e['m_first_order']:.0f} | {r['m_used']} |")
    L += ["", "## 2. Is the pivotal no-change distribution a description of the surprises?", "",
          "Share of the test windows beyond the 99% point of the simulated no-change distribution (1% expected if the forecast were the "
          "true covariance and the measurement noise Wishart with the effective m). `level sd ratio`: standard deviation of the level "
          "surprise over that of the simulation. `var`, `corr` ratio: median of the statistic over its simulated mean.", "",
          "| series | reference | level up | level down | variances | correlations | level sd ratio | var ratio | corr ratio |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        for ref in REFS:
            i = r["refs"][ref]
            x = i["exceed_share_test"]["P"]
            L.append(f"| {r['config']} | {ref} | {100 * x['level_up']:.1f}% | {100 * x['level_down']:.1f}% | {100 * x['var']:.1f}% | {100 * x['corr']:.1f}% | "
                     f"{i['level_sd_over_null_sd_test']:.1f} | {i['median_over_null_mean_test']['var']:.2f} | {i['median_over_null_mean_test']['corr']:.2f} |")
    L += ["", "Share of the test windows with the scale z (median and 16%-84% range of the 60 days before) above 2.326 (1% for a normal statistic):", "",
          "| series | reference | level up | level down | variances | correlations |", "|---|---|---|---|---|---|"]
    for r in res:
        for ref in REFS:
            x = r["refs"][ref]["exceed_share_test"]["R"]
            L.append(f"| {r['config']} | {ref} | {100 * x['level_up']:.1f}% | {100 * x['level_down']:.1f}% | {100 * x['var']:.1f}% | {100 * x['corr']:.1f}% |")
    L += ["", "## 3. Number of events in the test span (2025-08-27 to 2026-10-30, 294 days)", "",
          "CUSUM definition (P pivotal, R running) and the 3-of-5 definition (`_kofm`), by stream. Events with an onset in the test rows.", ""]
    for ref in REFS:
        L += [f"### reference {ref}", "", "| series | " + " | ".join(f"{cal} {s}" for cal in ("P", "R", "P_kofm", "R_kofm") for s in ("lev+", "lev-", "var", "corr")) + " |",
              "|---|" + "---|" * 16]
        for r in res:
            cells = []
            for cal in ("P", "R", "P_kofm", "R_kofm"):
                evs = [e for e in r["events"][ref][cal] if e["in_test"]]
                cells += [str(sum(e["type"] == s for e in evs)) for s in STREAMS]
            L.append(f"| {r['config']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## 4. The known break dates", "",
          "For each known break (least-squares dates of the regimes section, found with hindsight), per stream: the number of series "
          "with an event onset between 2 trading days before and 5 after the date / series in which the reference covers the date, and "
          "in brackets the number expected by chance (for each series, the share of its covered days that lie in such a window around "
          "one of its onsets, summed over the series). CUSUM events.", ""]
    for ref in REFS:
        for cal in ("P", "R"):
            L += [f"### reference {ref}, calibration {cal}", "", "| break | level up | level down | variances | correlations | any |", "|---|---|---|---|---|---|"]
            for b in C.KNOWN_BREAKS:
                cells = []
                for s in STREAMS + ("any",):
                    hit, cov_n, exp = 0, 0, 0.0
                    for r in res:
                        dd = np.array([e["onset_day"] for e in r["events"][ref][cal] if s == "any" or e["type"] == s], int)
                        d0 = r["_day_index"][b]
                        first_day = r["_first_day"][ref] + (C.EVENT["min_days"] if cal == "R" else 0)
                        if d0 < first_day or d0 >= r["_n_days"]:
                            continue
                        cov_n += 1
                        hit += near_known(None, dd, d0)[1]
                        days = np.arange(first_day, r["_n_days"])
                        near = np.zeros(len(days), bool)
                        for o in dd:
                            near |= (o - days >= -2) & (o - days <= 5)
                        exp += near.mean()
                    cells.append(f"{hit}/{cov_n} ({exp:.1f})" if cov_n else "not covered")
                L.append(f"| {b} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["## 5. Dates on which several series have an onset", "",
          "Trading days d with at least 4 of the 11 series having a CUSUM onset of the stream on d - 1, d or d + 1 (local maxima of "
          "the count, at least 3 days apart).", ""]
    for ref in REFS:
        for cal in ("P", "R"):
            L += [f"### reference {ref}, calibration {cal}", "", "| stream | dates (series count) |", "|---|---|"]
            for s in STREAMS + ("any",):
                n_days = res[0]["_n_days"]
                cnt = np.zeros(n_days, int)
                for r in res:
                    dd = {e["onset_day"] for e in r["events"][ref][cal] if s == "any" or e["type"] == s}
                    mark = np.zeros(n_days, bool)
                    for o in dd:
                        mark[max(o - 1, 0): o + 2] = True
                    cnt += mark
                picks = []
                for d in np.argsort(-cnt, kind="stable"):
                    if cnt[d] < 4:
                        break
                    if all(abs(d - q) >= 3 for q in picks):
                        picks.append(int(d))
                dates = res[0]["_day_dates"]
                L.append(f"| {s} | " + ", ".join(f"{dates[d]} ({cnt[d]})" for d in sorted(picks)) + " |")
            L.append("")
    (OUT / "EVENTS.md").write_text("\n".join(L) + "\n")


def attach_calendar(r: dict) -> dict:
    data = C.Data(r["config"])
    r["_day_index"] = {b: data.day_index(b) for b in C.KNOWN_BREAKS}
    r["_n_days"] = len(data.day_dates)
    r["_day_dates"] = [str(d) for d in data.day_dates]
    r["_first_day"] = {ref: (OWN_BURN_DAYS if ref == "own_ewma" else int(data.day[data.idx[0]])) for ref in REFS}
    return r


def main() -> None:
    import json

    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=C.DEV)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--reps", type=int, default=3000)
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    for c in args.configs:
        C.check_name(c)
    if not args.tables_only:
        Parallel(n_jobs=min(args.jobs, 6))(delayed(run_config)(c, args.reps) for c in sorted(args.configs, key=lambda c: -C.DEV.index(c)))
    res = [attach_calendar(json.loads(C.events_path(c).read_text())) for c in C.DEV if C.events_path(c).exists()]
    write_tables(res)
    print(f"wrote {OUT / 'EVENTS.md'}")


if __name__ == "__main__":
    main()
