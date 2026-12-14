"""Break dates with uncertainty (3a) and a sequential change detector fixed on the first period (3b).

Procedure and predictions: results/m_embedding/SUMMARY.md, section 13, written before the holdout was loaded.

  --stage=choose    first period only (v2_daily, v2_w70): bootstrap intervals of the three breaks; the detector's
                    window w and threshold h chosen by the written rule; writes detector_choice.json
  --stage=holdout   reads detector_choice.json (refuses to run without it); intervals of the breaks of
                    hold_daily / hold_w70; the frozen detector on hold_daily; content of every alarm
  --stage=tick      intervals on the tick-based series that exist, and the frozen detector on them

3a  The day-level tangent vectors (level and time of day removed, tangent space at the Frechet mean) are fitted
    by a step function with three breaks; the residuals are resampled in 20-day blocks and added to the fit; the
    breaks are re-estimated (500 replicates). Conditional on three breaks.
3b  G(t) = [mean d^2(R, W) - mean d^2 within R / 2 - mean d^2 within W / 2] / [mean d^2 within R / 2], W the
    last w days, R the up to 60 days before W (not earlier than the window of the last alarm; at least 20).
    Alarm when G(t) > h. AIRM distances of the daily matrices with the level removed. Uses days up to t only.

    py -m experiments.m13_breaks_online --stage=choose
    py -m experiments.m13_breaks_online --stage=holdout
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import m_common as mc
from experiments import m10_drift_or_breaks as m10
from spdcov import embed as em

STAGE = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--stage=")), "choose")
FIRST_BREAKS = ("2025-04-03", "2025-10-02", "2026-03-06")       # round 1 (m10), confirmed
WINDOWS = (5, 10, 20)
H_STEP = 0.02
BEFORE, AFTER = 5, 40
N_BOOT = 500
BLOCK = 20
N_BREAKS = 3
DAYS_PER_YEAR = 252
CONTENT_DAYS = 20


def _boot_job(w, idx, fit, resid):
    return [em.best_segmentation(fit + resid[i], N_BREAKS)[0] for i in idx]


def break_intervals(data: mc.Data) -> dict:
    """em.bootstrap_breaks with the replicates spread over the worker processes (same draws for a given seed)."""
    w = m10.day_tangent(data)
    dates = data.series.dates.astype("datetime64[D]")
    breaks, rss = em.best_segmentation(w, N_BREAKS)
    fit = em.step_fit(w, breaks)
    idx = em.block_bootstrap_days(len(w), BLOCK, N_BOOT, np.random.default_rng(mc.SEED))
    parts = Parallel(n_jobs=mc.N_JOBS)(delayed(_boot_job)(w, part, fit, w - fit) for part in np.array_split(idx, mc.N_JOBS))
    boot = np.array([b for p in parts for b in p])
    lo, hi = np.quantile(boot, 0.05, axis=0), np.quantile(boot, 0.95, axis=0)
    rss0 = float(((w - w.mean(0)) ** 2).sum())
    rows = []
    for i, b in enumerate(breaks):
        l, h = int(np.floor(lo[i])), int(np.ceil(hi[i]))
        rows.append({"config": data.name, "break": i + 1, "index": int(b), "date": str(dates[b]), "q05_index": l, "q95_index": h,
                     "q05_date": str(dates[l]), "q95_date": str(dates[min(h, len(dates) - 1)]), "days_below": int(b - l), "days_above": int(h - b),
                     "median_date": str(dates[int(np.median(boot[:, i]))]), "share_within_5_days": float((np.abs(boot[:, i] - b) <= 5).mean()),
                     "share_within_20_days": float((np.abs(boot[:, i] - b) <= 20).mean())})
    return {"rows": rows, "breaks": [int(b) for b in breaks], "r2": 1 - rss / rss0, "boot": boot}


def run_detector(d: np.ndarray, w: int, h: float, breaks, intervals=None) -> dict:
    alarms, stat = em.sequential_detector(d, w, h)
    sc = em.score_alarms(alarms, breaks, BEFORE, AFTER, intervals)
    return {"alarms": [int(a) for a in alarms], "stat": stat, **sc}


def _grid_job(d, w, hs, breaks):
    rows = []
    for h in hs:
        r = run_detector(d, w, float(h), breaks)
        dl = [v for v in r["delays"] if v is not None]
        rows.append({"w": w, "h": round(float(h), 2), "detected": r["detected"], "other_alarms": len(r["false_alarms"]), "n_alarms": len(r["alarms"]),
                     "mean_delay": float(np.mean(dl)) if dl else np.nan, "delays": json.dumps(r["delays"])})
    return rows


def choose(d: np.ndarray, breaks) -> tuple[dict, pd.DataFrame]:
    """The written rule: all breaks detected with at most one other alarm; then the smallest mean delay; ties to
    the larger h. If nothing qualifies: most breaks detected, then fewest other alarms (then delay, then larger h)."""
    top = max(float(np.nanmax(em.sequential_detector(d, w, np.inf)[1])) for w in WINDOWS)
    hs = np.round(np.arange(H_STEP, top + H_STEP, H_STEP), 2)
    jobs = [(w, part) for w in WINDOWS for part in np.array_split(hs, 3)]
    grid = pd.DataFrame([r for p in Parallel(n_jobs=mc.N_JOBS)(delayed(_grid_job)(d, w, part, breaks) for w, part in jobs) for r in p])
    ok = grid[(grid.detected == len(breaks)) & (grid.other_alarms <= 1)]
    if len(ok):
        best = ok.sort_values(["mean_delay", "h"], ascending=[True, False]).iloc[0]
        rule = "all breaks detected with at most one other alarm; smallest mean delay; ties to the larger h"
    else:
        best = grid.sort_values(["detected", "other_alarms", "mean_delay", "h"], ascending=[False, True, True, False]).iloc[0]
        rule = "no pair qualified: most breaks detected, then fewest other alarms"
    n_ok = {int(w): int((ok.w == w).sum()) for w in WINDOWS}
    h_ok = {int(w): [float(ok[ok.w == w].h.min()), float(ok[ok.w == w].h.max())] for w in WINDOWS if (ok.w == w).any()}
    return {"w": int(best.w), "h": float(best.h), "rule": rule, "qualifying_pairs_by_w": n_ok, "qualifying_h_range_by_w": h_ok,
            "grid_size": int(len(grid)), "h_max": float(hs[-1])}, grid


def alarm_content(data: mc.Data, alarms, w: int) -> list[dict]:
    """What changed at each alarm: descriptors of the raw daily matrices, 20 days before the first day of the alarm
    window against the 20 days from it; change in units of the descriptor's standard deviation over the period."""
    d = dict(data.desc)
    for key in [q for q in d if q.startswith("logvar_")]:
        d["rel_" + key] = d.pop(key) - d["mean_log_var"]
    names = [n for n in d if n.startswith(("rel_logvar_", "corr_")) or n in ("level", "avg_corr")]
    dates = data.series.dates.astype("datetime64[D]")
    rows = []
    for a in alarms:
        c = a - w + 1
        b0, b1 = max(0, c - CONTENT_DAYS), min(data.n_days, c + CONTENT_DAYS)
        ch = {n: (float(d[n][c:b1].mean() - d[n][b0:c].mean()), float((d[n][c:b1].mean() - d[n][b0:c].mean()) / d[n].std()),
                  float(d[n][b0:c].mean()), float(d[n][c:b1].mean())) for n in names}
        top = sorted((n for n in ch if n != "level"), key=lambda n: -abs(ch[n][1]))[:6]
        rows.append({"config": data.name, "alarm_date": str(dates[a]), "alarm_index": int(a), "window_start": str(dates[c]),
                     "level_change_sd": ch["level"][1],
                     "top_changes": "; ".join(f"{n} {ch[n][2]:+.2f} -> {ch[n][3]:+.2f} ({ch[n][1]:+.1f} sd)" for n in top)})
    return rows


def detector_figure(plt, panels: list[dict], w: int, h: float, path) -> None:
    fig, axes = plt.subplots(len(panels), 1, figsize=(9.5, 2.6 * len(panels)), squeeze=False)
    for ax, p in zip(axes[:, 0], panels):
        dd = p["dates"].astype(object)
        ax.plot(dd, p["stat"], color="tab:blue", lw=0.9)
        ax.axhline(h, color="tab:red", lw=0.7, ls=":")
        for i, b in enumerate(p["breaks"]):
            ax.axvline(dd[b], color="black", lw=0.8, ls="--")
            if p.get("intervals") is not None:
                lo, hi = p["intervals"][i]
                ax.axvspan(dd[int(lo)], dd[min(int(hi), len(dd) - 1)], color="black", alpha=0.08, lw=0)
        for a in p["alarms"]:
            ax.plot(dd[a], min(p["stat"][a], ax.get_ylim()[1]), "v", color="tab:red", ms=6)
        ax.set_ylabel("G(t)")
        ax.set_title(p["title"], fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def detector_block(data: mc.Data, w: int, h: float, breaks, intervals) -> dict:
    d = mc.distance(data, "unitdet", "airm")
    r = run_detector(d, w, h, breaks, intervals)
    dates = data.series.dates.astype("datetime64[D]")
    years = data.n_days / DAYS_PER_YEAR
    return {"config": data.name, "w": w, "h": h, "alarm_dates": [str(dates[a]) for a in r["alarms"]], "alarms": r["alarms"],
            "break_dates": [str(dates[b]) for b in breaks], "delays_days": r["delays"], "detected": r["detected"],
            "other_alarm_dates": [str(dates[a]) for a in r["false_alarms"]], "other_alarms_per_year": len(r["false_alarms"]) / years,
            "alarms_per_year": len(r["alarms"]) / years, "years": years, "stat": r["stat"], "content": alarm_content(data, r["alarms"], w)}


def stage_choose(out, plt) -> None:
    res, rows = {}, []
    for config in ("v2_daily", "v2_w70"):
        bi = break_intervals(mc.load(config))
        rows += bi["rows"]
        res[f"intervals_{config}"] = {"breaks": bi["breaks"], "r2": bi["r2"]}
        np.save(out / f"boot_breaks_{config}.npy", bi["boot"])
        print(pd.DataFrame(bi["rows"]).drop(columns=["config"]).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(out / "break_intervals_first_period.csv", index=False, float_format="%.4f")
    data = mc.load("v2_daily")
    dates = data.series.dates.astype("datetime64[D]")
    breaks = [int(np.searchsorted(dates, np.datetime64(b))) for b in FIRST_BREAKS]
    assert all(str(dates[b]) == f for b, f in zip(breaks, FIRST_BREAKS)), "a first-period break date is not a day of v2_daily"
    d = mc.distance(data, "unitdet", "airm")
    choice, grid = choose(d, breaks)
    grid.to_csv(out / "detector_grid_first_period.csv", index=False, float_format="%.4f")
    w, h = choice["w"], choice["h"]
    blk = detector_block(data, w, h, breaks, None)
    choice.update({"chosen_on": "v2_daily", "breaks": list(FIRST_BREAKS), "first_period": {k: v for k, v in blk.items() if k not in ("stat", "content")}})
    mc.save_json(out / "detector_choice.json", choice)
    pd.DataFrame(blk["content"]).to_csv(out / "alarms_first_period.csv", index=False)
    res["detector_first_period"] = {k: v for k, v in blk.items() if k != "stat"}
    np.save(out / "detector_stat_v2_daily.npy", blk["stat"])
    mc.save_json(out / "results_first_period.json", res)
    print("chosen:", {k: v for k, v in choice.items() if k != "first_period"})
    print("first period:", choice["first_period"])
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    print(pd.DataFrame(blk["content"]).to_string())
    # how the choice looks for each window length (the best qualifying h, or the best non-qualifying one)
    for wv in WINDOWS:
        g = grid[grid.w == wv]
        ok = g[(g.detected == 3) & (g.other_alarms <= 1)]
        print(f"w = {wv}: qualifying h {len(ok)} of {len(g)};", ok.sort_values(["mean_delay", "h"], ascending=[True, False]).head(3).to_dict("records") if len(ok)
              else g.sort_values(["detected", "other_alarms", "mean_delay"], ascending=[False, True, True]).head(2).to_dict("records"))


def stage_holdout(out, plt) -> None:
    path = out / "detector_choice.json"
    if not path.exists():
        raise SystemExit("detector_choice.json is missing: run --stage=choose first (the detector is fixed on the first period)")
    choice = json.loads(path.read_text())
    w, h = int(choice["w"]), float(choice["h"])
    res, rows, panels = {"detector": {"w": w, "h": h}}, [], []
    iv = {}
    for config in ("hold_daily", "hold_w70"):
        bi = break_intervals(mc.load(config))
        rows += bi["rows"]
        iv[config] = bi
        res[f"intervals_{config}"] = {"breaks": bi["breaks"], "r2": bi["r2"]}
        np.save(out / f"boot_breaks_{config}.npy", bi["boot"])
        print(pd.DataFrame(bi["rows"]).drop(columns=["config"]).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(out / "break_intervals_holdout.csv", index=False, float_format="%.4f")
    data = mc.load("hold_daily")
    intervals = [(r["q05_index"], r["q95_index"]) for r in iv["hold_daily"]["rows"]]
    blk = detector_block(data, w, h, iv["hold_daily"]["breaks"], intervals)
    strict = em.score_alarms(blk["alarms"], iv["hold_daily"]["breaks"], BEFORE, AFTER, None)      # without the interval clause
    blk["delays_days_window_rule_only"] = strict["delays"]
    pd.DataFrame(blk["content"]).to_csv(out / "alarms_holdout.csv", index=False)
    res["detector_holdout"] = {k: v for k, v in blk.items() if k != "stat"}
    np.save(out / "detector_stat_hold_daily.npy", blk["stat"])
    mc.save_json(out / "results_holdout.json", res)
    print("holdout:", {k: v for k, v in blk.items() if k not in ("stat", "content")})
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    print(pd.DataFrame(blk["content"]).to_string())
    first = mc.load("v2_daily")
    fd = first.series.dates.astype("datetime64[D]")
    fb = [int(np.searchsorted(fd, np.datetime64(b))) for b in FIRST_BREAKS]
    fi = pd.read_csv(out / "break_intervals_first_period.csv")
    fi = fi[fi.config == "v2_daily"]
    panels = [{"dates": data.series.dates.astype("datetime64[D]"), "stat": blk["stat"], "breaks": iv["hold_daily"]["breaks"], "intervals": intervals,
               "alarms": blk["alarms"], "title": f"Holdout (hold_daily): detector fixed on the first period (w = {w} days, h = {h:.2f}). Dashed: least-squares breaks "
                                                  "with 90% bootstrap intervals; triangles: alarms"},
              {"dates": fd, "stat": np.load(out / "detector_stat_v2_daily.npy"), "breaks": fb, "intervals": list(zip(fi.q05_index, fi.q95_index)),
               "alarms": choice["first_period"]["alarms"], "title": "First period (v2_daily), on which w and h were chosen"}]
    detector_figure(plt, panels, w, h, out / "detector.png")


def stage_tick(out, plt) -> None:
    choice = json.loads((out / "detector_choice.json").read_text())
    w, h = int(choice["w"]), float(choice["h"])
    res, rows = {}, []
    for config in ("tick_daily", "tick_w70", "hold_tick_daily", "hold_tick_w70"):
        if not (mc.ROOT / "data" / "cov" / f"{config}.npz").exists():
            print(config, "does not exist", flush=True)
            continue
        data = mc.load(config)
        bi = break_intervals(data)
        rows += bi["rows"]
        res[f"intervals_{config}"] = {"breaks": bi["breaks"], "r2": bi["r2"]}
        print(pd.DataFrame(bi["rows"]).to_string(), flush=True)
        if data.per_day == 1:
            blk = detector_block(data, w, h, bi["breaks"], [(r["q05_index"], r["q95_index"]) for r in bi["rows"]])
            res[f"detector_{config}"] = {k: v for k, v in blk.items() if k != "stat"}
            print(config, {k: v for k, v in blk.items() if k not in ("stat", "content")}, flush=True)
    pd.DataFrame(rows).to_csv(out / "break_intervals_tick.csv", index=False, float_format="%.4f")
    mc.save_json(out / "results_tick.json", res)


def main() -> None:
    out = mc.out_dir("m13_breaks_online")
    plt = mc.setup_matplotlib()
    {"choose": stage_choose, "holdout": stage_holdout, "tick": stage_tick}[STAGE](out, plt)


if __name__ == "__main__":
    main()
