"""Round two of the classical baselines: robust time-of-day centres and the Stein scale factor.

    py -m experiments.f0_centres [--configs daily half w70 six35] [--jobs 8]     # run and report
    py -m experiments.f0_centres --report                                         # tables from the saved numbers

Development configurations only (the default list; `v2_*` is allowed, `tick_*` and `hold_*` are refused: nothing
is chosen on them). For each configuration every variant of the grid

    model   ewma (validated decay), har_q (Stein-fitted HAR), har_ls (least-squares HAR), bekk (realized scalar BEKK),
            dcc (DCC-GARCH on one-minute returns with the daily component)
    centre  none; per-asset factors with the arithmetic mean, the geometric mean, the median, the mean capped at the
            95% or 99% quantile; full-matrix maps with arithmetic slot means ("matrix") or geometric volatilities times
            mean correlations ("geocorr"); for dcc the centre of its time-of-day profile (arith, geo, median, wins99)
    scale   none; static (training mean of tr(F^-1 S)/n); online (exponentially weighted mean, half-life validated)

is run on the standard folds with `spdcov.base_models.run_core` (validation block: the last 60 training days) and
scored on the test indices under Stein and Frobenius loss. Written to results/f0_baselines/centres/<config>/:

    scores.csv     mean losses of every variant, tr(F^-1 S)/n on test, ratio to the validated `ewma`
    pairs.csv      comparisons with Diebold-Mariano statistics and block-bootstrap intervals: every variant against
                   `fin_riem_ar_xs` (if its forecast file exists), every centre against the arithmetic centre of the same
                   model and scale, every scale factor against none for the same model and centre
    per_obs.npz    Stein and Frobenius loss of every variant on every test window
    meta.json      per-fold choices (decays, coefficients, half-lives, scale factors)
    check.json     largest relative difference between the variants that repeat a round-one model and its saved forecast

and results/f0_baselines/centres/TABLES.md (all configurations). Deterministic; no random numbers except the
bootstrap (seed 0).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import base_models as bm
from spdcov import evaluate as ev
from spdcov.data import forecast_path, panel_for, standard_folds, standard_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f0_baselines" / "centres"
CACHE = ROOT / "results" / "f0_baselines" / "cache"
DEV = ("daily", "half", "w70", "six35")
TARGET = "fin_riem_ar_xs"
DCC_PROFILES = ("arith", "geo", "median", "wins99")
N_BOOT, SEED = 2000, 0
ROUND_ONE = {"ewma|none|none": "ewma", "ewma|arith|none": "ewma_slot", "ewma|matrix|none": "ewma_slotm", "har_q|none|none": "har_q",
             "har_q|arith|none": "har_slot_q", "har_q|matrix|none": "har_slotm_q", "har_ls|none|none": "har", "har_ls|arith|none": "har_slot",
             "bekk|none|none": "realized_bekk", "bekk|arith|none": "realized_bekk_slot", "dcc|arith|none": "dcc_mc_1m"}


def make_core(model: str, centre: str):
    c = None if centre == "none" else centre
    if model == "ewma":
        return bm.EwmaCore(c)
    if model == "har_q":
        return bm.HarCore(c, "qlike")
    if model == "har_ls":
        return bm.HarCore(c, "ls")
    if model == "bekk":
        return bm.BekkCore(c)
    if model == "dcc":
        return bm.DccCore(1, True, centre)
    raise ValueError(model)


def grid(per_day: int) -> list[tuple[str, str, str]]:
    out = []
    for sc in bm.SCALES:
        for m in ("ewma", "har_q", "har_ls", "bekk"):
            out.append((m, "none", sc))
            if per_day > 1:
                out += [(m, c, sc) for c in bm.CENTRES + bm.MATRIX_CENTRES]
        out += [("dcc", p, sc) for p in DCC_PROFILES]
    return out


def _ctx(config: str, n_jobs: int = 1) -> bm.Ctx:
    series = standard_series(config)
    return bm.Ctx(series, panel_for(config), standard_folds(series), n_jobs=n_jobs, cache_dir=CACHE)


def _one(config: str, key: tuple[str, str, str]):
    ctx = _ctx(config)
    t0 = time.time()
    f, meta = bm.run_core(ctx, make_core(key[0], key[1]), key[2])
    idx = ev.test_index(ctx.folds)
    f = bm.check_spd(f, idx, "|".join(key))
    meta["seconds"] = round(time.time() - t0, 1)
    return key, f[idx], meta


def _fit(config: str, task: tuple):
    ctx = _ctx(config)
    k, mc, d, profile = task
    bm._dcc_fit_cached(ctx.panel.ret, ctx.series.roots, k, mc, d, ctx.dcc_method, ctx.cache_dir, profile)
    return task


def compare(a: np.ndarray, b: np.ndarray, block: int) -> dict:
    dm = ev.diebold_mariano(a, b)
    boot = ev.block_bootstrap_mean_diff(a, b, block=block, n_boot=N_BOOT, seed=SEED)
    return {"rel_diff": float(dm["mean_diff"] / b.mean()), "dm_stat": float(dm["stat"]), "dm_p": float(dm["p"]),
            "ci95_lo": float(boot["ci95"][0] / b.mean()), "ci95_hi": float(boot["ci95"][1] / b.mean())}


def run_config(config: str, n_jobs: int) -> None:
    from joblib import Parallel, delayed
    t0 = time.time()
    ctx = _ctx(config)
    idx = ev.test_index(ctx.folds)
    c = ctx.cov[idx]
    keys = grid(ctx.per_day)
    tasks = sorted({t for m, cen, sc in keys if m == "dcc" for t in make_core(m, cen).tasks(ctx, sc)})
    Parallel(n_jobs=n_jobs)(delayed(_fit)(config, t) for t in tasks)
    print(f"{config}: {len(tasks)} DCC fits ready ({time.time() - t0:.0f}s); {len(keys)} variants", flush=True)
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(config, k) for k in keys)
    out = OUT / config
    out.mkdir(parents=True, exist_ok=True)
    fc = {"|".join(k): f for k, f, _ in res}
    meta = {"|".join(k): m for k, _, m in res}
    po = {name: {"qlike": ev.loss_qlike(f, c), "frobenius": ev.loss_frobenius(f, c)} for name, f in fc.items()}
    block = max(10, 5 * ctx.per_day)

    # the variants that repeat a round-one model must reproduce its saved forecast
    check = {}
    for name, old in ROUND_ONE.items():
        p = forecast_path(config, old)
        if name in fc and p.exists():
            f_old = np.load(p)["F"][idx]
            check[name] = {"round_one": old, "max_rel_diff": float((np.abs(fc[name] - f_old).max((1, 2)) / np.abs(f_old).max((1, 2))).max())}
    (out / "check.json").write_text(json.dumps(check, indent=1))

    target = None
    p = forecast_path(config, TARGET)
    if p.exists():
        ft = np.load(p)["F"][idx]
        target = {"qlike": ev.loss_qlike(ft, c), "frobenius": ev.loss_frobenius(ft, c)}

    rows, pairs = [], []
    base = po["ewma|none|none"]
    for name, f in fc.items():
        m, cen, sc = name.split("|")
        rho = bm.stein_ratio(f, c)
        row = {"config": config, "variant": name, "model": m, "centre": cen, "scale": sc, "n_test": len(idx),
               "qlike": float(po[name]["qlike"].mean()), "frobenius": float(po[name]["frobenius"].mean()),
               "airm": float(ev.loss_airm(f, c).mean()), "logeuclid": float(ev.loss_logeuclid(f, c).mean()),
               "rho_test_mean": float(rho.mean()), "rho_test_median": float(np.median(rho)),
               "qlike_vs_ewma": float(po[name]["qlike"].mean() / base["qlike"].mean()),
               "frobenius_vs_ewma": float(po[name]["frobenius"].mean() / base["frobenius"].mean()),
               "seconds": meta[name]["seconds"]}
        if target is not None:
            row["qlike_vs_target"] = float(po[name]["qlike"].mean() / target["qlike"].mean())
            row["frobenius_vs_target"] = float(po[name]["frobenius"].mean() / target["frobenius"].mean())
        rows.append(row)
        refs = []
        if target is not None:
            refs.append(("target", TARGET, target))
        ref_centre = "arith" if cen not in ("none", "arith") else None
        if ref_centre and f"{m}|{ref_centre}|{sc}" in po:
            refs.append(("centre", f"{m}|{ref_centre}|{sc}", po[f"{m}|{ref_centre}|{sc}"]))
        if cen in bm.MATRIX_CENTRES + bm.CENTRES and f"{m}|none|{sc}" in po and m != "dcc":
            refs.append(("slot", f"{m}|none|{sc}", po[f"{m}|none|{sc}"]))
        if sc != "none":
            refs.append(("scale", f"{m}|{cen}|none", po[f"{m}|{cen}|none"]))
        if sc == "online":
            refs.append(("online_vs_static", f"{m}|{cen}|static", po[f"{m}|{cen}|static"]))
        for kind, ref_name, ref in refs:
            for loss in ("qlike", "frobenius"):
                pairs.append({"config": config, "variant": name, "model": m, "centre": cen, "scale": sc, "kind": kind,
                              "reference": ref_name, "loss": loss, **compare(po[name][loss], ref[loss], block)})
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "pairs.csv", index=False)
    np.savez_compressed(out / "per_obs.npz", idx=idx, **{f"{n}::{k}": v for n, d in po.items() for k, v in d.items()})
    (out / "meta.json").write_text(json.dumps({"config": config, "series": ctx.series.name, "n_test": int(len(idx)), "n_folds": len(ctx.folds),
                                               "val_days": ctx.val_days, "half_lives": list(bm.HALF_LIVES), "bootstrap_block": block,
                                               "n_boot": N_BOOT, "seed": SEED, "target_present": target is not None,
                                               "variants": meta}, indent=1, default=str))
    worst = max((v["max_rel_diff"] for v in check.values()), default=float("nan"))
    print(f"{config}: {len(keys)} variants in {time.time() - t0:.0f}s; round-one models reproduced to {worst:.1e}", flush=True)


# ---------------------------------------------------------------- report

def _pct(x: float) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}%"


def _cell(r) -> str:
    return f"{_pct(r.rel_diff)} ({r.dm_stat:+.1f})"


def report(configs: list[str]) -> None:
    sc = pd.concat([pd.read_csv(OUT / c / "scores.csv") for c in configs if (OUT / c / "scores.csv").exists()])
    pr = pd.concat([pd.read_csv(OUT / c / "pairs.csv") for c in configs if (OUT / c / "pairs.csv").exists()])
    configs = [c for c in configs if c in set(sc.config)]
    intraday = [c for c in configs if ((sc.config == c) & (sc.model == "ewma") & (sc.centre == "geo")).any()]
    L = [f"Written by experiments/f0_centres.py on {time.strftime('%Y-%m-%d %H:%M')} UTC. Cells `x% (t)`: relative difference of mean "
         "test loss and the Diebold-Mariano statistic (negative: the row's variant is better). Variants per configuration: "
         + ", ".join(f"{c} {int((sc.config == c).sum())}" for c in configs) + ".", ""]

    def wide(df, value=_cell):
        return {(r.variant, r.config): value(r) for r in df.itertuples()}

    centres = [c for c in ("none",) + bm.CENTRES + bm.MATRIX_CENTRES]
    for loss, title in (("qlike", "Stein loss"), ("frobenius", "Frobenius loss")):
        L += [f"## {title}: mean test loss as a ratio to the validated `ewma` (no scale factor)", "",
              "| model | centre | " + " | ".join(configs) + " |", "|---|---|" + "---|" * len(configs)]
        for m in ("ewma", "har_q", "har_ls", "bekk", "dcc"):
            for cen in (centres if m != "dcc" else DCC_PROFILES):
                d = sc[(sc.model == m) & (sc.centre == cen) & (sc.scale == "none")].set_index("config")
                if d.empty:
                    continue
                L.append(f"| {m} | {cen} | " + " | ".join(f"{d.loc[c, loss + '_vs_ewma']:.3f}" if c in d.index else "" for c in configs) + " |")
        L.append("")

        L += [f"## {title}: each centre against the arithmetic centre of the same model (no scale factor)", "",
              "| model | centre | " + " | ".join(configs) + " |", "|---|---|" + "---|" * len(configs)]
        d = pr[(pr.kind == "centre") & (pr.loss == loss) & (pr.scale == "none")]
        w = wide(d)
        for m in ("ewma", "har_q", "har_ls", "bekk", "dcc"):
            for cen in (bm.CENTRES[1:] + bm.MATRIX_CENTRES if m != "dcc" else DCC_PROFILES[1:]):
                L.append(f"| {m} | {cen} | " + " | ".join(w.get((f"{m}|{cen}|none", c), "") for c in configs) + " |")
        L.append("")

        L += [f"## {title}: scale factor against none, same model and centre", "",
              "| model | centre | scale | " + " | ".join(configs) + " |", "|---|---|---|" + "---|" * len(configs)]
        d = pr[(pr.kind == "scale") & (pr.loss == loss)]
        w = wide(d)
        for m in ("ewma", "har_q", "har_ls", "bekk", "dcc"):
            for cen in (("none", "arith", "geo", "matrix", "geocorr") if m != "dcc" else ("arith", "geo")):
                for s in ("static", "online"):
                    cells = [w.get((f"{m}|{cen}|{s}", c), "") for c in configs]
                    if any(cells):
                        L.append(f"| {m} | {cen} | {s} | " + " | ".join(cells) + " |")
        L.append("")

        if (pr.kind == "target").any():
            L += [f"## {title}: every variant against `{TARGET}`", "",
                  "| model | centre | scale | " + " | ".join(configs) + " |", "|---|---|---|" + "---|" * len(configs)]
            d = pr[(pr.kind == "target") & (pr.loss == loss)]
            w = wide(d)
            for m in ("ewma", "har_q", "har_ls", "bekk", "dcc"):
                for cen in (centres if m != "dcc" else DCC_PROFILES):
                    for s in bm.SCALES:
                        cells = [w.get((f"{m}|{cen}|{s}", c), "") for c in configs]
                        if any(cells):
                            L.append(f"| {m} | {cen} | {s} | " + " | ".join(cells) + " |")
            L.append("")

    if "qlike_vs_target" in sc:
        L += [f"## Share of the Stein-loss gap to `{TARGET}` closed by a robust centre", "",
              "Gap = loss of the variant with the arithmetic centre minus the loss of the target; closed = (loss with the arithmetic "
              "centre minus loss with the row's centre) / gap. Same model and scale factor. Blank where the arithmetic variant is "
              "already at or below the target.", "",
              "| model | scale | centre | " + " | ".join(intraday) + " |", "|---|---|---|" + "---|" * len(intraday)]
        for m in ("ewma", "har_q", "bekk"):
            for s in bm.SCALES:
                for cen, ref in [(c, "arith") for c in bm.CENTRES[1:]] + [("geocorr", "matrix"), ("geocorr", "arith")]:
                    cells = []
                    for c in intraday:
                        d = sc[(sc.config == c) & (sc.model == m) & (sc.scale == s)].set_index("centre")
                        tgt = d.loc[ref, "qlike"] / d.loc[ref, "qlike_vs_target"]
                        gap = d.loc[ref, "qlike"] - tgt
                        cells.append(f"{100 * (d.loc[ref, 'qlike'] - d.loc[cen, 'qlike']) / gap:.0f}% of {100 * gap / tgt:.1f}%" if gap > 0 else "")
                    L.append(f"| {m} | {s} | {cen} (against {ref}) | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## tr(F^-1 S)/n on the test windows (mean; 1 = Stein-optimal scale)", "",
          "| model | centre | scale | " + " | ".join(configs) + " |", "|---|---|---|" + "---|" * len(configs)]
    for m in ("ewma", "har_q", "bekk", "dcc"):
        for cen in (("none", "arith", "geo") if m != "dcc" else ("arith", "geo")):
            for s in bm.SCALES:
                d = sc[(sc.model == m) & (sc.centre == cen) & (sc.scale == s)].set_index("config")
                if not d.empty:
                    L.append(f"| {m} | {cen} | {s} | " + " | ".join(f"{d.loc[c, 'rho_test_mean']:.3f}" if c in d.index else "" for c in configs) + " |")
    L.append("")

    L += ["## The ten variants with the lowest Stein loss per configuration", ""]
    for c in configs:
        d = sc[sc.config == c].sort_values("qlike").head(10)
        L += [f"### {c}", "", "| variant | Stein | /ewma | Frobenius/ewma |" + (f" Stein/{TARGET} |" if "qlike_vs_target" in d else ""),
              "|---|---|---|---|" + ("---|" if "qlike_vs_target" in d else "")]
        for r in d.itertuples():
            L.append(f"| {r.variant} | {r.qlike:.4f} | {r.qlike_vs_ewma:.3f} | {r.frobenius_vs_ewma:.3f} |"
                     + (f" {r.qlike_vs_target:.3f} |" if "qlike_vs_target" in d else ""))
        L.append("")
    (OUT / "TABLES.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'TABLES.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(DEV))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    for c in args.configs:
        if "tick_" in c or c.startswith("hold_"):
            raise SystemExit(f"{c}: this study is for the development configurations only")
    if not args.report:
        for c in args.configs:
            run_config(c, args.jobs)
    report(args.configs)


if __name__ == "__main__":
    main()
