"""Classical baselines on any configuration name (see spdcov/base_models.py for the models).

`--config` takes any name `spdcov.data.standard_series` knows: `daily`, `half`, `w70`, `six35`, the same with
`v2_` or `hold_`, `tick_*`, `hold_tick_*`. The return panel is `spdcov.data.panel_for(name)`; the models
fitted on returns (Ledoit-Wolf, DCC) use its one-minute returns on the days and windows of the series, and
for a target that is not built from those returns their forecasts are mapped to the target's scale (see
`spdcov.base_models.Ctx.to_target`; the model's JSON says so). The frozen list for the confirmation run is
experiments/f0_final.py; this script is the full development set.

For each configuration: run every baseline on the standard folds, save the forecasts with
`spdcov.data.save_forecast` (results/forecasts/<config>/<model>.npz + .json) and write to
results/f0_baselines/<config>/:
    losses.csv / losses.md   mean losses on the test indices (the full comparison is experiments/f9_score.py)
    hyper.json               the description and the hyperparameters / coefficients per fold of every model
DCC fits are cached in results/f0_baselines/cache (key: hash of the training returns, assets, horizon),
so the three 18-asset configurations share their 5-minute and 1-minute fits and a re-run on the same
panel is quick; a rebuilt panel gives new keys.

    OMP_NUM_THREADS=1 python -m experiments.f0_baselines                      # the four development configurations
    OMP_NUM_THREADS=1 python -m experiments.f0_baselines --config w70 --groups ewma har
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from spdcov import base_models as bm
from spdcov import evaluate as ev
from spdcov.data import CONFIGS, panel_for, save_forecast, standard_folds, standard_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f0_baselines"


def loss_table(done: dict, series, idx: np.ndarray) -> list[dict]:
    c = series.cov[idx]
    rows = []
    for name, (f, _) in done.items():
        ft = f[idx]
        row = {"model": name, "n_test": int(len(idx))}
        row.update({k: float(fn(ft, c).mean()) for k, fn in ev.LOSSES.items()})
        row["gmv_var"] = float(ev.gmv_realized_variance(ft, c).mean())
        rows.append(row)
    return rows


def write_table(rows: list[dict], path: Path) -> None:
    import pandas as pd
    df = pd.DataFrame(rows).set_index("model")
    base = df.loc["ewma"] if "ewma" in df.index else None
    if base is not None:
        for k in ("frobenius", "qlike", "airm", "logeuclid", "gmv_var"):
            df[k + "_vs_ewma"] = df[k] / base[k]
    df = df.sort_values("qlike")
    df.to_csv(path.with_suffix(".csv"))
    cols = [c for c in df.columns if c.endswith("_vs_ewma")]
    lines = ["| model | QLIKE | " + " | ".join(c.replace("_vs_ewma", "/ewma") for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name, r in df.iterrows():
        lines.append(f"| {name} | {r['qlike']:.4f} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=list(CONFIGS))
    ap.add_argument("--groups", nargs="+", default=None, choices=list(bm.GROUPS))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--val-days", type=int, default=bm.VAL_DAYS)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    for config in args.config:
        t0 = time.time()
        panel = panel_for(config)
        print(f"{config}: panel of {panel.ret.shape[0]} days x {panel.ret.shape[1]} minutes x {panel.ret.shape[2]} assets, "
              f"{panel.dates[0]} to {panel.dates[-1]}", flush=True)
        series = standard_series(config)
        folds = standard_folds(series)
        idx = ev.test_index(folds)
        ctx = bm.Ctx(series, panel, folds, val_days=args.val_days, n_jobs=args.jobs,
                     cache_dir=None if args.no_cache else OUT / "cache")
        print(f"{config}: {len(series)} matrices of {series.cov.shape[-1]} assets, {series.per_day} per day, {len(folds)} folds, "
              f"{len(idx)} test indices", flush=True)
        done = bm.run(ctx, args.groups, log=lambda s: print(s, flush=True))
        common = {"config": config, "series": series.name, "written_by": "experiments/f0_baselines.py",
                  "panel_days": int(panel.ret.shape[0]), "panel_last_date": str(panel.dates[-1]), "n_folds": len(folds),
                  "target_built_from_panel_returns": ctx.bar_based,
                  "n_test": int(len(idx)), "val_days": args.val_days,
                  "protocol": "fitted on each fold's training indices, hyperparameters on the last val_days days of them, frozen on the test block",
                  "seed": "none needed: every baseline is deterministic"}
        for name, (f, meta) in done.items():
            save_forecast(config, name, f, {"model": name, **meta, **common})
        out = OUT / config
        out.mkdir(parents=True, exist_ok=True)
        if args.groups is None:
            write_table(loss_table(done, series, idx), out / "losses")
            (out / "hyper.json").write_text(json.dumps({name: meta for name, (_, meta) in done.items()}, indent=1, default=str))
        else:  # partial run: merge into the existing record
            path = out / "hyper.json"
            old = json.loads(path.read_text()) if path.exists() else {}
            old.update({name: meta for name, (_, meta) in done.items()})
            path.write_text(json.dumps(old, indent=1, default=str))
        print(f"{config}: saved {len(done)} forecast files ({', '.join(done)}) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
