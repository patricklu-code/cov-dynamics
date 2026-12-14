"""r3_hor_score: scores the forecast files of experiments/r3_hor_final.py (amendment A11, longer horizons).

    py -m experiments.r3_hor_score --configs <names> --out <dir> [--root <dir>] [--horizons 1 5 20] [--models <names>]

Reads stored forecasts only; fits nothing. `--out` that already holds SCORES.md is refused (there is no overwrite
switch: choose a new folder). Nothing about a loss is printed: the terminal shows names, counts and seconds. Every
figure is computed before the first file is written.

Read: the series spdcov.horizon.daily_series(name), the standard folds, and <root>/<name>/h<h>/<model>.npz (default
root results/r3_horizon/forecasts; every file in the folder, or `--models`). A file is used if its origins are the
test origins of the folds (the test days t with t + h <= T - 1) and every forecast is finite, symmetric and positive
definite; otherwise it is listed as skipped. Target at origin t: the mean of cov[t+1 .. t+h].

Losses per origin (spdcov.horizon.loss_parts): stein tr(F^-1 Y) - log det(F^-1 Y) - n (primary); frob ||F - Y||_F^2;
corr = stein(R_F, R_Y), the Stein loss of the forecast with its variances replaced by the target's; var = the Stein
loss of the forecast with its correlation matrix replaced by the target's; qvar = the sum of the univariate QLIKE
losses of the variances. corr and var do not add up to stein.

Figures, per horizon:
  per series and model   mean of each loss; ratio to `ewma`.
  per series, A against B (B = `ewma`, `ewma_tr` and `har`, A = every model; and the pairs of PAIRS)   for each loss: rel = mean A / mean B - 1 (negative:
                         A better); 95% interval of the ratio of means from a circular block bootstrap over the origins
                         with blocks of max(2h, 10) days (2000 resamples, seed 0, the same resamples for all models);
                         Diebold-Mariano with a Bartlett HAC variance of lag h - 1 and the Harvey-Leybourne-Newbold
                         correction; folds in which A is better; and rel on the origins taken every h days
                         (non-overlapping targets) with a plain t statistic of the loss differences.
  pooled                 as experiments/r3_test_score.py: per series and fold (mean loss of A in the fold - mean loss
                         of B in the fold) / mean loss of B over the series; mean over folds, then over series; 95%
                         interval from 5000 resamples of the folds, jointly for series with the same fold calendar.
                         A fold belongs to the test block that contains the origin. At h = 20 the targets of adjacent
                         folds overlap, so this interval is too narrow there; the per-series block-bootstrap interval
                         and the non-overlapping check are the honest ones.

Outputs in --out: SCORES.md, models.csv, pairs.csv, pooled.csv, fold_rel.csv, files.csv, summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.r3_test_score import pooled_by_calendar
from spdcov import horizon as hz
from spdcov.data import standard_folds

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "results" / "r3_horizon" / "forecasts"
REFS = ("ewma", "ewma_tr", "har")
# further pairs (A, B, what), made when both files are there; the names of the final models and of development
PAIRS = (
    ("r3_hor_a", "har", "final model a (frame form) against the direct matrix HAR"),
    ("r3_hor_b", "ewma_le_tr", "final model b against its smoother without reversion to the long-run mean"),
    ("r3_hor_b", "r3_hor_a", "final model b against final model a"),
    ("r3_hor_b", "drd_log", "final model b (log-Euclidean) against log-HAR variances with EWMA correlations"),
    ("faj", "har", "frame form against the direct matrix HAR"),
    ("faj_rev", "faj", "frame form: smoothed matrix shrunk toward the long-run mean"),
    ("rev_le_tr", "ewma_le_tr", "log-Euclidean smoother: shrunk toward the long-run mean"),
    ("rev_ar", "ewma", "arithmetic smoother: shrunk toward the long-run mean"),
    ("ewma_k", "ewma", "the scale factor alone"),
    ("ewma_le", "ewma_k", "log-Euclidean against arithmetic mean, same scale factor"),
    ("ewma_fr", "ewma_k", "Frechet against arithmetic mean, same scale factor"),
    ("ewma_fr", "ewma_le", "Frechet (affine-invariant) against log-Euclidean mean"),
    ("drd_log", "drd_tr", "log-HAR against HAR variances, same correlations"),
    ("drd_tr", "har", "variances and correlations apart (DCC-type) against the direct matrix HAR"),
    ("bank", "har", "bank of geodesic filters against the direct matrix HAR"),
)
LOSSES = ("stein", "corr", "var", "frob", "qvar")
SHOW = ("stein", "corr", "var", "frob")
N_BOOT, POOL_BOOT, SEED = 2000, 5000, 0


def load(config: str, h: int, root: Path, models: list[str] | None) -> dict:
    """Losses of every usable file of one series and horizon."""
    s = hz.daily_series(config)
    folds = standard_folds(s)
    t_n = len(s.cov)
    idx = hz.test_origins(folds, t_n, h)
    y = hz.targets(s.cov, h)[idx]
    folder = root / config / f"h{h}"
    names = sorted(p.stem for p in folder.glob("*.npz")) if models is None else list(models)
    per_obs, files = {}, []
    for m in names:
        path = folder / f"{m}.npz"
        if not path.exists():
            files.append({"config": config, "h": h, "model": m, "status": "missing", "reason": ""})
            continue
        z = np.load(path)
        f, why = z["F"], ""
        if not np.array_equal(z["origin"], idx):
            why = "origins are not the test origins of the folds"
        elif f.shape != y.shape or not np.isfinite(f).all():
            why = "shape or missing values"
        elif np.abs(f - hz._t(f)).max() > 1e-8 * np.abs(f).max() or np.linalg.eigvalsh(0.5 * (f + hz._t(f)))[:, 0].min() <= 0:
            why = "not symmetric positive definite"
        files.append({"config": config, "h": h, "model": m, "status": "skipped" if why else "ok", "reason": why})
        if not why:
            per_obs[m] = hz.loss_parts(0.5 * (f + hz._t(f)), y)
    fold_pos = hz.fold_positions(folds, idx)
    calendar = tuple((str(s.dates[s.day[f.test[0]]]), str(s.dates[s.day[f.test[-1]]])) for f in folds)
    return {"config": config, "h": h, "n_assets": int(s.cov.shape[-1]), "n": int(len(idx)), "idx": idx, "per_obs": per_obs, "files": files,
            "fold_pos": fold_pos, "calendar": calendar, "first": str(s.dates[s.day[idx[0]]]), "last": str(s.dates[s.day[idx[-1]]]),
            "n_nonoverlap": int(len(idx[::h])), "n_folds": int(sum(len(p) > 0 for p in fold_pos))}


def score(data: dict) -> tuple[list, list, dict]:
    """(model rows, pair rows, fold_rel {(A, B, loss): (n_folds,)}) of one series and horizon."""
    h, per = data["h"], data["per_obs"]
    bi = hz.boot_index(data["n"], hz.block_of(h), N_BOOT, SEED)
    rows, pairs, frel = [], [], {}
    for m, lo in per.items():
        row = {"config": data["config"], "h": h, "model": m, "n": data["n"]}
        for k in LOSSES:
            row[k] = float(lo[k].mean())
            row[f"{k}_vs_ewma"] = float(lo[k].mean() / per["ewma"][k].mean()) if "ewma" in per else np.nan
        rows.append(row)
        for b in REFS:
            if b not in per or b == m:
                continue
            for k in LOSSES:
                c = hz.compare(lo[k], per[b][k], h, bi, data["fold_pos"])
                pairs.append({"config": data["config"], "h": h, "A": m, "B": b, "loss": k, **c})
                frel[(m, b, k)] = hz.fold_rel(lo[k], per[b][k], data["fold_pos"])
    for a, b, _ in PAIRS:
        if a in per and b in per and (a, b, "stein") not in frel:
            for k in LOSSES:
                c = hz.compare(per[a][k], per[b][k], h, bi, data["fold_pos"])
                pairs.append({"config": data["config"], "h": h, "A": a, "B": b, "loss": k, **c})
                frel[(a, b, k)] = hz.fold_rel(per[a][k], per[b][k], data["fold_pos"])
    return rows, pairs, frel


def pooled_rows(scored: dict, h: int) -> list[dict]:
    """Pooled fold-level figures over the series of one horizon."""
    configs = [c for (c, hh) in scored if hh == h]
    cal_id = {}
    for c in configs:
        cal_id.setdefault(scored[(c, h)]["data"]["calendar"], len(cal_id))
    keys = sorted({k for c in configs for k in scored[(c, h)]["frel"]})
    out = []
    for (a, b, k) in keys:
        use = [c for c in configs if (a, b, k) in scored[(c, h)]["frel"]]
        rel = [scored[(c, h)]["frel"][(a, b, k)] for c in use]
        p = pooled_by_calendar(rel, [cal_id[scored[(c, h)]["data"]["calendar"]] for c in use], POOL_BOOT)
        pr = {c: next(x for x in scored[(c, h)]["pairs"] if x["A"] == a and x["B"] == b and x["loss"] == k) for c in use}
        out.append({"h": h, "A": a, "B": b, "loss": k, **p, "n_series": len(use), "series_A_better": int(sum(pr[c]["rel"] < 0 for c in use)),
                    "fold_cells": int(sum(np.isfinite(r).sum() for r in rel)),
                    "mean_rel_nonoverlap": float(np.mean([pr[c]["rel_nonoverlap"] for c in use])), "configs": " ".join(use)})
    return out


def pct(x, d: int = 1) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.{d}f}%"


def write_md(path: Path, configs: list[str], horizons: list[int], models: pd.DataFrame, pairs: pd.DataFrame, pooled: pd.DataFrame,
             files: pd.DataFrame, info: dict) -> None:
    L = ["# Longer horizons: scores (experiments/r3_hor_score.py)", "",
         f"Series: {', '.join(configs)}. Horizons: {', '.join(str(h) for h in horizons)} days. Forecasts read from `{info['root']}`.",
         "Negative = better than the reference. Definitions at the end.", ""]
    order = list(dict.fromkeys(models["model"]))
    for h in horizons:
        L += [f"## Horizon {h} day{'s' if h > 1 else ''}", ""]
        d = [f"{c}: {info['series'][f'{c}|{h}']['n']} origins ({info['series'][f'{c}|{h}']['n_nonoverlap']} non-overlapping), "
             f"{info['series'][f'{c}|{h}']['first']} to {info['series'][f'{c}|{h}']['last']}" for c in configs]
        L += ["Test origins: " + "; ".join(d) + ".", ""]
        for b in REFS:
            pl = pooled[(pooled["h"] == h) & (pooled["B"] == b)]
            if pl.empty:
                continue
            L += [f"### Pooled over the series, against `{b}` (fold-level; 95% interval from resampled folds; series better)", "",
                  "| model | " + " | ".join(SHOW) + " | Stein, non-overlapping |", "|---|" + "---|" * (len(SHOW) + 1)]
            for m in order:
                r = pl[pl["A"] == m]
                if r.empty:
                    continue
                cells = []
                for k in SHOW:
                    x = r[r["loss"] == k].iloc[0]
                    cells.append(f"{pct(x['mean'])} [{pct(x['lo'])}, {pct(x['hi'])}] ({x['series_A_better']}/{x['n_series']})")
                L.append(f"| {m} | " + " | ".join(cells) + f" | {pct(r[r['loss'] == 'stein'].iloc[0]['mean_rel_nonoverlap'])} |")
            L.append("")
        ph = pooled[pooled["h"] == h]
        have = [(a, b, w) for a, b, w in PAIRS if not ph[(ph["A"] == a) & (ph["B"] == b)].empty]
        if have:
            L += ["### Pairs, pooled over the series (A against B)", "", "| A | B | what | Stein | corr | var | Stein, non-overlapping |", "|---|---|---|---|---|---|---|"]
            for a, b, w in have:
                r = ph[(ph["A"] == a) & (ph["B"] == b)]
                cells = []
                for k in ("stein", "corr", "var"):
                    x = r[r["loss"] == k].iloc[0]
                    cells.append(f"{pct(x['mean'])} [{pct(x['lo'])}, {pct(x['hi'])}] ({x['series_A_better']}/{x['n_series']})")
                L.append(f"| {a} | {b} | {w} | " + " | ".join(cells) + f" | {pct(r[r['loss'] == 'stein'].iloc[0]['mean_rel_nonoverlap'])} |")
            L.append("")
        for c in configs:
            mm = models[(models["h"] == h) & (models["config"] == c)]
            if mm.empty:
                continue
            L += [f"### {c}: mean losses, and against `ewma` and `har` (ratio of means - 1, 95% block-bootstrap interval, Diebold-Mariano p, "
                  "folds better; then the ratio on non-overlapping origins and its t)", "",
                  "| model | Stein | corr part | var part | Frobenius | Stein vs ewma | corr part vs ewma | var part vs ewma | Frobenius vs ewma | Stein vs har |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            pp = pairs[(pairs["h"] == h) & (pairs["config"] == c)]

            def cell(a, b, k):
                x = pp[(pp["A"] == a) & (pp["B"] == b) & (pp["loss"] == k)]
                if x.empty:
                    return ""
                x = x.iloc[0]
                return (f"{pct(x['rel'])} [{pct(x['lo'])}, {pct(x['hi'])}] p {x['p']:.2f}, {x['wins']}/{x['folds']}; "
                        f"{pct(x['rel_nonoverlap'])} (t {x['t_nonoverlap']:.1f}, {x['n_nonoverlap']})")
            for m in order:
                r = mm[mm["model"] == m]
                if r.empty:
                    continue
                r = r.iloc[0]
                L.append(f"| {m} | {r['stein']:.4f} | {r['corr']:.4f} | {r['var']:.4f} | {r['frob']:.4g} | {cell(m, 'ewma', 'stein')} | "
                         f"{cell(m, 'ewma', 'corr')} | {cell(m, 'ewma', 'var')} | {cell(m, 'ewma', 'frob')} | {cell(m, 'har', 'stein')} |")
            L.append("")
    bad = files[files["status"] != "ok"]
    L += ["## Files", "", f"{int((files['status'] == 'ok').sum())} files scored, {len(bad)} missing or skipped."]
    L += [f"- {r.config} h={r.h} {r.model}: {r.status} {r.reason}" for r in bad.itertuples()]
    L += ["", "## Definitions", "", "```", __doc__.strip(), "```", ""]
    path.write_text("\n".join(L))


def run(configs: list[str], out: Path, root: Path = FORECASTS, horizons=hz.HORIZONS, models: list[str] | None = None, log=print) -> dict:
    out = Path(out)
    if (out / "SCORES.md").exists():
        raise SystemExit(f"{out} already holds SCORES.md: refused (choose another --out)")
    t0 = time.time()
    scored, files = {}, []
    for c in configs:
        for h in horizons:
            data = load(c, h, Path(root), models)
            files += data["files"]
            if not data["per_obs"]:
                log(f"{c} h={h}: no usable file", flush=True)
                continue
            rows, pairs, frel = score(data)
            scored[(c, h)] = {"data": data, "rows": rows, "pairs": pairs, "frel": frel}
            log(f"{c} h={h}: {len(data['per_obs'])} files, {data['n']} origins, {time.time() - t0:.0f} s", flush=True)
    if not scored:
        raise SystemExit("nothing to score")
    mdf = pd.DataFrame([r for v in scored.values() for r in v["rows"]])
    pdf = pd.DataFrame([r for v in scored.values() for r in v["pairs"]])
    pool = pd.DataFrame([r for h in horizons for r in pooled_rows(scored, h)])
    frows = []
    for (c, h), v in scored.items():
        for (a, b, k), r in v["frel"].items():
            frows += [{"config": c, "h": h, "A": a, "B": b, "loss": k, "fold": j, "fold_rel": float(x)} for j, x in enumerate(r)]
    info = {"root": str(root), "configs": configs, "horizons": list(horizons), "n_boot": N_BOOT, "pool_boot": POOL_BOOT, "seed": SEED,
            "series": {f"{c}|{h}": {k: v["data"][k] for k in ("n", "n_nonoverlap", "n_folds", "n_assets", "first", "last")} for (c, h), v in scored.items()}}
    out.mkdir(parents=True, exist_ok=True)
    fdf = pd.DataFrame(files)
    mdf.to_csv(out / "models.csv", index=False)
    pdf.to_csv(out / "pairs.csv", index=False)
    pool.to_csv(out / "pooled.csv", index=False)
    pd.DataFrame(frows).to_csv(out / "fold_rel.csv", index=False)
    fdf.to_csv(out / "files.csv", index=False)
    (out / "summary.json").write_text(json.dumps(info, indent=1))
    write_md(out / "SCORES.md", [c for c in configs if any(k[0] == c for k in scored)], list(horizons), mdf, pdf, pool, fdf, info)
    log(f"scores written to {out} in {time.time() - t0:.0f} s", flush=True)
    return {"models": mdf, "pairs": pdf, "pooled": pool}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=FORECASTS)
    ap.add_argument("--horizons", nargs="+", type=int, default=list(hz.HORIZONS))
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()
    run(args.configs, args.out, args.root, args.horizons, args.models)


if __name__ == "__main__":
    main()
