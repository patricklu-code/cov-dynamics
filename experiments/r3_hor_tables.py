"""r3_hor_tables: the tables of results/r3_horizon/SUMMARY.md, from the score files and the stored forecasts.

    py -m experiments.r3_hor_tables [--tag t1]

Development (results/r3_horizon/dev: scores_run2, forecasts) and validation (results/r3_horizon/validation: scores,
forecasts) names only. Reads pooled.csv / pairs.csv of experiments/r3_hor_score.py, and computes from the stored
forecasts the pairs the scorer does not make (reversion against the same smoother without it; intrinsic against
classical), with the same definitions (spdcov.horizon.compare, fold_rel; pooled as experiments/r3_test_score.py).
Writes results/r3_horizon/tables_<tag>/: TABLES.md, extra_pairs.csv, extra_pooled.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import r3_hor_score as sc
from spdcov import horizon as hz

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "r3_horizon"
SETS = {"development": (BASE / "dev" / "forecasts", BASE / "dev" / "scores_run2", ("tick_daily", "v2_daily", "tick_daily@six")),
        "validation": (BASE / "validation" / "forecasts", BASE / "validation" / "scores", ("hold_tick_daily", "hold_daily", "hold_tick_daily@six"))}
EXTRA = [  # (A, B, what)
    ("faj_rev", "faj", "reversion: frame models, smoothed matrix shrunk toward the long-run mean on a geodesic"),
    ("fa_revc", "fa", "reversion: asset frame, correlation matrix shrunk toward the long-run correlation matrix"),
    ("rev_le_tr", "ewma_le_tr", "reversion: log-Euclidean smoother shrunk toward the mean logarithm"),
    ("rev_le", "ewma_le", "reversion: the same, half-life on the validation block"),
    ("rev_geo", "ewma_fr", "reversion: Frechet smoother shrunk toward the Frechet mean on a geodesic"),
    ("rev_ar", "ewma", "reversion: arithmetic smoother shrunk toward the training mean"),
    ("ewma_le", "ewma_k", "intrinsic against classical: log-Euclidean against arithmetic mean, same scale factor"),
    ("ewma_fr", "ewma_k", "intrinsic against classical: Frechet against arithmetic mean, same scale factor"),
    ("ewma_fr", "ewma_le", "two geometries: Frechet (affine-invariant) against log-Euclidean mean"),
    ("bank", "har", "intrinsic against classical: bank of geodesic filters against the direct matrix HAR"),
    ("bank", "drd_log", "intrinsic against classical: bank against log-HAR variances with EWMA correlations"),
    ("drd_log", "drd_tr", "logarithms in a classical model: log-HAR against HAR variances, same correlations"),
    ("ewma_k", "ewma", "the scale factor alone"),
    ("faj", "har", "frame model's form against the direct matrix HAR"),
    ("rev_le_tr", "faj", "final model b against final model a"),
    ("rev_le_tr", "drd_log", "final model b (log-Euclidean) against log-HAR variances with EWMA correlations"),
    ("drd_tr", "har", "variances and correlations apart (DCC-type) against the direct matrix HAR"),
    ("ewma_le_tr", "ewma_tr", "log-Euclidean (with scale factor) against arithmetic smoother, half-lives on the training origins"),
]
SUMMARY_ROWS = ("ewma_tr", "ewma_k", "ewma_le_tr", "ewma_fr", "har", "drd_tr", "drd_log", "faj", "faj_rev", "rev_le_tr", "bank")
ORDER = ("lrm", "roll", "ewma", "ewma_tr", "ewma_k", "ewma_le", "ewma_le_tr", "ewma_fr", "har", "drd", "drd_tr", "drd_log",
         "fa", "fj", "faj", "fa_revc", "fa_revm", "fj_revm", "faj_rev", "rev_ar", "rev_le", "rev_le_tr", "rev_geo", "bank", "bank_m")
SHOW = ("stein", "corr", "var", "frob")


def extra(root: Path, configs) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = {}
    for c in configs:
        for h in hz.HORIZONS:
            data = sc.load(c, h, root, None)
            per = data["per_obs"]
            bi = hz.boot_index(data["n"], hz.block_of(h), sc.N_BOOT, sc.SEED)
            pairs, frel = [], {}
            for a, b, _ in EXTRA:
                if a in per and b in per:
                    for k in sc.LOSSES:
                        pairs.append({"config": c, "h": h, "A": a, "B": b, "loss": k, **hz.compare(per[a][k], per[b][k], h, bi, data["fold_pos"])})
                        frel[(a, b, k)] = hz.fold_rel(per[a][k], per[b][k], data["fold_pos"])
            scored[(c, h)] = {"data": data, "pairs": pairs, "frel": frel}
    pool = pd.DataFrame([r for h in hz.HORIZONS for r in sc.pooled_rows(scored, h)])
    return pd.DataFrame([r for v in scored.values() for r in v["pairs"]]), pool


def cell(p: pd.DataFrame, h: int, a: str, b: str, k: str, wins: bool = True) -> str:
    r = p[(p["h"] == h) & (p["A"] == a) & (p["B"] == b) & (p["loss"] == k)]
    if r.empty:
        return ""
    r = r.iloc[0]
    return f"{sc.pct(r['mean'])} [{sc.pct(r['lo'])}, {sc.pct(r['hi'])}]" + (f" {r['series_A_better']}/{r['n_series']}" if wins else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t1")
    args = ap.parse_args()
    out = BASE / f"tables_{args.tag}"
    if (out / "TABLES.md").exists():
        raise SystemExit(f"{out} exists")
    sets = {k: v for k, v in SETS.items() if (v[1] / "pooled.csv").exists()}
    pooled = {k: pd.read_csv(v[1] / "pooled.csv") for k, v in sets.items()}
    pairs = {k: pd.read_csv(v[1] / "pairs.csv") for k, v in sets.items()}
    models = {k: pd.read_csv(v[1] / "models.csv") for k, v in sets.items()}
    ex = {k: extra(v[0], v[2]) for k, v in sets.items()}
    L = ["# Longer horizons: tables (experiments/r3_hor_tables.py)", "",
         "Pooled figures: relative loss, fold-level, mean over the three series of the set, 95% interval from resampled folds, "
         "and the number of series (of 3) in which the model is better. Negative = better than the reference. "
         "The three series of a set share their days, and the six-asset series is a part of the 18-asset one.", ""]
    L += ["## S. Short table: against `ewma`, pooled, development (2024-26) and validation (2022-24)", "",
          "`faj` is the final model `r3_hor_a`, `rev_le_tr` the final model `r3_hor_b`. Stein loss, its correlation part, its variance part; "
          "`qvar` = the sum of the univariate QLIKE losses of the variances.", ""]
    for h in hz.HORIZONS:
        L += [f"### {h} day{'s' if h > 1 else ''}", "", "| model | " + " | ".join(f"{n}: {k}" for n in sets for k in ("Stein", "corr part", "var part", "qvar")) + " |",
              "|---|" + "---|" * (4 * len(sets))]
        for m in SUMMARY_ROWS:
            L.append(f"| {m} | " + " | ".join(cell(pooled[n], h, m, "ewma", k, wins=False) for n in sets for k in ("stein", "corr", "var", "qvar")) + " |")
        L.append("")
    for b in ("ewma", "ewma_tr", "har"):
        L += [f"## A. Every model against `{b}`, pooled", ""]
        for h in hz.HORIZONS:
            for name in sets:
                p = pooled[name]
                have = [m for m in ORDER if not p[(p["h"] == h) & (p["A"] == m) & (p["B"] == b)].empty]
                L += [f"### {h} day{'s' if h > 1 else ''}, {name}, against `{b}`", "", "| model | Stein | correlation part | variance part | Frobenius | Stein, non-overlapping origins |", "|---|---|---|---|---|---|"]
                for m in have:
                    r = p[(p["h"] == h) & (p["A"] == m) & (p["B"] == b) & (p["loss"] == "stein")].iloc[0]
                    L.append(f"| {m} | " + " | ".join(cell(p, h, m, b, k) for k in SHOW) + f" | {sc.pct(r['mean_rel_nonoverlap'])} |")
                L.append("")
    L += ["## B. Pairs: reversion, intrinsic against classical (pooled; A against B)", ""]
    for name in sets:
        p = ex[name][1]
        L += [f"### {name}", "", "| A | B | what | h | Stein | correlation part | variance part | Stein, non-overlapping |", "|---|---|---|---|---|---|---|---|"]
        for a, b, what in EXTRA:
            for h in hz.HORIZONS:
                r = p[(p["h"] == h) & (p["A"] == a) & (p["B"] == b) & (p["loss"] == "stein")]
                if r.empty:
                    continue
                L.append(f"| {a} | {b} | {what} | {h} | " + " | ".join(cell(p, h, a, b, k) for k in ("stein", "corr", "var")) + f" | {sc.pct(r.iloc[0]['mean_rel_nonoverlap'])} |")
        L.append("")
    L += ["## C. Per series against `ewma`: Stein loss (ratio of means - 1, 95% block-bootstrap interval with blocks of max(2h, 10) days, "
          "Diebold-Mariano p with HAC lag h - 1; then the same ratio on non-overlapping origins, its t statistic and the number of origins)", ""]
    keep = ("ewma_tr", "ewma_k", "ewma_le_tr", "ewma_fr", "har", "drd_tr", "drd_log", "faj", "faj_rev", "rev_le_tr", "bank")
    for name in sets:
        pr = pairs[name]
        for k, label in (("stein", "Stein loss"), ("corr", "correlation part"), ("var", "variance part")):
            L += [f"### {name}: {label}", "", "| model | h | " + " | ".join(sets[name][2]) + " |", "|---|---|" + "---|" * len(sets[name][2])]
            for m in keep:
                for h in hz.HORIZONS:
                    cells = []
                    for c in sets[name][2]:
                        r = pr[(pr["h"] == h) & (pr["A"] == m) & (pr["B"] == "ewma") & (pr["loss"] == k) & (pr["config"] == c)]
                        if r.empty:
                            cells.append("")
                            continue
                        r = r.iloc[0]
                        cells.append(f"{sc.pct(r['rel'])} [{sc.pct(r['lo'])}, {sc.pct(r['hi'])}] p {r['p']:.2f}; {sc.pct(r['rel_nonoverlap'])} (t {r['t_nonoverlap']:.1f}, n {int(r['n_nonoverlap'])})")
                    if any(cells):
                        L.append(f"| {m} | {h} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["## D. Mean losses of `ewma` and `lrm` (level of the losses; per series and horizon)", ""]
    for name in sets:
        m = models[name]
        L += [f"### {name}", "", "| series | h | origins | ewma: Stein | corr part | var part | lrm: Stein | corr part | var part |", "|---|---|---|---|---|---|---|---|---|"]
        for c in sets[name][2]:
            for h in hz.HORIZONS:
                e = m[(m["config"] == c) & (m["h"] == h) & (m["model"] == "ewma")]
                l = m[(m["config"] == c) & (m["h"] == h) & (m["model"] == "lrm")]
                if e.empty or l.empty:
                    continue
                e, l = e.iloc[0], l.iloc[0]
                L.append(f"| {c} | {h} | {int(e['n'])} | {e['stein']:.3f} | {e['corr']:.3f} | {e['var']:.3f} | {l['stein']:.3f} | {l['corr']:.3f} | {l['var']:.3f} |")
        L.append("")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([ex[k][0].assign(set=k) for k in sets]).to_csv(out / "extra_pairs.csv", index=False)
    pd.concat([ex[k][1].assign(set=k) for k in sets]).to_csv(out / "extra_pooled.csv", index=False)
    (out / "TABLES.md").write_text("\n".join(L))
    print(f"written {out}")


if __name__ == "__main__":
    main()
