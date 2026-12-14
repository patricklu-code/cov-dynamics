"""r3_avg_dev: amendment A7 of results/CONFIRMATION_PLAN_2.md, development names only.

    py -m experiments.r3_avg_dev                 # the three candidates, the rule, results/r3_avg/
    py -m experiments.r3_avg_dev --check-final   # after experiments.r3_avg_final: its file against the candidate's loss

Three equal-weight arithmetic means of stored one-step forecasts, and nothing else (no other combination, weight
or mean):

    rob+eig        (r3_rob_slot, r3_eig_aj)
    rob+riem       (r3_rob_slot, fin_riem_ar_xs)
    rob+eig+riem   (r3_rob_slot, r3_eig_aj, fin_riem_ar_xs)

Rule (fixed in the plan before this was run): the candidate with the lowest pooled fold-level Stein loss on the
eleven development series is chosen; it becomes `r3_avg` only if its mean Stein loss is below that of r3_rob_slot
on at least 8 of the 11 series. The pooled loss needs a reference; the rule's own reference, r3_rob_slot, is
used for the choice (RULE_REF, written before any number was seen) and the order under every other reference
is reported next to it.

Reading and scoring are those of experiments/f9_final.py: `check_forecast` (the forecasts on the standard test
indices, symmetrised, finite and positive definite), the realised matrices `standard_series(name).cov` on those
indices with no rescaling, `spdcov.evaluate.loss_qlike` (Stein) and `loss_frobenius`, the circular block bootstrap
`boot_index` / `boot_means` (blocks of max(10, 5 x windows per day), 2000 resamples, seed 0) and `compare`
(ratio of means - 1, its interval, Diebold-Mariano, folds won). The pooled figure is `fold_rel` and `pooled` of
experiments/r3_rob_common.py (the same definition as experiments/r3_eig_common.py): per series and fold
(mean loss of A in the fold - mean loss of B in the fold) / mean loss of B over the series, averaged over folds and
then over series; interval from 5000 resamples of the folds, seed 0, a resampled fold taken in all series together.

Only the eleven development names are accepted. One process, no random numbers except the two bootstraps.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.f9_final import boot_index, boot_means, compare
from experiments.f9_score import SEED, check_forecast
from experiments.r3_rob_common import fold_rel, pooled
from spdcov import evaluate as ev
from spdcov.data import forecast_path, standard_folds, standard_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r3_avg"
DEV = ["v2_daily", "v2_half", "v2_w70", "v2_six35", "tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35",
       "tick_six15"]
COMPONENTS = ("r3_rob_slot", "r3_eig_aj", "fin_riem_ar_xs")
CANDIDATES = {
    "rob+eig": ("r3_rob_slot", "r3_eig_aj"),
    "rob+riem": ("r3_rob_slot", "fin_riem_ar_xs"),
    "rob+eig+riem": ("r3_rob_slot", "r3_eig_aj", "fin_riem_ar_xs"),
}
CLASSICAL = ("base_har_arith", "base_har_wins99")
REFS = ("r3_rob_slot", "fin_riem_ar_xs", "r3_eig_aj") + CLASSICAL
SINGLE = COMPONENTS + CLASSICAL
RULE_REF = "r3_rob_slot"   # the reference of the pooled loss that decides (see the docstring)
RULE_MIN_SERIES = 8
LOSSES = ("qlike", "frobenius")
LOSS_NAME = {"qlike": "Stein", "frobenius": "Frobenius"}
N_BOOT = 2000
EIG_VARIANT = "H_asset+jd_hl3"   # the development variant that r3_eig_aj freezes (experiments/r3_eig_dev.py)
FINAL_MODEL = "r3_avg"


def primary_classical(n: int) -> str:
    """The plan's classical reference: base_har_arith for 18 assets, base_har_wins99 for six."""
    return "base_har_wins99" if n <= 6 else "base_har_arith"


def check_names(configs: list[str]) -> None:
    bad = [c for c in configs if c not in DEV]
    if bad:
        raise SystemExit(f"not a development name: {' '.join(bad)} (this script accepts only {' '.join(DEV)})")


def missing_files(configs: list[str]) -> list[str]:
    return [f"{c}/{m}" for c in configs for m in SINGLE if not forecast_path(c, m).exists()]


def load_model(config: str, model: str, cov: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The forecasts of a stored model on the test indices, read and checked as experiments/f9_final.load does."""
    with np.load(forecast_path(config, model)) as z:
        ft, why = check_forecast(z["F"], cov, idx)
    if ft is None:
        raise SystemExit(f"{config}/{model}: {why}")
    return ft


def losses(f: np.ndarray, c: np.ndarray) -> dict:
    return {"qlike": ev.loss_qlike(f, c), "frobenius": ev.loss_frobenius(f, c)}


def stored_scores(config: str) -> dict:
    """Mean losses of the single models in the existing score files: {model: {loss: (value, file)}}."""
    out: dict = {}
    p = ROOT / "results" / "f9_scores" / "final" / config / "models.csv"
    if p.exists():
        d = pd.read_csv(p).set_index("model")
        for m in ("fin_riem_ar_xs",) + CLASSICAL:
            if m in d.index:
                out[m] = {k: (float(d.loc[m, k]), str(p.relative_to(ROOT))) for k in LOSSES}
    p = ROOT / "results" / "r3_robust" / "final" / f"{config}.json"
    if p.exists():
        s = json.loads(p.read_text())["scores"].get("r3_rob_slot")
        if s:
            out["r3_rob_slot"] = {k: (float(s[k]), str(p.relative_to(ROOT))) for k in LOSSES}
    p = ROOT / "results" / "r3_eigframe" / "dev" / config / f"{EIG_VARIANT}.npz"
    if p.exists():
        with np.load(p) as z:
            out["r3_eig_aj"] = {k: (float(z[k].mean()), str(p.relative_to(ROOT))) for k in LOSSES if k in z.files}
    return out


# ---------------------------------------------------------------- one series

def run_config(config: str, log=print) -> dict:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = ev.test_index(folds)
    c = series.cov[idx]
    n, per_day = int(series.cov.shape[-1]), int(series.per_day)
    block = max(10, 5 * per_day)
    fold_pos = [np.flatnonzero(np.isin(idx, f.test)) for f in folds]
    f = {m: load_model(config, m, series.cov, idx) for m in SINGLE}
    for name, parts in CANDIDATES.items():
        f[name] = sum(f[m] for m in parts) / len(parts)
        if np.linalg.eigvalsh(f[name])[:, 0].min() <= 0:
            raise SystemExit(f"{config}/{name}: an averaged forecast is not positive definite")
    per_obs = {m: losses(x, c) for m, x in f.items()}
    bi = boot_index(len(idx), block, N_BOOT)
    bm = {m: {k: boot_means(per_obs[m][k], bi) for k in LOSSES} for m in per_obs}
    refs = {**{r: r for r in REFS}, "classical": primary_classical(n)}

    models = {}
    for m in per_obs:
        models[m] = {}
        for k in LOSSES:
            lo, hi = np.quantile(bm[m][k], [0.025, 0.975])
            models[m][k] = {"mean": float(per_obs[m][k].mean()), "ci95_lo": float(lo), "ci95_hi": float(hi),
                            "by_fold": [float(per_obs[m][k][p].mean()) for p in fold_pos]}
    pairs, frel = {}, {}
    for a in list(CANDIDATES) + list(COMPONENTS):
        for label, b in refs.items():
            if a == b:
                continue
            for k in LOSSES:
                key = f"{a}|{label}|{k}"
                pairs[key] = {"A": a, "B": b, "B_label": label, "loss": k,
                              **compare(per_obs[a][k], per_obs[b][k], bm[a][k], bm[b][k], fold_pos)}
                frel[key] = fold_rel(per_obs[a][k], per_obs[b][k], fold_pos).tolist()

    stored, checks = stored_scores(config), []
    for m in SINGLE:
        for k in LOSSES:
            mine = models[m][k]["mean"]
            ref = stored.get(m, {}).get(k)
            checks.append({"config": config, "model": m, "loss": LOSS_NAME[k], "this_script": mine,
                           "score_file_value": ref[0] if ref else np.nan, "score_file": ref[1] if ref else "(no score file)",
                           "abs_diff": abs(mine - ref[0]) if ref else np.nan,
                           "rel_diff": abs(mine / ref[0] - 1.0) if ref else np.nan})
    log(f"{config}: n = {n}, {per_day} per day, {len(folds)} folds, {len(idx)} test windows, {time.time() - t0:.0f}s  "
        + "  ".join(f"{m} {models[m]['qlike']['mean']:.4f}" for m in list(COMPONENTS) + list(CANDIDATES)))
    return {"config": config, "n_assets": n, "windows_per_day": per_day, "n_folds": len(folds), "n_test": int(len(idx)), "block": block,
            "test_first_date": str(series.dates[series.day[idx[0]]]), "test_last_date": str(series.dates[series.day[idx[-1]]]),
            "classical": refs["classical"], "models": models, "pairs": pairs, "fold_rel": frel, "checks": checks}


# ---------------------------------------------------------------- pooled figures and the rule

def pool(res: dict, a: str, label: str, k: str) -> dict:
    """Pooled fold-level relative loss of A against the reference `label` over the series of res."""
    key = f"{a}|{label}|{k}"
    rel = [res[c]["fold_rel"][key] for c in res if key in res[c]["fold_rel"]]
    f = max(len(r) for r in rel)
    x = np.full((len(rel), f), np.nan)
    for i, r in enumerate(rel):
        x[i, : len(r)] = r
    out = pooled(x)
    out["series"] = len(rel)
    out["series_A_better"] = int(sum(res[c]["pairs"][key]["loss_A"] < res[c]["pairs"][key]["loss_B"] for c in res if key in res[c]["pairs"]))
    return out


def decide(res: dict) -> dict:
    labels = list(REFS) + ["classical"]
    pooled_all = {a: {lab: {k: pool(res, a, lab, k) for k in LOSSES} for lab in labels if lab != a}
                  for a in list(CANDIDATES) + list(COMPONENTS)}
    order = {lab: sorted(CANDIDATES, key=lambda a: pooled_all[a][lab]["qlike"]["mean"]) for lab in labels}
    chosen = order[RULE_REF][0]
    count = pooled_all[chosen][RULE_REF]["qlike"]["series_A_better"]
    below_both = {a: int(sum(res[c]["models"][a]["qlike"]["mean"] < min(res[c]["models"]["fin_riem_ar_xs"]["qlike"]["mean"],
                                                                         res[c]["models"][res[c]["classical"]]["qlike"]["mean"])
                             for c in res)) for a in list(CANDIDATES) + list(COMPONENTS)}
    return {"rule_reference": RULE_REF, "pooled": pooled_all, "order_by_reference": order,
            "same_first_under_every_reference": len({o[0] for o in order.values()}) == 1,
            "chosen": chosen, "components": list(CANDIDATES[chosen]), "series_better_than_r3_rob_slot": count,
            "n_series": len(res), "r3_avg": bool(count >= RULE_MIN_SERIES), "below_both_references": below_both}


# ---------------------------------------------------------------- the summary

def pct(x: float, d: int = 1) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.{d}f}%"


def cell(r: dict) -> str:
    return f"{pct(r['rel'])} [{pct(r['ci95_lo'])}, {pct(r['ci95_hi'])}] ({r['folds_A_better']}/{r['n_folds']})"


def pcell(p: dict, d: int = 2) -> str:
    return f"{pct(p['mean'], d)} [{pct(p['lo'], d)}, {pct(p['hi'], d)}] ({p['series_A_better']}/{p['series']})"


def write_summary(res: dict, dec: dict, final_check: dict | None) -> None:
    cands, labels = list(CANDIDATES), list(REFS) + ["classical"]
    chosen, P = dec["chosen"], dec["pooled"]
    desc = {a: "mean of " + ", ".join(f"`{m}`" for m in CANDIDATES[a]) for a in cands}
    checks = pd.DataFrame([r for c in res for r in res[c]["checks"]])
    have = checks.dropna(subset=["abs_diff"])
    L = ["# Round three, amendment A7: one averaged model", "",
         "Development names only (`" + "`, `".join(res) + "`). Stored forecasts were read; no model was fitted. No `hold_*`, `pre_*`, "
         "`pre17_*` or `wide_*` name was loaded and no forecast folder of such a name was listed or opened.", "",
         "## 1. Result", ""]
    p = P[chosen][RULE_REF]["qlike"]
    L.append(f"- **Chosen by the rule: `{chosen}`**, the {desc[chosen]} (equal weights, arithmetic). Its pooled fold-level Stein loss "
             f"is the lowest of the three: {pct(p['mean'], 2)} [{pct(p['lo'], 2)}, {pct(p['hi'], 2)}] against `r3_rob_slot`.")
    if dec["r3_avg"]:
        L.append(f"- It has a lower mean Stein loss than `r3_rob_slot` on **{dec['series_better_than_r3_rob_slot']} of {dec['n_series']}** "
                 f"development series (the rule asks for {RULE_MIN_SERIES}), so **it is `r3_avg`** and goes to the test, reported apart "
                 "from the three ideas and marked as chosen on development data only.")
    else:
        L.append(f"- It has a lower mean Stein loss than `r3_rob_slot` on only **{dec['series_better_than_r3_rob_slot']} of {dec['n_series']}** "
                 f"development series (the rule asks for {RULE_MIN_SERIES}), so **there is no `r3_avg`**.")
    key = f"{chosen}|{RULE_REF}|qlike"
    rels = {c: res[c]["pairs"][key] for c in res}
    excl = [c for c, r in rels.items() if r["ci95_hi"] < 0]
    worse = [c for c, r in rels.items() if r["rel"] >= 0]
    L.append(f"- By series the difference to `r3_rob_slot` runs from {pct(min(r['rel'] for r in rels.values()))} to "
             f"{pct(max(r['rel'] for r in rels.values()))}. The per-series 95% interval excludes zero on {len(excl)} of {len(rels)} series"
             + (" (" + ", ".join(excl) + ")" if excl else "") + "; on the others the gain is inside the noise of that series"
             + ("; the average is worse on " + ", ".join(f"{c} ({pct(rels[c]['rel'])})" for c in worse) if worse else "")
             + ". The pooled interval is the evidence, not the single series.")
    others = [a for a in dec["order_by_reference"][RULE_REF] if a != chosen]
    L.append("- The other two: " + "; ".join(
        f"`{a}` {pct(P[a][RULE_REF]['qlike']['mean'], 2)} [{pct(P[a][RULE_REF]['qlike']['lo'], 2)}, {pct(P[a][RULE_REF]['qlike']['hi'], 2)}], "
        f"better than `r3_rob_slot` on {P[a][RULE_REF]['qlike']['series_A_better']} of {P[a][RULE_REF]['qlike']['series']} series" for a in others) + ".")
    if dec["same_first_under_every_reference"]:
        L.append("- The pooled loss needs a reference. The choice uses `r3_rob_slot` (fixed in the script before the run); the same "
                 "candidate is first under each of the other references (table 2).")
    else:
        L.append("- The pooled loss needs a reference. The choice uses `r3_rob_slot` (fixed in the script before the run); **the first "
                 "candidate is not the same under every reference**: " + "; ".join(f"{lab}: {' < '.join(o)}" for lab, o in dec["order_by_reference"].items()) + ".")
    d01 = P[chosen][RULE_REF]["qlike"]["mean"] - P[others[0]][RULE_REF]["qlike"]["mean"]
    L.append(f"- The margin between the first and the second candidate is {abs(100 * d01):.2f} points of pooled Stein loss; see section 5 "
             "for how that compares with the fold-to-fold noise.")
    pf = P[chosen][RULE_REF]["frobenius"]
    L.append(f"- Frobenius loss of the chosen candidate against `r3_rob_slot`, pooled: {pct(pf['mean'], 2)} [{pct(pf['lo'], 2)}, {pct(pf['hi'], 2)}], "
             f"lower on {pf['series_A_better']} of {pf['series']} series.")
    if dec["r3_avg"]:
        L += ["", "Frozen script (reads the stored component forecasts of a name, loads no series):", "",
              "```", ".venv/bin/python -W ignore -m experiments.r3_avg_final --configs <name> [<name> ...]", "```"]
    L += ["", "## 2. The three candidates, pooled over the eleven series", "",
          "Pooled fold-level relative loss (negative: the candidate is better) with the 95% interval from a bootstrap over folds, and in "
          "brackets the number of series on which the candidate has the lower mean loss. `classical` is the plan's reference: "
          "`base_har_arith` on the 18-asset series, `base_har_wins99` on the six-asset ones. `both`: series with mean Stein loss below "
          "`fin_riem_ar_xs` and below the classical reference.", ""]
    for k in LOSSES:
        L += [f"{LOSS_NAME[k]} loss:", "", "| candidate | " + " | ".join(f"vs {lab}" for lab in labels) + (" | both |" if k == "qlike" else " |"),
              "|---|" + "---|" * (len(labels) + (1 if k == "qlike" else 0))]
        for a in dec["order_by_reference"][RULE_REF]:
            L.append(f"| {a}{' (chosen)' if a == chosen else ''} | " + " | ".join(pcell(P[a][lab][k]) for lab in labels)
                     + (f" | {dec['below_both_references'][a]}/{dec['n_series']} |" if k == "qlike" else " |"))
        for a in COMPONENTS:
            L.append(f"| {a} (single model) | " + " | ".join(pcell(P[a][lab][k]) if lab != a else "" for lab in labels)
                     + (f" | {dec['below_both_references'][a]}/{dec['n_series']} |" if k == "qlike" else " |"))
        L.append("")
    L += ["Order of the candidates by pooled Stein loss under each reference (best first): "
          + "; ".join(f"{lab}: {', '.join(o)}" for lab, o in dec["order_by_reference"].items()) + ".", "",
          "## 3. Mean Stein loss by series", "",
          "| series | test windows | " + " | ".join(SINGLE) + " | " + " | ".join(cands) + " | lowest of the three candidates |",
          "|---|---|" + "---|" * (len(SINGLE) + len(cands) + 1)]
    for c, r in res.items():
        best = min(cands, key=lambda a: r["models"][a]["qlike"]["mean"])
        L.append(f"| {c} | {r['n_test']} | " + " | ".join(f"{r['models'][m]['qlike']['mean']:.4f}" for m in list(SINGLE) + cands) + f" | {best} |")
    L += ["", "## 4. Each candidate against each reference, by series", "",
          "`rel` = mean loss of the candidate / mean loss of the reference - 1 with the 95% circular block-bootstrap interval of the ratio "
          "of means (blocks of max(10, 5 x windows per day), 2000 resamples, seed 0) and the folds won out of 15, as in "
          "`experiments/f9_final.py`. The 95% interval of the mean loss itself is in `per_series.csv`; Diebold-Mariano statistics are in "
          "`pairs.csv`.", ""]
    for k in LOSSES:
        for a in dec["order_by_reference"][RULE_REF]:
            L += [f"### {LOSS_NAME[k]} loss, `{a}` ({desc[a]})", "",
                  "| series | loss | " + " | ".join(f"vs {b}" for b in REFS) + " |", "|---|---|" + "---|" * len(REFS)]
            for c, r in res.items():
                v = r["models"][a][k]["mean"]
                L.append(f"| {c} | {v:.4f} | " if k == "qlike" else f"| {c} | {v:.4g} | ")
                L[-1] += " | ".join(cell(r["pairs"][f"{a}|{b}|{k}"]) for b in REFS) + " |"
            L.append(f"| pooled (fold level) | | " + " | ".join(pcell(P[a][b][k]) for b in REFS) + " |")
            L.append("")
    L += ["## 5. How much the choice among the three means", ""]
    L += ["The three candidates share `r3_rob_slot`. The table gives the "
          "pooled difference between the chosen candidate and each of the others, computed from the same fold-level figures "
          "(reference `r3_rob_slot`; difference of the two pooled figures, interval from the same 5000 resamples of the folds).", "",
          "| chosen minus | pooled Stein difference [95%] | series with the chosen one lower |", "|---|---|---|"]
    for a in others:
        d = dec["between"][a]
        L.append(f"| {a} | {100 * d['mean']:+.2f} points [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}] | {d['series_chosen_lower']}/{dec['n_series']} |")
    L += ["", "The rule takes the lowest pooled figure whatever the margin. Where an interval above includes zero, the order of those two "
          "candidates is inside the fold-to-fold noise: the data do not separate them, and the rule's choice between them carries no "
          "evidence that one is better.", ""]
    L += ["## 6. Checks", ""]
    if len(have):
        worst = have.loc[have["abs_diff"].idxmax() if have["abs_diff"].max() == 0 else have["rel_diff"].idxmax()]
        L.append(f"- Single-model losses against the existing score files ({len(have)} figures: five models, two losses, {len(res)} series; "
                 "`results/f9_scores/final/<series>/models.csv` for `fin_riem_ar_xs` and the two classical models, "
                 "`results/r3_robust/final/<series>.json` for `r3_rob_slot`, the per-window losses "
                 f"`results/r3_eigframe/dev/<series>/{EIG_VARIANT}.npz` for `r3_eig_aj`): "
                 + ("the largest difference is exactly 0: every figure is equal to the stored one to the last digit."
                    if worst["abs_diff"] == 0 else
                    f"largest relative difference {worst['rel_diff']:.2e} ({worst['model']}, {worst['config']}, {worst['loss']}: "
                    f"{worst['this_script']:.10g} here, {worst['score_file_value']:.10g} in the file); largest for Stein loss "
                    f"{have[have.loss == 'Stein']['rel_diff'].max():.2e}.") + " All figures: `single_model_check.csv`.")
    lack = checks[checks["abs_diff"].isna()]
    if len(lack):
        L.append("- No score file was found for: " + ", ".join(sorted({f"{r.model} on {r.config}" for r in lack.itertuples()})) + ".")
    pub = [("r3_rob_slot", "fin_riem_ar_xs", "-3.70 [-5.72, -1.97] (`results/r3_robust/SUMMARY.md`)"),
           ("r3_rob_slot", "base_har_wins99", "-5.68 [-6.89, -4.32] (the same)"),
           ("r3_rob_slot", "classical", "-9.12 [-10.56, -7.74] (the same)"),
           ("r3_eig_aj", "fin_riem_ar_xs", "-1.6 [-5.2, +1.2] (`results/r3_eigframe/SUMMARY.md`)"),
           ("r3_eig_aj", "base_har_wins99", "-3.7 [-5.4, -2.4] (the same)"),
           ("r3_eig_aj", "classical", "-7.2 [-8.8, -5.9] (the same)")]
    L.append("- The pooled figure of the single models, computed here from the forecast files, against the published ones: "
             + "; ".join(f"`{a}` vs {b} {pct(P[a][b]['qlike']['mean'], 2)} [{pct(P[a][b]['qlike']['lo'], 2)}, {pct(P[a][b]['qlike']['hi'], 2)}], "
                         f"published {t}" for a, b, t in pub) + ".")
    if final_check is not None:
        L.append(f"- `experiments/r3_avg_final.py` was run on the eleven development names and wrote `results/forecasts/<name>/{FINAL_MODEL}.npz` "
                 f"and `.json`. Read back through the scorer's `check_forecast`, the files give the losses of `{final_check['candidate']}` of "
                 f"section 3 with a largest relative difference of {final_check['max_rel_diff_qlike']:.1e} (Stein) and "
                 f"{final_check['max_rel_diff_frobenius']:.1e} (Frobenius); largest element-wise difference between the file and the "
                 f"candidate's forecast, relative to the largest element, {final_check['max_rel_elem_diff']:.1e}. Outside the test indices "
                 f"the file is NaN wherever a component is NaN ({final_check['rows_some_missing']} rows over the eleven names where only "
                 "some components have a forecast). `experiments.f9_score.load_forecasts` on the folder of "
                 f"`{final_check['pickup_config']}` returns `{FINAL_MODEL}` among its valid models: {final_check['picked_up']}. "
                 "No lookahead: the script loads no series, and its averaging function on synthetic arrays leaves every row up to a cut "
                 f"bit-identical when all later rows of both components are replaced: {final_check['lookahead_rows_identical']}. "
                 f"A name without component files is reported and gives a non-zero exit: {final_check.get('missing_name_fails', 'not run')}.")
    elif dec["r3_avg"]:
        L.append("- The frozen script has not been checked yet (`--check-final`).")
    L += ["", "## 7. What was run", "",
          f"- `python -m experiments.r3_avg_dev` on the instance, one process: the five stored models and the three averages on the "
          f"standard folds ({next(iter(res.values()))['n_folds']} folds, test windows {next(iter(res.values()))['test_first_date']} to "
          f"{next(iter(res.values()))['test_last_date']}). Three combinations were computed, all reported here; no other combination, "
          "weight or kind of mean was computed, before or after. Bootstrap seeds 0.",
          "- The average is taken on the forecasts as stored (after the symmetrisation of the scorer); a mean of positive definite "
          "matrices is positive definite, and this was checked on every test window."]
    if dec["r3_avg"]:
        L.append("- `python -m experiments.r3_avg_final --configs <the eleven development names>`, then `python -m experiments.r3_avg_dev --check-final`.")
    L += ["", "## 8. Not checked", "",
          "- Nothing was run, listed or opened on the validation or test names. Whether the component forecast files exist there, and "
          "whether the frozen script runs on them, was not looked at; the script needs only the component files of a name "
          "(" + ", ".join(f"`{m}.npz`" for m in CANDIDATES[chosen]) + ").",
          "- The components were selected on these same development series (about 150 variants for `r3_rob_slot`, 176 for `r3_eig_aj`), "
          "and the average is chosen on them as well: the development figures of the average are optimistic and the intervals do "
          "not account for either selection. The rule does not use the validation names, so there is no out-of-sample figure "
          "for the average before the test.",
          "- The pooled intervals resample folds jointly across series (15 folds); the per-series intervals treat each series alone.",
          "- Equal weights only, by the rule. Whether other weights, a geometric or log-Euclidean mean, or the pair "
          "(`r3_eig_aj`, `fin_riem_ar_xs`) alone would do better was not computed.",
          "- Equivariance of the average was not tested. The arithmetic mean commutes with every congruence, so the average is as "
          "equivariant as its least equivariant component and no more"
          + (" (`r3_eig_aj`: changes of units and permutations only, by its summary)." if "r3_eig_aj" in CANDIDATES[chosen] else "."),
          "- The Frobenius figures are dominated by a few windows on several series (see the components' summaries); they are reported, "
          "not used by the rule.",
          "- The scorer `experiments/f9_final.py` reads fixed lists (`base_*`, `fin_*`, `ae_final_*`) and will not show `r3_avg` or any "
          "`r3_*` model; `experiments/f9_score.py` reads every file of a folder and does. Neither was run here (they write outside "
          "this folder).", "",
          "## 9. Files", "",
          "- `dev.json`: every figure (per series: models, pairs, fold-level relative losses; pooled; the decision).",
          "- `per_series.csv`: mean loss and its interval by series and model; `pairs.csv`: every candidate and component against every "
          "reference by series; `pooled.csv`; `single_model_check.csv`" + ("; `final_check.json`." if final_check is not None else "."),
          "- Code: `experiments/r3_avg_dev.py`" + (", `experiments/r3_avg_final.py`." if dec["r3_avg"] else "."), ""]
    (OUT / "SUMMARY.md").write_text("\n".join(L))


def between(res: dict, chosen: str, other: str, n_boot: int = 5000) -> dict:
    """Difference of the pooled Stein figures (reference RULE_REF) of two candidates, with the bootstrap over folds
    of r3_rob_common.pooled applied to the difference of their fold-level figures (same resamples, seed 0)."""
    x = np.array([np.array(res[c]["fold_rel"][f"{chosen}|{RULE_REF}|qlike"]) - np.array(res[c]["fold_rel"][f"{other}|{RULE_REF}|qlike"])
                  for c in res])
    p = pooled(x, n_boot=n_boot)
    p["series_chosen_lower"] = int(sum(res[c]["models"][chosen]["qlike"]["mean"] < res[c]["models"][other]["qlike"]["mean"] for c in res))
    return p


def write_tables(res: dict, dec: dict) -> None:
    rows = [{"config": c, "model": m, "loss": LOSS_NAME[k], "mean": v[k]["mean"], "ci95_lo": v[k]["ci95_lo"], "ci95_hi": v[k]["ci95_hi"],
             "n_test": r["n_test"]} for c, r in res.items() for m, v in r["models"].items() for k in LOSSES]
    pd.DataFrame(rows).to_csv(OUT / "per_series.csv", index=False)
    rows = [{"config": c, **{**p, "loss": LOSS_NAME[p["loss"]]}} for c, r in res.items() for p in r["pairs"].values()]
    pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)
    rows = [{"A": a, "reference": lab, "loss": LOSS_NAME[k], **p} for a, d in dec["pooled"].items() for lab, e in d.items() for k, p in e.items()]
    pd.DataFrame(rows).to_csv(OUT / "pooled.csv", index=False)
    pd.DataFrame([x for r in res.values() for x in r["checks"]]).to_csv(OUT / "single_model_check.csv", index=False)


# ---------------------------------------------------------------- the frozen script's files

def check_final(res: dict, dec: dict) -> dict:
    """Read results/forecasts/<name>/r3_avg.npz on the development names as the scorer does and compare with the
    chosen candidate."""
    from experiments.f9_score import load_forecasts
    cand = dec["chosen"]
    out = {"candidate": cand, "by_config": {}, "rows_some_missing": 0}
    for c in res:
        series = standard_series(c)
        idx = ev.test_index(standard_folds(series))
        ft = load_model(c, FINAL_MODEL, series.cov, idx)
        ref = sum(load_model(c, m, series.cov, idx) for m in CANDIDATES[cand]) / len(CANDIDATES[cand])
        ls = losses(ft, series.cov[idx])
        meta = json.loads(forecast_path(c, FINAL_MODEL).with_suffix(".json").read_text())
        out["rows_some_missing"] += int(meta.get("rows_some_components_missing", 0))
        out["by_config"][c] = {
            **{k: float(ls[k].mean()) for k in LOSSES},
            **{f"rel_diff_{k}": float(abs(ls[k].mean() / res[c]["models"][cand][k]["mean"] - 1.0)) for k in LOSSES},
            "rel_elem_diff": float((np.abs(ft - ref).max((1, 2)) / np.abs(ref).max((1, 2))).max()),
            "components_in_meta": meta.get("components")}
        if list(meta.get("components", [])) != list(CANDIDATES[cand]):
            raise SystemExit(f"{c}: the file's components {meta.get('components')} are not those of {cand}")
    for k in LOSSES:
        out[f"max_rel_diff_{k}"] = max(v[f"rel_diff_{k}"] for v in out["by_config"].values())
    out["max_rel_elem_diff"] = max(v["rel_elem_diff"] for v in out["by_config"].values())
    c = "v2_daily"
    series = standard_series(c)
    good, _ = load_forecasts(forecast_path(c, FINAL_MODEL).parent, series.cov, ev.test_index(standard_folds(series)))
    out["pickup_config"], out["picked_up"] = c, bool(FINAL_MODEL in good)

    # the frozen script's own constants and its averaging function: row-wise, so no row depends on a later one
    from experiments import r3_avg_final as fin
    if tuple(fin.COMPONENTS) != tuple(CANDIDATES[cand]) or fin.MODEL != FINAL_MODEL:
        raise SystemExit("experiments/r3_avg_final.py does not average the chosen candidate")
    try:
        fin.run_config("zz_r3_avg_no_such_name", save=False)
        out["missing_name_fails"] = False
    except FileNotFoundError:
        out["missing_name_fails"] = True
    rng = np.random.default_rng(0)
    t, n, cut = 60, 5, 40
    parts = []
    for _ in fin.COMPONENTS:
        x = rng.standard_normal((t, n, 2 * n))
        p = x @ x.transpose(0, 2, 1)
        p[:7] = np.nan
        parts.append(p)
    a, _ = fin.average(parts)
    later = []
    for p in parts:
        x = rng.standard_normal((t, n, 2 * n))
        q = p.copy()
        q[cut + 1:] = (x @ x.transpose(0, 2, 1))[cut + 1:]
        later.append(q)
    b, _ = fin.average(later)
    out["lookahead_rows_identical"] = bool(np.array_equal(a[: cut + 1], b[: cut + 1], equal_nan=True) and not np.array_equal(a[cut + 1:], b[cut + 1:]))
    out["synthetic_mean_exact"] = bool(np.allclose(a[7:], 0.5 * (parts[0][7:] + parts[1][7:]), rtol=1e-14, atol=0) and np.isnan(a[:7]).all()) \
        if len(parts) == 2 else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-final", action="store_true")
    args = ap.parse_args()
    check_names(DEV)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.check_final:
        stored = json.loads((OUT / "dev.json").read_text())
        res, dec = stored["series"], stored["decision"]
        if not dec["r3_avg"]:
            raise SystemExit("the rule gave no r3_avg: nothing to check")
        fc = check_final(res, dec)
        (OUT / "final_check.json").write_text(json.dumps(fc, indent=1))
        write_summary(res, dec, fc)
        print(json.dumps({k: v for k, v in fc.items() if k != "by_config"}, indent=1))
        return
    miss = missing_files(DEV)
    if miss:
        (OUT / "MISSING.txt").write_text("\n".join(miss) + "\n")
        raise SystemExit("missing forecast files, nothing computed: " + " ".join(miss))
    res = {c: run_config(c, log=lambda s: print(s, flush=True)) for c in DEV}
    dec = decide(res)
    dec["between"] = {a: between(res, dec["chosen"], a) for a in CANDIDATES if a != dec["chosen"]}
    (OUT / "dev.json").write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                                              "candidates": {k: list(v) for k, v in CANDIDATES.items()}, "rule_reference": RULE_REF,
                                              "bootstrap": {"per_series": {"kind": "circular block", "n_boot": N_BOOT, "seed": SEED},
                                                            "pooled": {"kind": "folds", "n_boot": 5000, "seed": 0}},
                                              "series": res, "decision": dec}, indent=1))
    write_tables(res, dec)
    fc = json.loads((OUT / "final_check.json").read_text()) if (OUT / "final_check.json").exists() else None
    write_summary(res, dec, fc)
    for lab, o in dec["order_by_reference"].items():
        print(f"order by pooled Stein loss vs {lab}: " + "  ".join(f"{a} {100 * dec['pooled'][a][lab]['qlike']['mean']:+.2f}" for a in o))
    print(f"chosen: {dec['chosen']}; better than r3_rob_slot on {dec['series_better_than_r3_rob_slot']}/{dec['n_series']} series; "
          f"r3_avg: {dec['r3_avg']}")


if __name__ == "__main__":
    main()
