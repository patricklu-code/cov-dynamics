"""f9_final: score the fixed model lists and the pre-registered forecast comparisons of results/CONFIRMATION_PLAN.md.

    py -m experiments.f9_final --configs <name ...> [--n-boot 2000] [--mcs-reps 1000]

`--configs` takes any name accepted by spdcov.data.standard_series. Only the fixed lists are read from
results/forecasts/<config>/: `base_*` of experiments/f0_final.py (the names in its MODELS), `fin_*` of
experiments/f1_final.py and every `ae_final_*` file. A family with no file is reported as missing; a question that
needs a missing model is reported as "missing" and is not an error. The script is idempotent: every run recomputes
the configurations named and rebuilds the group files from all configurations scored so far, so it can be rerun as
the families arrive.

Per configuration, in results/f9_scores/final/<config>/:
    models.csv        per model: mean Stein and Frobenius loss with circular-block-bootstrap 95% intervals, the
                      affine-invariant and log-Euclidean distances (for reference, not for ranking), the realized
                      annualised volatility of the global minimum variance portfolio, membership of the model
                      confidence set at 10% under Stein and under Frobenius loss, the number of folds in which the
                      model has the lowest loss of all models scored
    per_fold.csv      mean loss by fold for every model
    questions.csv     questions 1 to 5 as rows (below)
    leave_one_out.csv Stein loss with one asset left out in turn, for the pair of question 3
    top_windows.csv   the ten test windows that contribute most to each loss difference of the question rows
    summary.json      settings, families present and missing, files skipped and why

Per group (development, v2, tick, hold), in results/f9_scores/final/:
    <group>.md        the questions, one table across configurations per question; the model tables; the
                      leave-one-out tables and the top windows of question 3
    <group>_q1.csv ... <group>_q5.csv, <group>_models.csv, <group>_leave_one_out.csv

Question rows. `rel` = mean loss of A / mean loss of B - 1 (negative: A is better). Interval: 95% percentile
interval of the ratio of the bootstrap means minus 1 (circular blocks of max(10, 5 * windows per day) windows,
2000 resamples, seed 0; the same resamples for every model and pair of a configuration). DM: Diebold-Mariano with
the Newey-West variance and the small-sample correction of spdcov.evaluate.diebold_mariano; p two-sided.
`folds_A_better`: folds in which A has the lower mean loss. P-values are reported for these rows only.

    q1  A = fin_riem_ar, B = fin_le_ar, Stein and Frobenius.
        Prediction: within 2% either way. Inside if |rel| <= 2%.
    q2  A = fin_euc_ar, B = fin_riem_ar. Prediction (Stein): the Euclidean model is worse by more than 10% in
        every configuration. Inside if rel > 10%. Frobenius is reported without a prediction.
    q3  A = fin_riem_ar_xs, B = (a) and (b) of experiments.f0_final.references for the class of the configuration.
        Prediction (Stein): against (b) the geometric model is better by 0% to 3%: inside if -3% <= rel <= 0.
        Against (a) the same, unless the period contains single-asset extreme windows: outside this range the row
        says so and the leave-one-out table shows whether one asset carries the difference. Frobenius without a
        prediction. If another base_* model has a lower Stein loss in the configuration than both references, a
        row against it is added, marked `(post hoc)` and `in_plan` False: the references were fixed on development
        and are not changed, the extra row shows what a reference chosen on the test losses would give; it has the
        ratio and its interval but no test statistic or p-value (those are for the plan's questions). (This row
        was added to the scorer on 2026-11-28 after the classical list had been run on `tick_*`, where
        base_har_wins99 is ahead of the registered DCC references for six assets; no model or reference changed.)
    q4  six assets intraday: A = base_dcc, B = the fin_* model with the lowest mean Stein loss in the configuration
        (named in the row; chosen after the fact, which works against DCC) and B = fin_riem_ar_xs. Prediction: DCC
        stays within 3% of the best geometric design. Inside if rel <= 3%. The plan states it for 35-minute windows;
        rows for other six-asset windows are marked `in_plan` False. The DCC variant recommended for new data
        (base_dcc_wins99) is shown in the same way, also `in_plan` False.
    q5  A = fin_le_kf_xs, B = fin_riem_ar_xs. Prediction: within 3% under Stein loss (inside if |rel| <= 3%) and
        worse under Frobenius loss intraday (inside if rel > 0; no prediction for one window per day).

"Inside" compares the point estimate with the range; the interval and the test are next to it.

The portfolio variance uses the series without its shrinkage (experiments.f9_score.unshrunk); annualised volatility
is sqrt(mean variance * windows per day * 252), session hours only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import f0_final
from experiments.f9_score import MCS_SIZE, SEED, SESSIONS_PER_YEAR, check_forecast, group_of, model_confidence_set, unshrunk
from spdcov import evaluate as ev
from spdcov.data import standard_folds, standard_series

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "results" / "forecasts"
OUT = ROOT / "results" / "f9_scores" / "final"
FIN = ("fin_riem_ar", "fin_le_ar", "fin_euc_ar", "fin_riem_ar_xs", "fin_riem_ard_xs", "fin_le_kf_xs")
BASE = tuple(f0_final.MODELS)
FAMILIES = {"base": "base_", "fin": "fin_", "ae_final": "ae_final_"}
LOSSES = ("qlike", "frobenius")
LOSS_NAME = {"qlike": "Stein", "frobenius": "Frobenius"}
TOP = 10
GROUPS = ("development", "v2", "tick", "hold")


# ---------------------------------------------------------------- reading

def list_models(folder: Path) -> list[str]:
    """The fixed lists, in a fixed order: base_* and fin_* by their lists, then every ae_final_* file by name."""
    ae = sorted(p.stem for p in folder.glob("ae_final_*.npz")) if folder.exists() else []
    return list(BASE) + list(FIN) + ae


def load(folder: Path, cov: np.ndarray, idx: np.ndarray) -> tuple[dict, dict, dict]:
    """(forecasts on the test indices by model, files skipped with the reason, families -> present / missing)."""
    good, skipped = {}, {}
    for name in list_models(folder):
        path = folder / f"{name}.npz"
        if not path.exists():
            continue
        try:
            with np.load(path) as z:
                ft, why = check_forecast(z["F"], cov, idx)
        except Exception as e:  # noqa: BLE001
            ft, why = None, f"cannot read: {type(e).__name__}: {e}"
        if ft is None:
            skipped[name] = why
        else:
            good[name] = ft
    fam = {}
    for f, prefix in FAMILIES.items():
        have = [m for m in good if m.startswith(prefix)]
        expected = BASE if f == "base" else FIN if f == "fin" else None
        fam[f] = {"present": have, "missing": [] if expected is None else [m for m in expected if m not in good],
                  "status": "missing" if not have else "complete" if expected is None or len(have) == len(expected) else "partial"}
    return good, skipped, fam


# ---------------------------------------------------------------- statistics

def boot_index(t: int, block: int, n_boot: int, seed: int = SEED) -> np.ndarray:
    """(n_boot, t) indices of a circular block bootstrap."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block))
    starts = rng.integers(0, t, (n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(block)[None, None]) % t).reshape(n_boot, -1)[:, :t]


def boot_means(x: np.ndarray, bi: np.ndarray, chunk: int = 200) -> np.ndarray:
    """Bootstrap means of x (t,) for the resamples bi."""
    return np.concatenate([x[bi[a:a + chunk]].mean(1) for a in range(0, len(bi), chunk)])


def compare(a: np.ndarray, b: np.ndarray, ma: np.ndarray, mb: np.ndarray, fold_pos: list[np.ndarray]) -> dict:
    """A against B from per-window losses a, b and their bootstrap means ma, mb."""
    dm = ev.diebold_mariano(a, b)
    lo, hi = np.quantile(ma / mb - 1.0, [0.025, 0.975])
    wins = int(sum(a[p].mean() < b[p].mean() for p in fold_pos))
    return {"loss_A": float(a.mean()), "loss_B": float(b.mean()), "rel": float(a.mean() / b.mean() - 1.0), "ci95_lo": float(lo),
            "ci95_hi": float(hi), "dm_stat": float(dm["stat"]), "dm_p": float(dm["p"]), "folds_A_better": wins, "n_folds": len(fold_pos),
            "n": int(len(a))}


def top_windows(d: np.ndarray, series, idx: np.ndarray, k: int = TOP) -> list[dict]:
    """The k windows with the largest |d|, d the per-window loss difference A - B."""
    order = np.argsort(-np.abs(d))[:k]
    total = float(d.sum())
    return [{"rank": r + 1, "date": str(series.dates[series.day[idx[j]]]), "slot": int(series.slot[idx[j]]), "index": int(idx[j]),
             "diff": float(d[j]), "share_of_total_diff": float(d[j] / total) if total else np.nan,
             "diff_over_mean_abs": float(d[j] / np.abs(d).mean())} for r, j in enumerate(order)]


def leave_one_out(forecasts: dict, c: np.ndarray, roots: list[str], names: list[str]) -> list[dict]:
    """Mean Stein loss of each model with one asset removed from forecast and target, and with none removed."""
    n = c.shape[-1]
    rows = [{"left_out": "(none)", **{m: float(ev.loss_qlike(forecasts[m], c).mean()) for m in names}}]
    for i in range(n):
        keep = np.delete(np.arange(n), i)
        sub = np.ix_(np.arange(len(c)), keep, keep)
        rows.append({"left_out": roots[i], **{m: float(ev.loss_qlike(forecasts[m][sub], c[sub]).mean()) for m in names}})
    return rows


# ---------------------------------------------------------------- the questions

def inside(lo: float | None, hi: float | None, rel: float) -> str:
    return "inside" if (lo is None or rel >= lo) and (hi is None or rel <= hi) else "outside"


def question_specs(series, good: dict, per_obs: dict) -> list[dict]:
    """The comparisons to make for this configuration: question, A, B, loss, prediction text, range, notes."""
    n, per_day = series.cov.shape[-1], series.per_day
    cls = f0_final.config_class(n, per_day)
    ref_a, ref_b = f0_final.references(n, per_day)
    specs = []

    def add(q, a, b, loss, prediction, lo=None, hi=None, note="", in_plan=True, role=""):
        specs.append({"question": q, "A": a, "B": b, "loss": loss, "prediction": prediction, "lo": lo, "hi": hi, "note": note,
                      "in_plan": in_plan, "role": role})

    for loss in LOSSES:
        add("q1", "fin_riem_ar", "fin_le_ar", loss, "within 2% either way", -0.02, 0.02)
    add("q2", "fin_euc_ar", "fin_riem_ar", "qlike", "Euclidean worse by more than 10%", 0.10, None)
    add("q2", "fin_euc_ar", "fin_riem_ar", "frobenius", "", note="no prediction")
    for role, ref in (("a", ref_a), ("b", ref_b)):
        add("q3", "fin_riem_ar_xs", ref, "qlike",
            "geometric better by 0% to 3%" + (" unless the period has single-asset extreme windows" if role == "a" else ""),
            -0.03, 0.0, role=f"({role}) " + ("arithmetic centres" if role == "a" else "robust centre"))
        add("q3", "fin_riem_ar_xs", ref, "frobenius", "", note="no prediction", role=f"({role}) " + ("arithmetic centres" if role == "a" else "robust centre"))
    bases = [m for m in BASE if m in good]
    if bases:  # not a row of the plan: the references were fixed on development, this one is chosen on the test losses
        post = min(bases, key=lambda m: per_obs[m]["qlike"].mean())
        if post not in (ref_a, ref_b):
            add("q3", "fin_riem_ar_xs", post, "qlike", "", note="after the fact: the base_* model with the lowest Stein loss here; not a reference of the plan",
                in_plan=False, role="(post hoc)")
    if cls == "intraday6":
        fins = [m for m in FIN if m in good]
        best = min(fins, key=lambda m: per_obs[m]["qlike"].mean()) if fins else "fin_riem_ar_xs"
        plan = int(series.window) == 35
        for dcc, own in (("base_dcc", True), ("base_dcc_wins99", False)):
            pairs = [(best, "lowest Stein loss of fin_*")] + ([("fin_riem_ar_xs", "the design of question 3")] if best != "fin_riem_ar_xs" else [])
            for b, role in pairs:
                add("q4", dcc, b, "qlike", "DCC within 3% of the best geometric design", None, 0.03, in_plan=plan and own, role=role,
                    note="" if plan and own else ("not the plan's window length" if not plan else "the recommended variant, not the plan's DCC"))
    add("q5", "fin_le_kf_xs", "fin_riem_ar_xs", "qlike", "within 3%", -0.03, 0.03)
    if per_day > 1:
        add("q5", "fin_le_kf_xs", "fin_riem_ar_xs", "frobenius", "filter worse", 0.0, None)
    else:
        add("q5", "fin_le_kf_xs", "fin_riem_ar_xs", "frobenius", "", note="no prediction (one window per day)")
    return specs


# ---------------------------------------------------------------- one configuration

def score_config(config: str, folder: Path | None = None, out: Path | None = None, n_boot: int = 2000, mcs_reps: int = 1000,
                 series=None, folds=None, log=print) -> dict:
    t0 = time.time()
    folder = FORECASTS / config if folder is None else folder
    out = OUT / config if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    series = standard_series(config) if series is None else series
    folds = standard_folds(series) if folds is None else folds
    idx = ev.test_index(folds)
    c, c_raw = series.cov[idx], unshrunk(series)[idx]
    n, per_day = series.cov.shape[-1], series.per_day
    block = max(10, 5 * per_day)
    fold_pos = [np.flatnonzero(np.isin(idx, f.test)) for f in folds]
    good, skipped, fam = load(folder, series.cov, idx)
    names = list(good)
    ref_a, ref_b = f0_final.references(n, per_day)
    summary = {"config": config, "group": group_of(config), "series": series.name, "class": f0_final.config_class(n, per_day),
               "n_assets": n, "windows_per_day": per_day, "window_minutes": float(series.window), "n_test": int(len(idx)),
               "n_folds": len(folds), "test_first_date": str(series.dates[series.day[idx[0]]]),
               "test_last_date": str(series.dates[series.day[idx[-1]]]), "families": fam, "skipped_files": skipped,
               "reference_a": ref_a, "reference_b": ref_b, "models": names,
               "bootstrap": {"kind": "circular block", "block": block, "n_boot": n_boot, "seed": SEED},
               "mcs": {"size": MCS_SIZE, "method": "R (range)", "bootstrap": "stationary", "block": block, "reps": mcs_reps, "seed": SEED},
               "written": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    for stale in ("models.csv", "per_fold.csv", "questions.csv", "leave_one_out.csv", "top_windows.csv"):
        (out / stale).unlink(missing_ok=True)
    if not names:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        log(f"{config}: no forecast of the fixed lists in {folder}")
        return summary

    per_obs = {m: {"qlike": ev.loss_qlike(good[m], c), "frobenius": ev.loss_frobenius(good[m], c), "airm": ev.loss_airm(good[m], c),
                   "logeuclid": ev.loss_logeuclid(good[m], c), "gmv_var": ev.gmv_realized_variance(good[m], c_raw)} for m in names}
    bi = boot_index(len(idx), block, n_boot)
    bm_ = {m: {k: boot_means(per_obs[m][k], bi) for k in LOSSES} for m in names}

    # --- models
    mcs = {}
    for k in LOSSES:
        try:
            res = model_confidence_set(np.stack([per_obs[m][k] for m in names], 1), names, MCS_SIZE, block, mcs_reps, SEED)
            mcs[k] = {m: res[m]["in"] for m in names}
        except Exception as e:  # noqa: BLE001
            log(f"  {config}: model confidence set for {k} failed: {type(e).__name__}: {e}")
            mcs[k] = {m: None for m in names}
    fold_mean = {k: np.array([[per_obs[m][k][p].mean() for p in fold_pos] for m in names]) for k in LOSSES}  # (models, folds)
    best_ref = {k: min(names, key=lambda m: per_obs[m][k].mean()) for k in LOSSES}
    rows = []
    for j, m in enumerate(names):
        row = {"config": config, "model": m, "family": next(f for f, p in FAMILIES.items() if m.startswith(p)), "n_test": int(len(idx))}
        for k in LOSSES:
            lo, hi = np.quantile(bm_[m][k], [0.025, 0.975])
            row.update({k: float(per_obs[m][k].mean()), f"{k}_ci95_lo": float(lo), f"{k}_ci95_hi": float(hi),
                        f"{k}_vs_best": float(per_obs[m][k].mean() / per_obs[best_ref[k]][k].mean()),
                        f"{k}_in_mcs10": mcs[k][m],
                        f"{k}_folds_lowest": int((fold_mean[k].argmin(0) == j).sum())})
        row.update({"airm": float(per_obs[m]["airm"].mean()), "logeuclid": float(per_obs[m]["logeuclid"].mean()),
                    "gmv_vol_ann": float(np.sqrt(per_obs[m]["gmv_var"].mean() * per_day * SESSIONS_PER_YEAR)), "n_folds": len(folds),
                    "identical_to": " ".join(o for o in names if o != m and np.array_equal(good[o], good[m]))})
        rows.append(row)
    models = pd.DataFrame(rows)
    models.to_csv(out / "models.csv", index=False)
    pf = []
    for j, m in enumerate(names):
        for f_i, (fold, p) in enumerate(zip(folds, fold_pos)):
            d = series.dates[series.day[fold.test]]
            pf.append({"config": config, "model": m, "fold": f_i, "first_date": str(d[0]), "last_date": str(d[-1]), "n": int(len(p)),
                       **{k: float(fold_mean[k][j, f_i]) for k in LOSSES}})
    pd.DataFrame(pf).to_csv(out / "per_fold.csv", index=False)

    # --- questions
    q_rows, top_rows = [], []
    for s in question_specs(series, good, per_obs):
        row = {"config": config, "question": s["question"], "role": s["role"], "A": s["A"], "B": s["B"], "loss": LOSS_NAME[s["loss"]],
               "prediction": s["prediction"], "in_plan": s["in_plan"], "note": s["note"]}
        missing = [m for m in (s["A"], s["B"]) if m not in good]
        if missing:
            row.update({"status": "missing: " + " ".join(missing), "result": ""})
        else:
            k = s["loss"]
            r = compare(per_obs[s["A"]][k], per_obs[s["B"]][k], bm_[s["A"]][k], bm_[s["B"]][k], fold_pos)
            if s["role"] == "(post hoc)":  # not one of the plan's questions: ratio and interval only, no test
                r = {**r, "dm_stat": np.nan, "dm_p": np.nan}
            row.update({"status": "ok", **r})
            row["result"] = inside(s["lo"], s["hi"], r["rel"]) if s["prediction"] else ""
            if s["question"] == "q3" and "(a)" in s["role"] and row["result"] == "outside" and r["rel"] < -0.03:
                row["result"] = "outside (allowed if single-asset extreme windows: see leave-one-out)"
            for t in top_windows(per_obs[s["A"]][k] - per_obs[s["B"]][k], series, idx):
                top_rows.append({"config": config, "question": s["question"], "role": s["role"], "A": s["A"], "B": s["B"], "loss": LOSS_NAME[k], **t})
        q_rows.append(row)
    questions = pd.DataFrame(q_rows)
    questions.to_csv(out / "questions.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out / "top_windows.csv", index=False)

    # --- leave one asset out, for the pair of question 3
    trio = [m for m in dict.fromkeys(("fin_riem_ar_xs", ref_a, ref_b)) if m in good]
    if len(trio) >= 2:
        loo = pd.DataFrame(leave_one_out(good, c, list(series.roots), trio))
        loo.insert(0, "config", config)
        for ref in trio[1:]:
            if trio[0] == "fin_riem_ar_xs":
                loo[f"rel_vs_{ref}"] = loo["fin_riem_ar_xs"] / loo[ref] - 1.0
        loo.to_csv(out / "leave_one_out.csv", index=False)
    summary["seconds"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"{config}: {len(names)} models (" + ", ".join(f"{f} {v['status']}" for f, v in fam.items()) + f"), {len(idx)} test windows, "
        f"{summary['seconds']}s")
    return summary


# ---------------------------------------------------------------- group files

def _pct(x, digits=1) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def _order(configs: list[str]) -> list[str]:
    base = ["daily", "half", "w70", "w35", "w15", "six35", "six15"]
    key = lambda c: (next((i for i, b in enumerate(base) if c.split("_")[-1] == b), len(base)), c)  # noqa: E731
    return sorted(configs, key=key)


def write_group(group: str, root: Path | None = None) -> Path | None:
    """<group>.md and the group CSV files from every configuration of the group scored so far."""
    root = OUT if root is None else root
    configs = _order([p.name for p in root.iterdir() if p.is_dir() and (p / "summary.json").exists() and group_of(p.name) == group])
    if not configs:
        return None
    summ = {c: json.loads((root / c / "summary.json").read_text()) for c in configs}

    def read(name):
        parts = [pd.read_csv(root / c / name) for c in configs if (root / c / name).exists() and (root / c / name).stat().st_size > 1]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    models, questions, loo, top = read("models.csv"), read("questions.csv"), read("leave_one_out.csv"), read("top_windows.csv")
    if len(models):
        models.to_csv(root / f"{group}_models.csv", index=False)
    if len(loo):
        loo.to_csv(root / f"{group}_leave_one_out.csv", index=False)
    L = [f"# Final scores: {group}", "",
         f"Written by experiments/f9_final.py on {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC from the fixed lists only (`base_*`, `fin_*`, "
         "`ae_final_*`). Definitions: the module docstring. `rel` = loss of A / loss of B - 1, negative when A is better; the bracket is "
         "the 95% block-bootstrap interval of `rel`; DM is the Diebold-Mariano statistic with its two-sided p-value; `folds` counts the "
         "folds in which A has the lower loss. P-values appear in the question tables only.", "",
         "## Families present", "", "| configuration | class | test windows | test period | base | fin | ae_final | skipped files |", "|---|---|---|---|---|---|---|---|"]
    for c in configs:
        s = summ[c]
        fam = s["families"]
        cell = lambda f: fam[f]["status"] + (f" ({len(fam[f]['present'])})" if fam[f]["present"] else "") + \
            (": missing " + ", ".join(fam[f]["missing"]) if fam[f]["status"] == "partial" else "")  # noqa: E731
        L.append(f"| {c} | {s['class']} | {s['n_test']} | {s['test_first_date']} to {s['test_last_date']} | {cell('base')} | {cell('fin')} | "
                 f"{cell('ae_final')} | {'; '.join(f'{k}: {v}' for k, v in s['skipped_files'].items())} |")
    L.append("")

    titles = {"q1": "Question 1: transport against the flat chart (`fin_riem_ar` against `fin_le_ar`). Prediction: within 2% either way.",
              "q2": "Question 2: geometry against none (`fin_euc_ar` against `fin_riem_ar`). Prediction: the Euclidean model is worse under Stein loss by more than 10% in every configuration.",
              "q3": "Question 3: the best geometric design (`fin_riem_ar_xs`) against the best classical model with (a) arithmetic centres and (b) the robust centre. Prediction: against (b) better by 0% to 3%; against (a) the same unless the period contains single-asset extreme windows.",
              "q4": "Question 4: six contracts at 35 minutes, DCC against the best geometric design. Prediction: DCC stays within 3%.",
              "q5": "Question 5: the filter with nothing validated (`fin_le_kf_xs`) against the validated autoregression (`fin_riem_ar_xs`). Prediction: within 3% under Stein loss, worse under Frobenius loss intraday."}
    for q, title in titles.items():
        d = questions[questions.question == q] if len(questions) else questions
        if len(d):
            d.to_csv(root / f"{group}_{q}.csv", index=False)
        L += [f"## {title}", ""]
        if not len(d):
            L += ["No configuration of this group has this question.", ""]
            continue
        L += ["| configuration | A | B | loss | loss A | loss B | rel [95% interval] | DM (p) | folds | prediction | result |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in d.itertuples():
            b = r.B + (f" {r.role}" if isinstance(r.role, str) and r.role else "")
            pred = (r.prediction if isinstance(r.prediction, str) else "") + (f" ({r.note})" if isinstance(r.note, str) and r.note else "")
            if r.status != "ok":
                L.append(f"| {r.config} | {r.A} | {b} | {r.loss} |  |  | {r.status} |  |  | {pred} |  |")
                continue
            L.append(f"| {r.config} | {r.A} | {b} | {r.loss} | {r.loss_A:.4g} | {r.loss_B:.4g} | {_pct(r.rel)} [{_pct(r.ci95_lo)}, {_pct(r.ci95_hi)}] | "
                     f"{f'{r.dm_stat:+.2f} ({r.dm_p:.3f})' if np.isfinite(r.dm_stat) else 'not a plan row'} | {int(r.folds_A_better)}/{int(r.n_folds)} | {pred} | {r.result if isinstance(r.result, str) else ''} |")
        ok = d[(d.status == "ok") & d.result.isin(["inside", "outside"]) & d.in_plan] if "result" in d else d.iloc[:0]
        if len(ok):
            L += ["", f"Rows of the plan with a prediction: {int((ok.result == 'inside').sum())} of {len(ok)} inside."]
        L.append("")

    L += ["## Models", "", "Mean loss per test window with the 95% block-bootstrap interval. `MCS`: S / F if the model is in the 10% model confidence "
          "set under Stein / Frobenius loss (all models of the fixed lists that are present). `folds lowest`: folds in which the model has "
          "the lowest Stein / Frobenius loss of all. AIRM and LogE are for reference, not for ranking. GMV vol: annualised realized "
          "volatility of the minimum variance portfolio, session hours only, in percent.", ""]
    for c in configs:
        d = models[models.config == c] if len(models) else models
        if not len(d):
            L += [f"### {c}", "", "No forecast of the fixed lists is present.", ""]
            continue
        d = d.sort_values("qlike")
        L += [f"### {c}", "", "| model | Stein [95%] | /best | Frobenius [95%] | /best | AIRM | LogE | GMV vol % | MCS | folds lowest S / F |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in d.itertuples():
            same = f" (= {r.identical_to})" if isinstance(r.identical_to, str) and r.identical_to else ""
            mcs = ("S" if str(r.qlike_in_mcs10) == "True" else "") + ("F" if str(r.frobenius_in_mcs10) == "True" else "")
            L.append(f"| {r.model}{same} | {r.qlike:.4f} [{r.qlike_ci95_lo:.4f}, {r.qlike_ci95_hi:.4f}] | {r.qlike_vs_best:.3f} | "
                     f"{r.frobenius:.4g} [{r.frobenius_ci95_lo:.4g}, {r.frobenius_ci95_hi:.4g}] | {r.frobenius_vs_best:.3f} | {r.airm:.4f} | "
                     f"{r.logeuclid:.4f} | {100 * r.gmv_vol_ann:.2f} | {mcs} | {int(r.qlike_folds_lowest)} / {int(r.frobenius_folds_lowest)} of {int(r.n_folds)} |")
        L.append("")

    L += ["## Question 3 by asset: Stein loss with one asset left out", "",
          "Each row removes one asset from forecasts and target and recomputes the mean Stein loss. If one row moves `rel` towards zero "
          "by much more than the others, that asset carries the difference.", ""]
    for c in configs:
        d = loo[loo.config == c] if len(loo) else loo
        if not len(d):
            continue
        rel_cols = [k for k in d.columns if k.startswith("rel_vs_") and d[k].notna().any()]
        mcols = [k for k in d.columns if k not in ("config", "left_out") and not k.startswith("rel_vs_") and d[k].notna().any()]
        L += [f"### {c}", "", "| left out | " + " | ".join(mcols) + " | " + " | ".join(k.replace("rel_vs_", "rel against ") for k in rel_cols) + " |",
              "|---|" + "---|" * (len(mcols) + len(rel_cols))]
        for r in d.to_dict("records"):
            L.append(f"| {r['left_out']} | " + " | ".join(f"{r[k]:.4f}" for k in mcols) + " | " + " | ".join(_pct(r[k]) for k in rel_cols) + " |")
        L.append("")

    L += [f"## Question 3: the {TOP} windows contributing most to the Stein loss difference", "",
          "`diff` = loss of A minus loss of B in that window; `share` = diff / sum of all differences (it can exceed 100% or be "
          "negative when the total is small). All questions and both losses: <config>/top_windows.csv.", ""]
    if len(top):
        d3 = top[(top.question == "q3") & (top.loss == "Stein")]
        for (c, b, role), d in d3.groupby(["config", "B", "role"], sort=False):
            L += [f"### {c}: fin_riem_ar_xs against {b} {role}", "", "| rank | date | slot | diff | share |", "|---|---|---|---|---|"]
            for r in d.itertuples():
                L.append(f"| {r.rank} | {r.date} | {r.slot} | {r.diff:+.3f} | {_pct(r.share_of_total_diff)} |")
            L.append("")
    path = root / f"{group}.md"
    path.write_text("\n".join(L) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--mcs-reps", type=int, default=1000)
    args = ap.parse_args()
    failed = []
    for config in args.configs:
        try:
            score_config(config, n_boot=args.n_boot, mcs_reps=args.mcs_reps, log=lambda s: print(s, flush=True))
        except Exception as e:  # noqa: BLE001  one configuration failing must not stop the others
            import traceback
            traceback.print_exc()
            print(f"{config}: FAILED {type(e).__name__}: {e}", flush=True)
            failed.append(config)
    for g in sorted({group_of(c) for c in args.configs}):
        p = write_group(g)
        if p is not None:
            print(f"wrote {p}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
