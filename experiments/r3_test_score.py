"""r3_test_score: the scoring of the round-three test (results/CONFIRMATION_PLAN_2.md), all models together.

    py -m experiments.r3_test_score --configs <name ...> --out <dir> [--models <name ...>] [--label <text>]
                                    [--need 8] [--stein-plain <name>] [--stein-aligned <name>]
                                    [--drop-windows <csv>] [--drop-scope series|calendar]
                                    [--check-only] [--overwrite] [--dev-check]

Reads stored forecasts only; fits nothing. Nothing is printed about a loss: the figures go to `--out` and the
terminal shows names, file counts and seconds, so a log of the run holds no score. Every figure is computed before
the first file is written (a run that fails leaves no partial score). `--out` that already holds SCORES.md is
refused without `--overwrite`. `--check-only` loads the series and checks every forecast file (shape, finite,
symmetric, positive definite on the test indices) and writes files.csv and series.csv: no loss is computed.

Reading and scoring are those of experiments/f9_final.py:
    series        spdcov.data.standard_series(name), realised matrices as stored (no rescaling)
    folds         spdcov.data.standard_folds (200 training days, 20-day test blocks), test index in fold order
    forecasts     results/forecasts/<name>/<model>.npz, array F, through experiments.f9_score.check_forecast
                  (the forecasts on the test indices, symmetrised 0.5 (F + F'); a file that is not finite,
                  symmetric to 1e-8 and positive definite on every test index is reported as skipped)
    Stein         spdcov.evaluate.loss_qlike      tr(F^-1 C) - log det(F^-1 C) - n
    Frobenius     spdcov.evaluate.loss_frobenius  ||F - C||_F^2 (squared)
The description files (.json) beside the forecasts are never opened.

Models. Default list: MODELS below plus every file r3_stein_*.npz found in the folder of any name given.
`--models` replaces the whole list (r3_stein_* files are then not looked for). A model with no file on a name is
`missing`, a file that fails the check is `skipped`; both are listed in the output and are not errors.

Figures.
  per series and model   mean Stein and Frobenius loss with the 95% circular block-bootstrap interval of the mean,
                         ratio to base_ewma, rank among the models read on that series (1 = lowest loss).
  per series, A against B   B = fin_riem_ar_xs, base_har_arith, base_har_wins99, base_har_geocorr and `classical`
                         (the plan's classical reference: base_har_arith for more than six assets, base_har_wins99
                         for six or fewer). rel = mean loss of A / mean loss of B - 1 (negative: A better); 95%
                         percentile interval of the ratio of the bootstrap means - 1 (circular blocks of
                         max(10, 5 x windows per day) windows, 2000 resamples, seed 0, the same resamples for every
                         model of a series: experiments.f9_final.boot_index, boot_means, compare); Diebold-Mariano
                         with the Newey-West variance and the small-sample correction
                         (spdcov.evaluate.diebold_mariano), two-sided p; folds in which A has the lower mean loss.
  pooled                 experiments.r3_rob_common.fold_rel: per series and fold (mean loss of A in the fold -
                         mean loss of B in the fold) / mean loss of B over the series. Mean over folds, then over
                         series. 95% percentile interval from 5000 resamples of the folds (seed 0); a resampled
                         fold is taken in all series that share the fold calendar (the same first and last date of
                         every fold), which reproduces experiments.r3_rob_common.pooled when there is one calendar.
                         Series with different calendars in one call are resampled independently of each other.
                         Next to it: series on which A has the lower mean loss than B; series on which A is below
                         BOTH fin_riem_ar_xs and the classical reference.
  verdict (plan's rule)  for r3_rob_slot, r3_rob_lead, r3_eig_aj, r3_eig_jd, r3_avg and every r3_stein_*: Stein
                         loss; `established` if the series below both references are at least `--need` (8) of the
                         names passed AND the pooled interval against fin_riem_ar_xs and the pooled interval
                         against the classical reference both lie below zero; else `not established`. A model
                         missing on a series is not below both there; its pooled figure uses the series it has
                         (column `series scored`).
  predictions            items 1, 2 and 4 of the plan's "Questions and predictions": the per-series and pooled
                         figures each prediction is about, the predicted range, and whether the point estimate is
                         in it (a comparison of two numbers; the interval is next to it). Item 4 needs
                         `--stein-plain` (the proposal's step model fitted by Stein loss) and `--stein-aligned`
                         (the aligned design); without them its rows are left out.

Sensitivity (amendment A4): `--drop-windows <csv>`. Columns `name` and either `index` (row of the series, 0-based:
the t of cov[t] and F[t]; `row` and `row_index` are accepted as the column name) or `date` (YYYY-MM-DD) and `slot`
(window of the day, 0 = first). Every standard fold of a series that contains a listed window is left out of that
series (`--drop-scope series`, default) or out of every series with the same fold calendar (`--drop-scope
calendar`); all figures are recomputed on the remaining windows (the block bootstrap and the Diebold-Mariano test
on the remaining windows in order; the pooled bootstrap ignores the cells left out, as
experiments.r3_rob_common.pooled does for a series with fewer folds) and written to SCORES_DROP.md and drop_*.csv.
A listed window outside the test folds leaves nothing out and is reported. Names in the file that are not among
`--configs` are reported and ignored.

Outputs in --out: SCORES.md (verdict, pooled tables, predictions, per-series tables, files, definitions),
verdict.csv, pooled.csv, below_both.csv, predictions.csv, models.csv, pairs.csv, per_fold.csv, fold_rel.csv,
files.csv, series.csv, summary.json; with --drop-windows also SCORES_DROP.md, drop_<the same>.csv and
drop_windows.csv.

`--dev-check` (development names only; refused otherwise): compares the figures with published ones
(results/f9_scores/final/<name>/models.csv and questions.csv, results/r3_avg/pairs.csv and pooled.csv, the pooled
figures quoted in the three round-three summaries) and writes REPRODUCTION.md and reproduction.csv.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.f9_final import boot_index, boot_means, compare
from experiments.f9_score import SEED, check_forecast
from experiments.r3_avg_dev import primary_classical
from experiments.r3_rob_common import fold_rel
from spdcov import evaluate as ev
from spdcov.data import split_name, standard_folds, standard_series

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "results" / "forecasts"
MODELS = ("base_persistence", "base_ewma", "base_har_arith", "base_har_geocorr", "base_har_wins99", "base_dcc_wins99",
          "fin_riem_ar", "fin_le_ar", "fin_euc_ar", "fin_riem_ar_xs", "fin_riem_ard_xs", "fin_le_kf_xs", "ae_final_tpca",
          "r3_rob_slot", "r3_rob_lead", "r3_eig_aj", "r3_eig_jd", "r3_avg")
STEIN_PREFIX = "r3_stein_"
VERDICT_MODELS = ("r3_rob_slot", "r3_rob_lead", "r3_eig_aj", "r3_eig_jd", "r3_avg")
XS = "fin_riem_ar_xs"
CLASSICAL = "classical"   # label of the plan's classical reference; the model behind it depends on the series
REFS = (XS, "base_har_arith", "base_har_wins99", "base_har_geocorr")
LABELS = REFS + (CLASSICAL,)
EWMA = "base_ewma"
LOSSES = ("qlike", "frobenius")
LOSS_NAME = {"qlike": "Stein", "frobenius": "Frobenius"}
N_BOOT = 2000
POOL_BOOT = 5000
NEED = 8
COLS = {   # the columns of a table that has no row (a list with none of the round-three models, no reference on any name)
    "verdict": ["model", "idea", "series_passed", "series_scored", "series_below_both", "need", "pooled_xs", "pooled_xs_lo", "pooled_xs_hi",
                "pooled_xs_series", "pooled_xs_below_zero", "pooled_classical", "pooled_classical_lo", "pooled_classical_hi",
                "pooled_classical_series", "pooled_classical_below_zero", "verdict"],
    "pooled": ["A", "reference", "loss", "mean", "lo", "hi", "n_series", "fold_cells", "calendars", "series_A_better", "configs",
               "series_below_both", "series_passed"],
    "pairs": ["config", "A", "B", "B_label", "loss", "loss_A", "loss_B", "rel", "ci95_lo", "ci95_hi", "dm_stat", "dm_p", "folds_A_better",
              "n_folds", "n"],
    "per_fold": ["config", "model", "fold", "first_date", "last_date", "n", "qlike", "frobenius"],
    "fold_rel": ["config", "A", "B_label", "B", "loss", "fold", "first_date", "last_date", "fold_rel"],
}
DEV = ("v2_daily", "v2_half", "v2_w70", "v2_six35", "tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35",
       "tick_six15")


# ---------------------------------------------------------------- reading

@dataclass
class SeriesData:
    """One name: the per-window losses of every model read, on the test windows of the folds kept."""
    name: str
    n_assets: int
    per_day: int
    tick: bool
    classical: str                      # the model behind the label `classical` on this series
    block: int
    n_rows: int                         # length of the series
    row_date: np.ndarray                # (n_rows,) date of every row of the series, as text
    row_slot: np.ndarray                # (n_rows,)
    fold_of_row: np.ndarray             # (n_rows,) number of the standard fold whose test block holds the row, -1 if none
    fold_dates: list                    # (first date, last date) of every standard fold
    fold_ids: list                      # numbers of the folds kept
    fold_pos: list                      # per fold kept: positions into the test windows kept
    files: dict                         # model -> (status, reason): ok | missing | skipped
    per_obs: dict                       # model -> {loss: (test windows kept,)}
    calendar: int = 0                   # number of the fold calendar (series with equal fold dates share one)
    seconds: float = 0.0
    dropped: list = field(default_factory=list)   # numbers of the folds left out

    @property
    def n_test(self) -> int:
        return int(sum(len(p) for p in self.fold_pos))

    @property
    def n_folds(self) -> int:
        return len(self.fold_ids)

    @property
    def n_folds_all(self) -> int:
        return len(self.fold_dates)


def is_tick(name: str) -> bool:
    return split_name(name)[1].startswith("tick_")


def model_list(configs: list[str], models: list[str] | None, root: Path) -> list[str]:
    """The models to read: `models` if given, else MODELS and every r3_stein_*.npz in the folders of the names."""
    if models:
        return list(dict.fromkeys(models))
    stein = sorted({p.stem for c in configs for p in (root / c).glob(f"{STEIN_PREFIX}*.npz")})
    return list(MODELS) + [m for m in stein if m not in MODELS]


def load_series(name: str, models: list[str], root: Path = FORECASTS, series_fn=standard_series, folds_fn=standard_folds,
                losses: bool = True) -> SeriesData:
    t0 = time.time()
    series = series_fn(name)
    folds = folds_fn(series)
    idx = ev.test_index(folds)
    c = series.cov[idx]
    fold_pos = [np.flatnonzero(np.isin(idx, f.test)) for f in folds]
    fold_of_row = np.full(len(series.cov), -1)
    for j, f in enumerate(folds):
        fold_of_row[f.test] = j
    row_date = np.asarray(series.dates)[series.day].astype("datetime64[D]").astype(str)
    files, per_obs = {}, {}
    for m in models:
        path = root / name / f"{m}.npz"
        if not path.exists():
            files[m] = ("missing", "no file")
            continue
        try:
            with np.load(path) as z:
                ft, why = check_forecast(z["F"], series.cov, idx)
        except Exception as e:  # noqa: BLE001  unreadable file, no array F
            ft, why = None, f"cannot read: {type(e).__name__}: {e}"
        if ft is None:
            files[m] = ("skipped", why)
            continue
        files[m] = ("ok", "")
        if losses:
            per_obs[m] = {"qlike": ev.loss_qlike(ft, c), "frobenius": ev.loss_frobenius(ft, c)}
            bad = [k for k in LOSSES if not np.isfinite(per_obs[m][k]).all()]
            if bad:
                files[m] = ("skipped", "a loss is not finite: " + " ".join(LOSS_NAME[k] for k in bad))
                del per_obs[m]
    n = int(series.cov.shape[-1])
    per_day = int(series.per_day)
    return SeriesData(name=name, n_assets=n, per_day=per_day, tick=is_tick(name), classical=primary_classical(n),
                      block=max(10, 5 * per_day), n_rows=len(series.cov), row_date=row_date, row_slot=np.asarray(series.slot),
                      fold_of_row=fold_of_row,
                      fold_dates=[(str(row_date[f.test[0]]), str(row_date[f.test[-1]])) for f in folds],
                      fold_ids=list(range(len(folds))), fold_pos=fold_pos, files=files, per_obs=per_obs,
                      seconds=round(time.time() - t0, 1))


def set_calendars(data: dict) -> int:
    """Number the fold calendars: series whose folds have the same first and last dates share a number."""
    keys: dict = {}
    for sd in data.values():
        sd.calendar = keys.setdefault(tuple(sd.fold_dates), len(keys))
    return len(keys)


def restrict(sd: SeriesData, drop: set) -> SeriesData:
    """The series without the folds numbered in `drop`: losses on the remaining test windows, in order."""
    keep = [j for j in sd.fold_ids if j not in drop]
    by_id = dict(zip(sd.fold_ids, sd.fold_pos))
    pos = np.concatenate([by_id[j] for j in keep]) if keep else np.zeros(0, int)
    new_pos, a = [], 0
    for j in keep:
        new_pos.append(np.arange(a, a + len(by_id[j])))
        a += len(by_id[j])
    return replace(sd, fold_ids=keep, fold_pos=new_pos, dropped=sorted(set(sd.dropped) | (set(sd.fold_ids) & set(drop))),
                   per_obs={m: {k: v[pos] for k, v in d.items()} for m, d in sd.per_obs.items()})


# ---------------------------------------------------------------- the windows to leave out

def frame(rows: list, name: str) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=COLS[name])


def read_drop_windows(path: Path) -> pd.DataFrame:
    """The csv of --drop-windows as (name, index or NaN, date, slot)."""
    d = pd.read_csv(path, dtype=str, skipinitialspace=True)
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    if "name" not in d.columns:
        raise SystemExit(f"{path}: no column `name`")
    col = next((c for c in ("index", "row", "row_index") if c in d.columns), None)
    if col is None and not {"date", "slot"} <= set(d.columns):
        raise SystemExit(f"{path}: needs a column `index` (row of the series, 0-based) or the columns `date` and `slot`")
    out = pd.DataFrame({"name": d["name"].str.strip()})
    out["row"] = pd.to_numeric(d[col], errors="raise") if col else np.nan
    out["date"] = d["date"].fillna("").str.strip() if "date" in d.columns else ""
    out["slot"] = pd.to_numeric(d["slot"], errors="raise") if "slot" in d.columns else np.nan
    return out


def drop_plan(drop: pd.DataFrame, data: dict, scope: str = "series") -> tuple[dict, pd.DataFrame]:
    """(name -> set of fold numbers to leave out, one report row per listed window)."""
    out = {c: set() for c in data}
    rows = []
    for r in drop.to_dict("records"):
        name, row, date, slot = r["name"], r["row"], r["date"], r["slot"]
        if name not in data:
            rows.append({"name": name, "index": row, "date": date, "slot": slot, "status": "name not among --configs: ignored",
                         "fold": np.nan, "fold_first_date": "", "fold_last_date": ""})
            continue
        sd = data[name]
        if np.isfinite(row):
            i = int(row)
            if i != row or not 0 <= i < sd.n_rows:
                raise SystemExit(f"--drop-windows: {name} has no row {row} (rows 0 to {sd.n_rows - 1})")
        else:
            hit = np.flatnonzero((sd.row_date == date) & (sd.row_slot == slot))
            if len(hit) != 1:
                raise SystemExit(f"--drop-windows: {name} has no window with date {date} and slot {slot}")
            i = int(hit[0])
        j = int(sd.fold_of_row[i])
        rows.append({"name": name, "index": i, "date": str(sd.row_date[i]), "slot": int(sd.row_slot[i]),
                     "status": "in a test fold: fold left out" if j >= 0 else "not in a test fold: nothing left out",
                     "fold": j if j >= 0 else np.nan, "fold_first_date": sd.fold_dates[j][0] if j >= 0 else "",
                     "fold_last_date": sd.fold_dates[j][1] if j >= 0 else ""})
        if j >= 0:
            out[name].add(j)
    if scope == "calendar":
        for cal in {sd.calendar for sd in data.values()}:
            names = [c for c, sd in data.items() if sd.calendar == cal]
            union = set().union(*(out[c] for c in names))
            for c in names:
                out[c] = set(union)
    elif scope != "series":
        raise ValueError(scope)
    report = pd.DataFrame(rows, columns=["name", "index", "date", "slot", "status", "fold", "fold_first_date", "fold_last_date"])
    for col in ("index", "slot", "fold"):   # whole numbers with gaps: written as integers, not as 12.0
        v = pd.to_numeric(report[col])
        if (v.dropna() % 1 == 0).all():
            report[col] = v.astype("Int64")
    return out, report


# ---------------------------------------------------------------- one series

def score_series(sd: SeriesData, models: list[str], n_boot: int = N_BOOT, extra_pairs: tuple = ()) -> dict:
    """Model figures, pair figures and fold-level relative differences of one series.

    extra_pairs: (A, B) model pairs to compare besides every model against the references (label = B)."""
    present = [m for m in models if m in sd.per_obs]
    bi = boot_index(sd.n_test, sd.block, n_boot)
    bm = {m: {k: boot_means(sd.per_obs[m][k], bi) for k in LOSSES} for m in present}
    means = {m: {k: float(sd.per_obs[m][k].mean()) for k in LOSSES} for m in present}
    rank = {k: {m: 1 + sum(means[o][k] < means[m][k] for o in present) for m in present} for k in LOSSES}
    model_rows = []
    for m in models:
        row = {"config": sd.name, "model": m, "status": sd.files[m][0], "reason": sd.files[m][1], "n_test": sd.n_test,
               "n_folds": sd.n_folds, "n_models_ranked": len(present)}
        for k in LOSSES:
            if m in present:
                lo, hi = np.quantile(bm[m][k], [0.025, 0.975])
                row.update({k: means[m][k], f"{k}_ci95_lo": float(lo), f"{k}_ci95_hi": float(hi),
                            f"{k}_vs_ewma": means[m][k] / means[EWMA][k] if EWMA in present else np.nan, f"{k}_rank": rank[k][m]})
            else:
                row.update({k: np.nan, f"{k}_ci95_lo": np.nan, f"{k}_ci95_hi": np.nan, f"{k}_vs_ewma": np.nan, f"{k}_rank": np.nan})
        model_rows.append(row)
    fold_rows = [{"config": sd.name, "model": m, "fold": j, "first_date": sd.fold_dates[j][0], "last_date": sd.fold_dates[j][1],
                  "n": int(len(p)), **{k: float(sd.per_obs[m][k][p].mean()) for k in LOSSES}}
                 for m in present for j, p in zip(sd.fold_ids, sd.fold_pos)]
    todo = [(a, lab, sd.classical if lab == CLASSICAL else lab) for a in present for lab in LABELS]
    todo += [(a, b, b) for a, b in extra_pairs if (a, b, b) not in todo]
    pairs, frel = {}, {}
    for a, lab, b in todo:
        if a not in present or b not in present or a == b:
            continue
        for k in LOSSES:
            xa, xb = sd.per_obs[a][k], sd.per_obs[b][k]
            pairs[(a, lab, k)] = {"config": sd.name, "A": a, "B": b, "B_label": lab, "loss": LOSS_NAME[k],
                                  **compare(xa, xb, bm[a][k], bm[b][k], sd.fold_pos)}
            full = np.full(sd.n_folds_all, np.nan)
            full[sd.fold_ids] = fold_rel(xa, xb, sd.fold_pos)
            frel[(a, lab, k)] = full
    return {"sd": sd, "present": present, "means": means, "model_rows": model_rows, "fold_rows": fold_rows, "pairs": pairs, "fold_rel": frel}


# ---------------------------------------------------------------- pooled figures

def pooled_by_calendar(rel: list, calendar: list, n_boot: int = POOL_BOOT, seed: int = SEED) -> dict:
    """Pooled fold-level relative difference. rel[i]: the fold_rel of series i on the folds of its calendar (NaN:
    a fold left out); calendar[i]: its calendar number. Mean over folds, then over series; 95% interval from
    resampling folds, jointly for the series of a calendar. With one calendar this is
    experiments.r3_rob_common.pooled (the same draws from the same generator)."""
    rng = np.random.default_rng(seed)
    boot = np.full((len(rel), n_boot), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # a resample or a series with nothing but folds left out
        series_mean = np.array([np.nanmean(r) for r in rel])
        for cal in dict.fromkeys(calendar):
            rows = [i for i, g in enumerate(calendar) if g == cal]
            x = np.stack([np.asarray(rel[i], float) for i in rows])
            f = x.shape[1]
            pick = rng.integers(0, f, (n_boot, f))
            boot[rows] = np.nanmean(x[:, pick], axis=2)
        means = np.nanmean(boot, axis=0)
        lo, hi = np.nanquantile(means, [0.025, 0.975])
        return {"mean": float(np.nanmean(series_mean)), "lo": float(lo), "hi": float(hi)}


def pool(scored: dict, a: str, label: str, k: str, names: list[str] | None = None, n_boot: int = POOL_BOOT) -> dict | None:
    """A against the reference `label` pooled over the series of `names` (default: all) that have both."""
    key = (a, label, k)
    use = [c for c in (scored if names is None else names) if c in scored and key in scored[c]["pairs"]]
    if not use:
        return None
    rel = [scored[c]["fold_rel"][key] for c in use]
    out = pooled_by_calendar(rel, [scored[c]["sd"].calendar for c in use], n_boot)
    out.update({"n_series": len(use), "fold_cells": int(sum(np.isfinite(r).sum() for r in rel)),
                "calendars": len({scored[c]["sd"].calendar for c in use}),
                "series_A_better": int(sum(scored[c]["pairs"][key]["loss_A"] < scored[c]["pairs"][key]["loss_B"] for c in use)),
                "configs": " ".join(use)})
    return out


def below_both_rows(scored: dict, models: list[str]) -> list[dict]:
    """Per series, model and loss: whether the mean loss is below fin_riem_ar_xs and below the classical reference."""
    rows = []
    for c, s in scored.items():
        cl = s["sd"].classical
        for m in models:
            for k in LOSSES:
                v, x, y = (s["means"].get(q, {}).get(k, np.nan) for q in (m, XS, cl))
                rows.append({"config": c, "model": m, "loss": LOSS_NAME[k], "loss_model": v, "loss_fin_riem_ar_xs": x, "classical": cl,
                             "loss_classical": y, "below_fin_riem_ar_xs": bool(v < x), "below_classical": bool(v < y),
                             "below_both": bool(v < x and v < y)})
    return rows


def verdict(below_both: int, need: int, hi_xs: float | None, hi_classical: float | None) -> str:
    """The plan's rule: at least `need` series below both references and both pooled intervals below zero."""
    ok = below_both >= need and hi_xs is not None and hi_classical is not None and hi_xs < 0 and hi_classical < 0
    return "established" if ok else "not established"


def idea_of(model: str) -> str:
    if model.startswith("r3_rob_"):
        return "1"
    if model.startswith("r3_eig_"):
        return "2"
    if model.startswith(STEIN_PREFIX):
        return "4"
    if model == "r3_avg":
        return "A7 (chosen on development data, apart from the ideas)"
    return ""


def group_tables(scored: dict, models: list[str], n_passed: int, need: int, pool_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(pooled, below_both, verdict) frames."""
    below = pd.DataFrame(below_both_rows(scored, models))
    count = below[below.below_both].groupby(["model", "loss"]).size() if len(below) else pd.Series(dtype=int)
    n_both = lambda m, k: int(count.get((m, LOSS_NAME[k]), 0))  # noqa: E731
    rows = []
    for a in models:
        for lab in LABELS:
            for k in LOSSES:
                p = pool(scored, a, lab, k, n_boot=pool_boot)
                if p is not None:
                    rows.append({"A": a, "reference": lab, "loss": LOSS_NAME[k], **p, "series_below_both": n_both(a, k), "series_passed": n_passed})
    pooled = frame(rows, "pooled")
    rows = []
    for m in [m for m in models if m in VERDICT_MODELS or m.startswith(STEIN_PREFIX)]:
        px, pc = pool(scored, m, XS, "qlike", n_boot=pool_boot), pool(scored, m, CLASSICAL, "qlike", n_boot=pool_boot)
        row = {"model": m, "idea": idea_of(m), "series_passed": n_passed, "series_scored": int(sum(m in s["present"] for s in scored.values())),
               "series_below_both": n_both(m, "qlike"), "need": need}
        for tag, p in (("xs", px), ("classical", pc)):
            row.update({f"pooled_{tag}": p["mean"] if p else np.nan, f"pooled_{tag}_lo": p["lo"] if p else np.nan,
                        f"pooled_{tag}_hi": p["hi"] if p else np.nan, f"pooled_{tag}_series": p["n_series"] if p else 0,
                        f"pooled_{tag}_below_zero": bool(p is not None and p["hi"] < 0)})
        row["verdict"] = verdict(row["series_below_both"], need, px["hi"] if px else None, pc["hi"] if pc else None)
        rows.append(row)
    return pooled, below, frame(rows, "verdict")


# ---------------------------------------------------------------- the plan's predictions

def prediction_specs(stein_plain: str | None, stein_aligned: str | None) -> list[dict]:
    """Items 1, 2 and 4 of "Questions and predictions". lo, hi: the predicted range of rel (None: open)."""
    specs = []

    def add(item, a, b, loss, subset, text, lo, hi, ahead=False):
        specs.append({"item": item, "A": a, "B": b, "loss": loss, "subset": subset, "prediction": text, "lo": lo, "hi": hi, "ahead": ahead})

    for a in ("r3_rob_slot", "r3_rob_lead"):
        add("1", a, XS, "qlike", "intraday tick", "better by 1% to 3% (rel from -3% to -1%)", -0.03, -0.01)
        add("1", a, CLASSICAL, "qlike", "all", "within 2% (rel from -2% to +2%); more than 3% ahead only on a series with "
            "single-asset extreme windows (column `rel < -3%`)", -0.02, 0.02, ahead=True)
    for a in ("r3_eig_aj", "r3_eig_jd"):
        add("2", a, CLASSICAL, "qlike", "all", "within 2% (rel from -2% to +2%)", -0.02, 0.02)
        add("2", a, XS, "qlike", "all", "0% to 3% better (rel from -3% to 0%)", -0.03, 0.0)
        add("2", a, CLASSICAL, "frobenius", "intraday", "2% to 5% better (rel from -5% to -2%)", -0.05, -0.02)
    if stein_plain:
        add("4", stein_plain, "fin_riem_ar", "qlike", "all", "3% to 10% better (rel from -10% to -3%)", -0.10, -0.03)
        add("4", stein_plain, "base_har_arith", "qlike", "all", "at least 5% behind (rel at or above +5%)", 0.05, None)
    if stein_aligned:
        add("4", stein_aligned, XS, "qlike", "all", "gain below 1% (rel above -1%)", -0.01, None)
    return specs


def in_range(x: float, lo: float | None, hi: float | None) -> bool:
    return bool(np.isfinite(x) and (lo is None or x >= lo) and (hi is None or x <= hi))


def subset_names(scored: dict, subset: str) -> list[str]:
    sel = {"all": lambda sd: True, "intraday": lambda sd: sd.per_day > 1, "intraday tick": lambda sd: sd.per_day > 1 and sd.tick}[subset]
    return [c for c, s in scored.items() if sel(s["sd"])]


def prediction_rows(scored: dict, specs: list[dict], pool_boot: int) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(specs):
        names = subset_names(scored, s["subset"])
        key = (s["A"], s["B"], s["loss"])
        head = {"spec": i, "item": s["item"], "A": s["A"], "B_label": s["B"], "loss": LOSS_NAME[s["loss"]], "subset": s["subset"],
                "prediction": s["prediction"], "range_lo": s["lo"], "range_hi": s["hi"]}
        got = 0
        for c in names:
            r = scored[c]["pairs"].get(key)
            if r is None:
                miss = [m for m in (s["A"], scored[c]["sd"].classical if s["B"] == CLASSICAL else s["B"]) if m not in scored[c]["present"]]
                rows.append({**head, "row": "series", "config": c, "status": "missing: " + " ".join(miss)})
                continue
            got += 1
            rows.append({**head, "row": "series", "config": c, "status": "ok", "B": r["B"], "loss_A": r["loss_A"], "loss_B": r["loss_B"],
                         "rel": r["rel"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "dm_stat": r["dm_stat"], "dm_p": r["dm_p"],
                         "folds_A_better": r["folds_A_better"], "n_folds": r["n_folds"], "n": r["n"],
                         "in_range": in_range(r["rel"], s["lo"], s["hi"]), "rel_below_minus_3pct": bool(r["rel"] < -0.03) if s["ahead"] else np.nan})
        p = pool(scored, s["A"], s["B"], s["loss"], names, pool_boot) if got else None
        if p is None:
            rows.append({**head, "row": "pooled", "config": " ".join(names), "status": "no series with both models"})
        else:
            rows.append({**head, "row": "pooled", "config": p["configs"], "status": "ok", "rel": p["mean"], "ci95_lo": p["lo"], "ci95_hi": p["hi"],
                         "n_series": p["n_series"], "series_A_better": p["series_A_better"], "fold_cells": p["fold_cells"],
                         "in_range": in_range(p["mean"], s["lo"], s["hi"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- writing

def pct(x, d: int = 1, sign: bool = True) -> str:
    if x is None or not np.isfinite(x):
        return ""
    return f"{100 * x:+.{d}f}%" if sign else f"{100 * x:.{d}f}"


def interval(mean, lo, hi, d: int = 1) -> str:
    if mean is None or not np.isfinite(mean):
        return ""
    return f"{100 * mean:+.{d}f}% [{100 * lo:+.{d}f}, {100 * hi:+.{d}f}]"


def names_folds(scored: dict, names: list[str] | None = None) -> str:
    use = [c for c in (scored if names is None else names) if c in scored]
    return f"Names ({len(use)}) with their number of folds: " + ", ".join(f"{c} ({scored[c]['sd'].n_folds})" for c in use) + "."


def yes(b) -> str:
    return "yes" if b else "no"


def write_scores(path: Path, scored: dict, models: list[str], pooled: pd.DataFrame, verd: pd.DataFrame, pred: pd.DataFrame, specs: list[dict],
                 info: dict) -> None:
    need, n_passed = info["need"], info["n_passed"]
    scope = names_folds(scored)
    L = [f"# {info['title']}", ""]
    if info.get("label"):
        L += [f"Label: {info['label']}", ""]
    L += [f"Written by experiments/r3_test_score.py on {info['written']}. Names passed ({n_passed}): " + ", ".join(info["configs"]) + ".",
          f"Fold calendars: {info['n_calendars']}. Models in the list: {len(models)}. Bootstrap: {info['n_boot']} block resamples per series, "
          f"{info['pool_boot']} fold resamples pooled, seed {SEED}. Definitions: section 6.", ""]
    if info.get("drop_text"):
        L += info["drop_text"] + [""]

    # 1. verdict
    L += ["## 1. Verdict table (the plan's rule, Stein loss)", "", scope, "",
          f"`below both`: series with mean Stein loss below `{XS}` and below the classical reference, out of the {n_passed} names passed. "
          f"`established`: at least {need} below both and both pooled intervals below zero.", "",
          f"| model | idea | series scored | below both | pooled vs {XS} [95%] | below zero | pooled vs classical [95%] | below zero | verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in verd.itertuples():
        L.append(f"| {r.model} | {r.idea} | {r.series_scored}/{r.series_passed} | {r.series_below_both}/{r.series_passed} | "
                 f"{interval(r.pooled_xs, r.pooled_xs_lo, r.pooled_xs_hi, 2)} | {yes(r.pooled_xs_below_zero)} | "
                 f"{interval(r.pooled_classical, r.pooled_classical_lo, r.pooled_classical_hi, 2)} | {yes(r.pooled_classical_below_zero)} | "
                 f"{r.verdict} |")
    if not len(verd):
        L.append("| (none of the round-three models is in the list) | | | | | | | | |")
    L.append("")

    # 2. pooled
    L += ["## 2. Pooled over the series", ""]
    for k in LOSSES:
        L += [f"### 2.{LOSSES.index(k) + 1} {LOSS_NAME[k]} loss", "", scope, "",
              "Cell: pooled fold-level relative difference [95% interval] (series on which the model has the lower mean loss / series with "
              "both models). `below both`: series below both references / names passed.", "",
              "| model | " + " | ".join(f"vs {lab}" for lab in LABELS) + " | below both |", "|---|" + "---|" * (len(LABELS) + 1)]
        d = pooled[pooled.loss == LOSS_NAME[k]] if len(pooled) else pooled
        for a in models:
            cells, both = [], ""
            for lab in LABELS:
                r = d[(d.A == a) & (d.reference == lab)] if len(d) else d
                if len(r):
                    r = r.iloc[0]
                    cells.append(f"{interval(r['mean'], r['lo'], r['hi'], 2)} ({int(r['series_A_better'])}/{int(r['n_series'])})")
                    both = f"{int(r['series_below_both'])}/{int(r['series_passed'])}"
                else:
                    cells.append("")
            if any(cells):
                L.append(f"| {a} | " + " | ".join(cells) + f" | {both} |")
        L.append("")

    # 3. predictions
    L += ["## 3. Predictions of the plan (items 1, 2 and 4)", "",
          "`rel` = mean loss of A / mean loss of B - 1 with its 95% block-bootstrap interval; DM statistic (two-sided p); folds in which A "
          "has the lower loss. `in range`: the point estimate lies in the predicted range. The pooled row is the fold-level figure over "
          "the series of the table.", ""]
    if not info.get("stein_plain") or not info.get("stein_aligned"):
        left = [t for t, v in (("the plain step model (`--stein-plain`)", info.get("stein_plain")), ("the aligned design (`--stein-aligned`)", info.get("stein_aligned"))) if not v]
        stein = [m for m in models if m.startswith(STEIN_PREFIX)]
        L += ["Item 4: no rows for " + " and ".join(left) + ": the option was not given. `r3_stein_*` models in the list: "
              + (", ".join(stein) if stein else "none") + ".", ""]
    for i, s in enumerate(specs):
        d = pred[pred.spec == i]
        names = subset_names(scored, s["subset"])
        blab = "the classical reference" if s["B"] == CLASSICAL else f"`{s['B']}`"
        L += [f"### Item {s['item']}: `{s['A']}` against {blab}, {LOSS_NAME[s['loss']]} loss, {s['subset']} series", "",
              f"Predicted: {s['prediction']}. " + names_folds(scored, names), "",
              "| series | B | loss A | loss B | rel [95%] | DM (p) | folds | in range |" + (" rel < -3% |" if s["ahead"] else ""),
              "|---|---|---|---|---|---|---|---|" + ("---|" if s["ahead"] else "")]
        ser = d[d.row == "series"]
        for r in ser.to_dict("records"):
            if r["status"] != "ok":
                L.append(f"| {r['config']} | | | | {r['status']} | | | |" + (" |" if s["ahead"] else ""))
                continue
            L.append(f"| {r['config']} | {r['B']} | {r['loss_A']:.5g} | {r['loss_B']:.5g} | {interval(r['rel'], r['ci95_lo'], r['ci95_hi'])} | "
                     f"{r['dm_stat']:+.2f} ({r['dm_p']:.3f}) | {int(r['folds_A_better'])}/{int(r['n_folds'])} | {yes(r['in_range'])} |"
                     + (f" {yes(r['rel_below_minus_3pct'])} |" if s["ahead"] else ""))
        for r in d[d.row == "pooled"].to_dict("records"):
            if r["status"] != "ok":
                L.append(f"| pooled (fold level) | | | | {r['status']} | | | |" + (" |" if s["ahead"] else ""))
            else:
                L.append(f"| pooled (fold level) | | | | {interval(r['rel'], r['ci95_lo'], r['ci95_hi'], 2)} | | "
                         f"series {int(r['series_A_better'])}/{int(r['n_series'])} | {yes(r['in_range'])} |" + (" |" if s["ahead"] else ""))
        ok = ser[ser.status == "ok"] if len(ser) else ser
        L += ["", f"Series with the point estimate in the predicted range: {int(ok.in_range.sum()) if len(ok) else 0} of {len(ok)}."
              + (f" Series with rel < -3%: {int(ok.rel_below_minus_3pct.sum())} of {len(ok)}." if s["ahead"] and len(ok) else ""), ""]

    # 4. per series: models
    L += ["## 4. Per series: models", "",
          "Mean loss per test window with the 95% block-bootstrap interval of the mean, ratio to `base_ewma`, rank among the models read "
          "on the series (1 = lowest). Sorted by Stein loss.", ""]
    for c, s in scored.items():
        sd = s["sd"]
        L += [f"### {c}", "",
              f"Name {c}: {sd.n_assets} assets, {sd.per_day} per day, {sd.n_test} test windows, {sd.n_folds} folds"
              + (f" of {sd.n_folds_all} (left out: " + ", ".join(f"fold {j} {sd.fold_dates[j][0]} to {sd.fold_dates[j][1]}" for j in sd.dropped) + ")"
                 if sd.dropped else "")
              + (f", test {sd.fold_dates[sd.fold_ids[0]][0]} to {sd.fold_dates[sd.fold_ids[-1]][1]}" if sd.fold_ids else "")
              + f", blocks of {sd.block}; classical reference `{sd.classical}`; {len(s['present'])} of {len(models)} models read.", "",
              "| model | Stein [95%] | /ewma | rank | Frobenius [95%] | /ewma | rank |", "|---|---|---|---|---|---|---|"]
        rows = sorted((r for r in s["model_rows"] if r["status"] == "ok"), key=lambda r: r["qlike"])
        for r in rows:
            L.append(f"| {r['model']} | {r['qlike']:.4f} [{r['qlike_ci95_lo']:.4f}, {r['qlike_ci95_hi']:.4f}] | {r['qlike_vs_ewma']:.3f} | "
                     f"{int(r['qlike_rank'])} | {r['frobenius']:.4g} [{r['frobenius_ci95_lo']:.4g}, {r['frobenius_ci95_hi']:.4g}] | "
                     f"{r['frobenius_vs_ewma']:.3f} | {int(r['frobenius_rank'])} |")
        for r in s["model_rows"]:
            if r["status"] != "ok":
                L.append(f"| {r['model']} | {r['status']}: {r['reason']} | | | | | |")
        L.append("")

    # 5. per series: pairs
    L += ["## 5. Per series: every model against the references", "",
          "Cell: rel [95% block-bootstrap interval]; Diebold-Mariano statistic (two-sided p); folds in which the model has the lower "
          "mean loss. All columns of a table are on the same test windows.", ""]
    for c, s in scored.items():
        sd = s["sd"]
        for k in LOSSES:
            L += [f"### {c}, {LOSS_NAME[k]} loss", "", f"Name {c}, {sd.n_folds} folds, {sd.n_test} test windows; classical = `{sd.classical}`.", "",
                  "| model | " + " | ".join(f"vs {lab}" for lab in LABELS) + " |", "|---|" + "---|" * len(LABELS)]
            for a in sorted(s["present"], key=lambda m: s["means"][m][k]):
                cells = []
                for lab in LABELS:
                    r = s["pairs"].get((a, lab, k))
                    cells.append("" if r is None else f"{interval(r['rel'], r['ci95_lo'], r['ci95_hi'])}; {r['dm_stat']:+.2f} ({r['dm_p']:.3f}); "
                                 f"{r['folds_A_better']}/{r['n_folds']}")
                L.append(f"| {a} | " + " | ".join(cells) + " |")
            L.append("")

    # files
    bad = [(c, m, *s["sd"].files[m]) for c, s in scored.items() for m in models if s["sd"].files[m][0] != "ok"]
    L += ["## Models missing or skipped", "", scope, ""]
    if bad:
        L += ["| name | model | status | reason |", "|---|---|---|---|"] + [f"| {c} | {m} | {st} | {why} |" for c, m, st, why in bad]
    else:
        L.append("Every model of the list was read on every name.")
    for c in info.get("names_without_folds", []):
        L.append(f"- {c}: every fold is left out; the series is in no table.")
    L += ["", "## 6. Definitions", "",
          "- Series, folds, forecasts and losses as `experiments/f9_final.py`: `standard_series`, `standard_folds` (200 training days, 20-day "
          "test blocks), forecasts through `check_forecast` (symmetrised), Stein = tr(F^-1 C) - log det(F^-1 C) - n, Frobenius = "
          "||F - C||_F^2.",
          "- `rel` = mean loss of A / mean loss of B - 1; negative: A is better. Interval: 95% percentile interval of the ratio of the "
          f"bootstrap means - 1, circular blocks of max(10, 5 x windows per day) windows, {info['n_boot']} resamples, seed {SEED}.",
          "- DM: Diebold-Mariano, Newey-West variance with floor(T^(1/3)) lags, Harvey-Leybourne-Newbold correction, two-sided p from "
          "Student t.",
          "- Pooled: per series and fold (mean loss of A in the fold - mean loss of B in the fold) / mean loss of B over the series; mean "
          f"over folds, then over series; 95% percentile interval from {info['pool_boot']} resamples of the folds (seed {SEED}), a "
          "resampled fold taken in every series of the same fold calendar.",
          f"- `classical`: `base_har_arith` on a series with more than six assets, `base_har_wins99` on six or fewer. `{XS}` is the "
          "geometric reference.",
          f"- Verdict: `established` if at least {need} series are below both references in mean Stein loss and the pooled intervals "
          f"against `{XS}` and against the classical reference both lie below zero; otherwise `not established`.", ""]
    path.write_text("\n".join(L))


def frames(scored: dict) -> dict:
    return {"models": pd.DataFrame([r for s in scored.values() for r in s["model_rows"]]),
            "pairs": frame([r for s in scored.values() for r in s["pairs"].values()], "pairs"),
            "per_fold": frame([r for s in scored.values() for r in s["fold_rows"]], "per_fold"),
            "fold_rel": frame([{"config": c, "A": a, "B_label": lab, "B": s["pairs"][(a, lab, k)]["B"], "loss": LOSS_NAME[k], "fold": j,
                                       "first_date": s["sd"].fold_dates[j][0], "last_date": s["sd"].fold_dates[j][1], "fold_rel": float(v)}
                                      for c, s in scored.items() for (a, lab, k), x in s["fold_rel"].items() for j, v in enumerate(x) if np.isfinite(v)], "fold_rel")}


def series_frame(data: dict) -> pd.DataFrame:
    return pd.DataFrame([{"config": c, "n_assets": sd.n_assets, "windows_per_day": sd.per_day, "tick": sd.tick, "classical": sd.classical,
                          "block": sd.block, "rows": sd.n_rows, "n_test": sd.n_test, "n_folds": sd.n_folds, "n_folds_standard": sd.n_folds_all,
                          "folds_left_out": " ".join(str(j) for j in sd.dropped), "calendar": sd.calendar,
                          "test_first_date": sd.fold_dates[sd.fold_ids[0]][0] if sd.fold_ids else "",
                          "test_last_date": sd.fold_dates[sd.fold_ids[-1]][1] if sd.fold_ids else "",
                          "models_read": int(sum(v[0] == "ok" for v in sd.files.values())), "seconds_to_load": sd.seconds} for c, sd in data.items()])


def files_frame(data: dict) -> pd.DataFrame:
    return pd.DataFrame([{"config": c, "model": m, "status": st, "reason": why} for c, sd in data.items() for m, (st, why) in sd.files.items()])


# ---------------------------------------------------------------- one set of tables

def compute(data: dict, models: list[str], n_passed: int, need: int, n_boot: int, pool_boot: int, stein_plain: str | None,
            stein_aligned: str | None, log=print) -> dict:
    extra = (((stein_plain, "fin_riem_ar"),) if stein_plain else ())
    scored = {}
    for c, sd in data.items():
        t0 = time.time()
        scored[c] = score_series(sd, models, n_boot, extra)
        log(f"  {c}: {len(scored[c]['present'])} of {len(models)} models, {sd.n_folds} folds, {sd.n_test} test windows, {time.time() - t0:.0f}s")
    pooled, below, verd = group_tables(scored, models, n_passed, need, pool_boot)
    specs = prediction_specs(stein_plain, stein_aligned)
    pred = prediction_rows(scored, specs, pool_boot)
    return {"scored": scored, "pooled": pooled, "below": below, "verdict": verd, "specs": specs, "predictions": pred}


def write_set(out: Path, prefix: str, md: str, res: dict, data: dict, models: list[str], info: dict) -> None:
    write_scores(out / md, res["scored"], models, res["pooled"], res["verdict"], res["predictions"], res["specs"], info)
    f = frames(res["scored"])
    for name, d in (("verdict", res["verdict"]), ("pooled", res["pooled"]), ("below_both", res["below"]), ("predictions", res["predictions"]),
                    ("models", f["models"]), ("pairs", f["pairs"]), ("per_fold", f["per_fold"]), ("fold_rel", f["fold_rel"]),
                    ("files", files_frame(data)), ("series", series_frame(data))):
        d.to_csv(out / f"{prefix}{name}.csv", index=False)


def run(configs: list[str], out: Path, models: list[str] | None = None, label: str = "", need: int = NEED, stein_plain: str | None = None,
        stein_aligned: str | None = None, drop_windows: Path | None = None, drop_scope: str = "series", n_boot: int = N_BOOT,
        pool_boot: int = POOL_BOOT, root: Path = FORECASTS, series_fn=standard_series, folds_fn=standard_folds, check_only: bool = False,
        overwrite: bool = True, log=print) -> dict:
    t_start = time.time()
    configs = list(dict.fromkeys(configs))
    out = Path(out)
    if (out / "SCORES.md").exists() and not overwrite:
        raise SystemExit(f"{out}/SCORES.md exists: scoring is run once; pass --overwrite to replace it")
    mlist = model_list(configs, models, Path(root))
    for opt, m in (("--stein-plain", stein_plain), ("--stein-aligned", stein_aligned)):
        if m and m not in mlist:
            raise SystemExit(f"{opt} {m}: not in the model list ({' '.join(x for x in mlist if x.startswith(STEIN_PREFIX)) or 'no r3_stein_* model'})")
    drop = read_drop_windows(Path(drop_windows)) if drop_windows else None
    data = {}
    for c in configs:
        data[c] = load_series(c, mlist, Path(root), series_fn, folds_fn, losses=not check_only)
        sd = data[c]
        n_ok = sum(v[0] == "ok" for v in sd.files.values())
        log(f"{c}: {sd.n_assets} assets, {sd.per_day} per day, {sd.n_folds} folds, {sd.n_test} test windows; {n_ok} of {len(mlist)} models "
            f"read, {sum(v[0] == 'missing' for v in sd.files.values())} missing, {sum(v[0] == 'skipped' for v in sd.files.values())} skipped; "
            f"{sd.seconds:.0f}s")
    n_cal = set_calendars(data)
    if check_only:
        out.mkdir(parents=True, exist_ok=True)
        files_frame(data).to_csv(out / "files.csv", index=False)
        series_frame(data).to_csv(out / "series.csv", index=False)
        bad = files_frame(data).query("status != 'ok'")
        log(f"check only: no loss computed. {len(bad)} model files missing or skipped" + ("" if not len(bad) else ":\n" + bad.to_string(index=False)))
        log(f"fold calendars: {n_cal}; wrote {out}/files.csv and series.csv")
        return {"data": data, "models": mlist}
    info = {"title": "Round-three scores", "label": label, "configs": configs, "n_passed": len(configs), "need": need, "n_boot": n_boot,
            "pool_boot": pool_boot, "n_calendars": n_cal, "stein_plain": stein_plain, "stein_aligned": stein_aligned,
            "written": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    if drop is not None:   # resolved before anything is computed: a bad row stops the run here
        plan, report = drop_plan(drop, data, drop_scope)
    log("all folds:")
    full = compute(data, mlist, len(configs), need, n_boot, pool_boot, stein_plain, stein_aligned, log)
    sens = None
    if drop is not None:
        data_d = {c: restrict(sd, plan[c]) for c, sd in data.items()}
        empty = [c for c, sd in data_d.items() if not sd.fold_ids]
        data_d = {c: sd for c, sd in data_d.items() if sd.fold_ids}
        log(f"folds with a listed window left out ({drop_scope}):")
        sens = compute(data_d, mlist, len(configs), need, n_boot, pool_boot, stein_plain, stein_aligned, log)
        text = [f"Sensitivity (amendment A4): the folds that contain a window listed in `{Path(drop_windows).name}` are left out "
                f"(scope `{drop_scope}`: " + ("of the series that has the window" if drop_scope == "series" else "of every series with the same fold calendar")
                + f"). Windows listed: {len(report)}; in a test fold: {int(report.status.str.startswith('in a test fold').sum())}; "
                f"outside the test folds: {int(report.status.str.startswith('not in a test fold').sum())}; of names not passed: "
                f"{int(report.status.str.startswith('name not').sum())}. Folds left out: "
                + ("; ".join(f"{c}: " + ", ".join(f"fold {j} ({sd.fold_dates[j][0]} to {sd.fold_dates[j][1]})" for j in sd.dropped)
                             for c, sd in data_d.items() if sd.dropped) or "none") + ". All figures below are on the remaining windows."]
        info_d = {**info, "title": "Round-three scores, folds with floored windows left out", "drop_text": text, "names_without_folds": empty}
    out.mkdir(parents=True, exist_ok=True)
    write_set(out, "", "SCORES.md", full, data, mlist, info)
    if sens is not None:
        write_set(out, "drop_", "SCORES_DROP.md", sens, data_d, mlist, info_d)
        report.to_csv(out / "drop_windows.csv", index=False)
    seconds = round(time.time() - t_start, 1)
    (out / "summary.json").write_text(json.dumps({
        "written": info["written"], "label": label, "configs": configs, "models": mlist, "need": need, "stein_plain": stein_plain,
        "stein_aligned": stein_aligned, "drop_windows": str(drop_windows) if drop_windows else None, "drop_scope": drop_scope if drop_windows else None,
        "bootstrap": {"per_series": {"kind": "circular block", "block": "max(10, 5 x windows per day)", "n_boot": n_boot, "seed": SEED},
                      "pooled": {"kind": "folds, jointly within a fold calendar", "n_boot": pool_boot, "seed": SEED}},
        "fold_calendars": n_cal, "seconds": seconds,
        "series": {c: {"n_assets": sd.n_assets, "windows_per_day": sd.per_day, "n_test": sd.n_test, "n_folds": sd.n_folds,
                       "classical": sd.classical, "calendar": sd.calendar, "missing": [m for m, v in sd.files.items() if v[0] == "missing"],
                       "skipped": {m: v[1] for m, v in sd.files.items() if v[0] == "skipped"}} for c, sd in data.items()}}, indent=1))
    log(f"wrote {out}/SCORES.md" + (" and SCORES_DROP.md" if sens is not None else "") + f" and the csv files; {seconds:.0f}s")
    return {"data": data, "models": mlist, "full": full, "drop": sens, "seconds": seconds}


# ---------------------------------------------------------------- reproduction of published development figures

PUBLISHED_POOLED = [  # (model, reference label, mean, lo, hi in percent, series below both of 11 or None, source)
    ("r3_rob_slot", XS, -3.70, -5.72, -1.97, 10, "results/r3_robust/SUMMARY.md"),
    ("r3_rob_slot", CLASSICAL, -9.12, -10.56, -7.74, 10, "results/r3_robust/SUMMARY.md"),
    ("r3_rob_slot", "base_har_wins99", -5.68, -6.89, -4.32, None, "results/r3_robust/SUMMARY.md (as quoted in experiments/r3_avg_dev.py)"),
    ("r3_eig_aj", XS, -1.62, -5.22, 1.24, 9, "results/r3_eigframe/SUMMARY.md"),
    ("r3_eig_aj", CLASSICAL, -7.24, -8.83, -5.92, 9, "results/r3_eigframe/SUMMARY.md"),
    ("r3_avg", XS, -4.89, -7.91, -2.45, 11, "results/r3_avg/SUMMARY.md"),
]
AVG_NAME = {"rob+eig": "r3_avg"}   # results/r3_avg names the chosen candidate by its components


def dev_check(res: dict, out: Path, log=print) -> pd.DataFrame:
    """Compare with published development figures. One row per figure: here, published, difference."""
    scored, pooled = res["full"]["scored"], res["full"]["pooled"]
    rows = []

    def add(kind, where, what, here, pub, source, rel=True):
        d = abs(here - pub)
        rows.append({"kind": kind, "where": where, "figure": what, "here": here, "published": pub, "abs_diff": d,
                     "rel_diff": d / abs(pub) if rel and pub else np.nan, "source": source})

    inv = {v: k for k, v in LOSS_NAME.items()}
    for c, s in scored.items():   # 1. single-model mean losses, 2. the pair rows the old scorer has
        p = ROOT / "results" / "f9_scores" / "final" / c / "models.csv"
        if p.exists():
            d = pd.read_csv(p).set_index("model")
            for m in s["present"]:
                if m in d.index:
                    for k in LOSSES:
                        add("model mean loss (f9 models.csv)", c, f"{m} {LOSS_NAME[k]}", s["means"][m][k], float(d.loc[m, k]), str(p.relative_to(ROOT)))
        p = ROOT / "results" / "f9_scores" / "final" / c / "questions.csv"
        if p.exists():
            q = pd.read_csv(p)
            for r in q[q.status == "ok"].to_dict("records"):
                mine = s["pairs"].get((r["A"], r["B"], inv[r["loss"]]))
                if mine is None:
                    continue
                for col in ("rel", "ci95_lo", "ci95_hi", "dm_stat", "folds_A_better"):
                    if np.isfinite(r[col]):
                        add("pair: rel, interval, DM, folds (f9 questions.csv)", c, f"{r['A']} vs {r['B']} {r['loss']} {col}", float(mine[col]),
                            float(r[col]), str(p.relative_to(ROOT)), rel=False)
    p = ROOT / "results" / "r3_avg" / "pairs.csv"
    if p.exists():
        for r in pd.read_csv(p).to_dict("records"):
            a = AVG_NAME.get(r["A"], r["A"])
            mine = scored.get(r["config"], {}).get("pairs", {}).get((a, r["B_label"], inv[r["loss"]]))
            if mine is None:
                continue
            for col in ("loss_A", "loss_B"):
                add("pair: mean losses (r3_avg pairs.csv)", r["config"], f"{a} vs {r['B_label']} {r['loss']} {col}", float(mine[col]), float(r[col]),
                    str(p.relative_to(ROOT)))
            for col in ("rel", "ci95_lo", "ci95_hi", "dm_stat", "folds_A_better"):
                add("pair: rel, interval, DM, folds (r3_avg pairs.csv)", r["config"], f"{a} vs {r['B_label']} {r['loss']} {col}", float(mine[col]),
                    float(r[col]), str(p.relative_to(ROOT)), rel=False)
    p = ROOT / "results" / "r3_avg" / "pooled.csv"
    if p.exists() and len(scored) == len(DEV):
        for r in pd.read_csv(p).to_dict("records"):
            a = AVG_NAME.get(r["A"], r["A"])
            mine = pooled[(pooled.A == a) & (pooled.reference == r["reference"]) & (pooled.loss == r["loss"])]
            if len(mine) != 1:
                continue
            for col in ("mean", "lo", "hi", "series_A_better"):
                add("pooled: mean, interval, series better (r3_avg pooled.csv)", "all development", f"{a} vs {r['reference']} {r['loss']} {col}",
                    float(mine.iloc[0][col]), float(r[col]), str(p.relative_to(ROOT)), rel=False)
    if len(scored) == len(DEV):
        for a, lab, mean, lo, hi, both, src in PUBLISHED_POOLED:
            mine = pooled[(pooled.A == a) & (pooled.reference == lab) & (pooled.loss == "Stein")]
            if len(mine) != 1:
                continue
            for col, pub in (("mean", mean), ("lo", lo), ("hi", hi)):
                add("pooled Stein, percent, quoted to 0.01 (summaries)", "all development", f"{a} vs {lab} Stein {col} (percent)",
                    100 * float(mine.iloc[0][col]), pub, src, rel=False)
            if both is not None:
                add("series below both (summaries)", "all development", f"{a} series below both", float(mine.iloc[0]["series_below_both"]),
                    float(both), src, rel=False)
    d = pd.DataFrame(rows)
    d.to_csv(out / "reproduction.csv", index=False)
    L = ["# Reproduction of published development figures", "",
         f"`experiments/r3_test_score.py --dev-check` on {', '.join(scored)}. {len(d)} figures compared; all of them in `reproduction.csv`.", "",
         "| kind | figures | largest absolute difference | largest relative difference | where the largest is |", "|---|---|---|---|---|"]
    for kind, g in d.groupby("kind", sort=False):
        col = "rel_diff" if g.rel_diff.notna().any() else "abs_diff"
        w = g.loc[g[col].idxmax()]
        L.append(f"| {kind} | {len(g)} | {g.abs_diff.max():.3g} | {'' if g.rel_diff.isna().all() else f'{g.rel_diff.max():.3g}'} | "
                 f"{w['where']}: {w['figure']} (here {w['here']:.10g}, published {w['published']:.10g}; {w['source']}) |")
    L += ["", "Model means and pair rows are compared at full precision with the csv files of the earlier scorers; the pooled figures "
          "quoted in the summaries are rounded to 0.01 points there, so a difference up to 0.005 is rounding.", ""]
    (out / "REPRODUCTION.md").write_text("\n".join(L))
    log(f"wrote {out}/REPRODUCTION.md ({len(d)} figures)")
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Score the stored forecasts of the round-three models on the names given.")
    ap.add_argument("--configs", nargs="+", required=True, help="names of spdcov.data.standard_series (spaces or commas)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", nargs="+", default=None, help="replaces the default list")
    ap.add_argument("--label", default="")
    ap.add_argument("--need", type=int, default=NEED, help="series below both references that the rule asks for")
    ap.add_argument("--stein-plain", default=None, help="the r3_stein_* name of the proposal's step model fitted by Stein loss")
    ap.add_argument("--stein-aligned", default=None, help="the r3_stein_* name of the aligned design fitted by Stein loss")
    ap.add_argument("--drop-windows", type=Path, default=None, help="csv: name, index (or name, date, slot)")
    ap.add_argument("--drop-scope", choices=("series", "calendar"), default="series")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--pool-boot", type=int, default=POOL_BOOT)
    ap.add_argument("--check-only", action="store_true", help="check the series and the forecast files; compute no loss")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dev-check", action="store_true", help="development names only: compare with published figures")
    args = ap.parse_args()
    configs = [c for x in args.configs for c in x.split(",") if c]
    models = [m for x in args.models for m in x.split(",") if m] if args.models else None
    if args.dev_check and any(c not in DEV for c in configs):
        raise SystemExit("--dev-check takes development names only: " + " ".join(DEV))
    res = run(configs, args.out, models=models, label=args.label, need=args.need, stein_plain=args.stein_plain,
              stein_aligned=args.stein_aligned, drop_windows=args.drop_windows, drop_scope=args.drop_scope, n_boot=args.n_boot,
              pool_boot=args.pool_boot, check_only=args.check_only, overwrite=args.overwrite, log=lambda s: print(s, flush=True))
    if args.dev_check and not args.check_only:
        dev_check(res, args.out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
