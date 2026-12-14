"""Shared code of the round-three Stein-fit experiments (idea 4): the variants, the fold runner and the scorer.

Forecasts of development variants go to results/r3_stein/forecasts/<config>/<variant>.npz (not to the shared
results/forecasts folder, which holds frozen lists only); the frozen references are read from results/forecasts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from spdcov import evaluate as ev
from spdcov import steinfit as sf
from spdcov.data import ROOT, standard_folds, standard_series
from spdcov.riem_models import Ctx

OUT = ROOT / "results" / "r3_stein"
FDIR = OUT / "forecasts"
SHARED = ROOT / "results" / "forecasts"
DEV = ("v2_daily", "v2_half", "v2_w70", "v2_six35", "tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35", "tick_six15")
HOLD = ("hold_daily", "hold_half", "hold_w70", "hold_six35", "hold_tick_daily", "hold_tick_half", "hold_tick_w70", "hold_tick_w35",
        "hold_tick_w15", "hold_tick_six35", "hold_tick_six15")
REFS = ("fin_riem_ar", "fin_le_ar", "fin_riem_ar_xs", "base_har_arith", "base_har_geocorr", "base_har_wins99", "base_ewma")
FROZEN_LAGS = (1, 2, 4, 8, 16, 32, 64)
FROZEN_RIDGES = (0.0, 0.01, 0.1, 1.0)
FRAME_RIDGES = (0.1, 1.0, 10.0)
SEED = 0


def guard(config: str) -> None:
    """The test names are never loaded by an experiment of this idea; the frozen script is the only entry for them."""
    if config.startswith(("pre_", "pre17_", "pre_wide_")):
        raise SystemExit(f"{config}: test names are run with experiments/r3_stein_final.py only")


def variants(per_day: int) -> dict:
    """Every development variant, by name. Stage 1: the plain model, least squares against Stein. Stage 2: extensions.
    Stage 3: the aligned design and the log-chart twin."""
    S = sf.SteinAR
    FZ = dict(lags=FROZEN_LAGS, ridges=FROZEN_RIDGES)       # the grid of the frozen model
    v = {
        # -- stage 1: the plain model, least squares against Stein
        "ls": lambda: S(fit="ls", intercept=None, val="airm", **FZ),            # = fin_riem_ar (checked)
        "ls_k": lambda: S(fit="ls", **FZ),                                      # + training scale factor; grid by Stein loss
        "st_a": lambda: S(intercept=None),
        "st_ab": lambda: S(),
        # -- stage 2a: is it the tails? Stein fit on winsorised targets; Stein fit anchored at the least-squares solution
        "stw99_ab": lambda: S(clip=0.99),
        "stw99_ab_rc": lambda: S(clip=0.99, recal=True),
        "stw95_ab_rc": lambda: S(clip=0.95, recal=True),
        "st_anchor": lambda: S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,)),
        # -- stage 2b: extensions under the Stein fit (each against st_ab) and under the winsorised Stein fit (against
        #    stw95_ab_rc), since the plain Stein fit of the dynamics is dominated by a few windows
        "st_dec": lambda: S(shape="decay", ridges=(0.0,)),
        "st_split": lambda: S(split=True),
        "st_slotb": lambda: S(intercept="slot"),
        "st_slotcoef": lambda: S(intercept="slot", slot_coef=True),
        "st_levels": lambda: sf.LevelsAR(),
        "stw95_dec": lambda: S(shape="decay", ridges=(0.0,), clip=0.95, recal=True),
        "stw95_split": lambda: S(split=True, clip=0.95, recal=True),
        "stw95_slotb": lambda: S(intercept="slot", clip=0.95, recal=True),
        "stw95_slotcoef": lambda: S(intercept="slot", slot_coef=True, clip=0.95, recal=True),
        "stw95_levels": lambda: sf.LevelsAR(clip=0.95, recal=True),
        # -- stage 2c: least-squares dynamics, Stein-fitted calibration (each against ls_k9, the same grid)
        "ls_k9": lambda: S(fit="ls"),
        "ls_slotk": lambda: S(fit="hybrid", intercept="slot"),
        "hy_gain": lambda: S(fit="hybrid", gain="one"),
        "hy_gain2": lambda: S(fit="hybrid", gain="split"),
        "hy_gain2_slot": lambda: S(fit="hybrid", gain="split", intercept="slot"),
        "hy_frame": lambda: S(fit="hybrid", frame="one"),
        "hy_frame_slot": lambda: S(fit="hybrid", frame="slot", intercept="slot"),
        "ls_k_on": lambda: sf.OnlineScale(S(fit="ls")),
        "ls_slotk_on": lambda: sf.OnlineScale(S(fit="hybrid", intercept="slot")),
        "ls_dec_k": lambda: S(fit="ls", shape="decay", ridges=(0.0,)),
        # -- stage 2d: combinations of what helped in 2a and 2c
        "hy_frame_slot_on": lambda: sf.OnlineScale(S(fit="hybrid", frame="slot", intercept="slot")),
        "hy_frame_slot_r01": lambda: S(fit="hybrid", frame="slot", intercept="slot", frame_ridge=0.1),
        "hyw99_frame_slot": lambda: S(fit="hybrid", frame="slot", intercept="slot", clip=0.99),
        "st_anchor_on": lambda: sf.OnlineScale(S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,))),
        "sta_frame_slot": lambda: S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,), frame="slot", intercept="slot"),
        "sta_frame_slot_on": lambda: sf.OnlineScale(S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,), frame="slot", intercept="slot")),
        # -- stage 2e: a pull to the long-run mean (one more regressor: the Log of the training Frechet mean at the last matrix)
        "ls_rev_k9": lambda: S(fit="ls", revert=True),
        "ls_rev_k9_on": lambda: sf.OnlineScale(S(fit="ls", revert=True)),
        "st_rev_anchor": lambda: S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,), revert=True),
        "xs_ls_rev_k9": lambda: sf.AlignedStein(S(fit="ls", revert=True)),
        "xs_ls_rev_k9_on": lambda: sf.AlignedStein(sf.OnlineScale(S(fit="ls", revert=True))),
        "xs_le_ls_rev_k9": lambda: sf.AlignedStein(S(geom="le", fit="ls", revert=True)),
        "xs_hy_frame_slot": lambda: sf.AlignedStein(S(fit="hybrid", frame="slot", intercept="slot")),
        # -- stage 2f: the slot frame intercept refined (winsorised fit, validated ridge), plain and aligned
        "hy_frame_slot_v": lambda: S(fit="hybrid", frame="slot", intercept="slot", frame_ridges=FRAME_RIDGES),
        "hyw99_frame_slot_v": lambda: S(fit="hybrid", frame="slot", intercept="slot", clip=0.99, frame_ridges=FRAME_RIDGES),
        "hyw95_frame_slot": lambda: S(fit="hybrid", frame="slot", intercept="slot", clip=0.95),
        "staw99_frame_slot": lambda: S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,), frame="slot", intercept="slot", clip=0.99),
        "xs_hyw99_frame_slot": lambda: sf.AlignedStein(S(fit="hybrid", frame="slot", intercept="slot", clip=0.99)),
        "xs_hy_frame_slot_v": lambda: sf.AlignedStein(S(fit="hybrid", frame="slot", intercept="slot", frame_ridges=FRAME_RIDGES)),
        "xs_hyw99_frame_slot_v": lambda: sf.AlignedStein(S(fit="hybrid", frame="slot", intercept="slot", clip=0.99, frame_ridges=FRAME_RIDGES)),
        # -- stage 3: the log-chart twin and the aligned design
        "le_ls_k9": lambda: S(geom="le", fit="ls"),
        "le_st_ab": lambda: S(geom="le"),
        "le_st_anchor": lambda: S(geom="le", anchors=(0.3, 3.0, 30.0), ridges=(0.01,)),
        "xs_ls_k_fz_on": lambda: sf.AlignedStein(sf.OnlineScale(S(fit="ls", val="airm", **FZ))),   # ~ fin_riem_ar_xs
        "xs_ls_k9": lambda: sf.AlignedStein(S(fit="ls")),
        "xs_ls_k9_on": lambda: sf.AlignedStein(sf.OnlineScale(S(fit="ls"))),
        "xs_ls_slotk": lambda: sf.AlignedStein(S(fit="hybrid", intercept="slot")),
        "xs_ls_slotk_on": lambda: sf.AlignedStein(sf.OnlineScale(S(fit="hybrid", intercept="slot"))),
        "xs_st_ab": lambda: sf.AlignedStein(S()),
        "xs_st_ab_on": lambda: sf.AlignedStein(sf.OnlineScale(S())),
        "xs_st_anchor": lambda: sf.AlignedStein(S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,))),
        "xs_st_anchor_on": lambda: sf.AlignedStein(sf.OnlineScale(S(anchors=(0.3, 3.0, 30.0), ridges=(0.01,)))),
        "xs_hy_frame": lambda: sf.AlignedStein(S(fit="hybrid", frame="one")),
        "x_ls_k9": lambda: sf.AlignedStein(S(fit="ls"), stretch=False),
        "x_st_ab": lambda: sf.AlignedStein(S(), stretch=False),
        "xs_le_ls_k9": lambda: sf.AlignedStein(S(geom="le", fit="ls")),
        "xs_le_ls_k9_on": lambda: sf.AlignedStein(sf.OnlineScale(S(geom="le", fit="ls"))),
        "xs_le_st_ab": lambda: sf.AlignedStein(S(geom="le")),
        "xs_le_st_anchor": lambda: sf.AlignedStein(S(geom="le", anchors=(0.3, 3.0, 30.0), ridges=(0.01,))),
    }
    return v


def _work(config: str, names: list[str], fold_ids: list[int], make=variants):
    series = standard_series(config)
    folds = standard_folds(series)
    ctx = Ctx(series.cov, series.slot)
    models = make(ctx.per_day)
    out = []
    for i in fold_ids:
        fold = folds[i]
        for name in names:
            m = models[name]()
            t0 = time.time()
            params = m.fit(ctx, fold.train)
            f = m.predict(ctx, params, fold.test)
            d = m.describe(params)
            d.update(m.diagnostics(ctx, params, fold.test))
            d["sec"] = round(time.time() - t0, 2)
            out.append((name, i, f, d))
            print(f"  {config} fold {i} {name}: {d['sec']}s", flush=True)
        ctx.clear_fold()
    return out


def run_config(config: str, names: list[str], n_jobs: int = 6, fold_ids=None, save: bool = True, make=variants, folder: Path | None = None):
    """Fit and forecast the named variants on the standard folds of one configuration, in at most n_jobs processes
    (folds are dealt to the workers in turn). Returns F: name -> (T, n, n), info: name -> list of dicts by fold."""
    guard(config)
    from joblib import Parallel, delayed
    series = standard_series(config)
    folds = standard_folds(series)
    every = list(range(len(folds))) if fold_ids is None else list(fold_ids)
    k = max(1, min(n_jobs, len(every)))
    parts = [every[::-1][j::k] for j in range(k)]            # the largest folds first, spread over the workers
    t0 = time.time()
    res = Parallel(n_jobs=k)(delayed(_work)(config, names, p, make) for p in parts)
    F = {n: np.full(series.cov.shape, np.nan) for n in names}
    info = {n: [None] * len(folds) for n in names}
    for chunk in res:
        for name, i, f, d in chunk:
            F[name][folds[i].test] = f
            info[name][i] = d
    if save:
        folder = FDIR / config if folder is None else folder
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            np.savez_compressed(folder / f"{name}.npz", F=F[name])
            (folder / f"{name}.json").write_text(json.dumps({"config": config, "variant": name, "per_fold": info[name]}, indent=1, default=float))
    print(f"{config}: {len(names)} variants, {len(every)} folds, {time.time() - t0:.0f}s", flush=True)
    return F, info


# ---------------------------------------------------------------------------------------------- scoring

def load_forecasts(config: str, names=None, refs=REFS, folder: Path | None = None) -> dict:
    """Frozen references from results/forecasts/<config>/ and this idea's variants from results/r3_stein/forecasts/."""
    out = {}
    for r in refs:
        p = SHARED / config / f"{r}.npz"
        if p.exists():
            out[r] = np.load(p)["F"]
    folder = FDIR / config if folder is None else folder
    files = sorted(folder.glob("*.npz")) if folder.exists() else []
    for p in files:
        if names is None or p.stem in names:
            out[p.stem] = np.load(p)["F"]
    return out


def boot_index(t: int, block: int, n_boot: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block))
    starts = rng.integers(0, t, (n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(block)[None, None]) % t).reshape(n_boot, -1)[:, :t]


def boot_means(x: np.ndarray, bi: np.ndarray, chunk: int = 200) -> np.ndarray:
    return np.concatenate([x[bi[a:a + chunk]].mean(1) for a in range(0, len(bi), chunk)])


def score_config(config: str, names=None, refs=REFS, n_boot: int = 2000, folder: Path | None = None, drop_dates=()) -> dict:
    """Per-window Stein and Frobenius losses of every forecast file on the test indices of the standard folds
    (identical points for all), bootstrap means (circular blocks of max(10, 5 * windows per day) windows, seed 0,
    the same resamples for all models, as experiments/f9_final.py) and the fold positions."""
    guard(config)
    series = standard_series(config)
    folds = standard_folds(series)
    idx = ev.test_index(folds)
    if drop_dates:                                  # a robustness view: the test windows of the named days are left out
        day = np.array([str(d)[:10] for d in series.dates])[series.day[idx]]
        idx = idx[~np.isin(day, list(drop_dates))]
    c = series.cov[idx]
    F = load_forecasts(config, names, refs, folder)
    per = {}
    for name, f in F.items():
        ft = f[idx]
        if not np.isfinite(ft).all():
            print(f"  {config}: {name} has missing forecasts on the test indices; skipped", flush=True)
            continue
        per[name] = {"qlike": ev.loss_qlike(ft, c), "frobenius": ev.loss_frobenius(ft, c),
                     "ratio": np.trace(np.linalg.solve(ft, c), axis1=-1, axis2=-2) / c.shape[-1]}
    block = max(10, 5 * series.per_day)
    bi = boot_index(len(idx), block, n_boot)
    bm = {m: {k: boot_means(per[m][k], bi) for k in ("qlike", "frobenius")} for m in per}
    fold_pos = [np.flatnonzero(np.isin(idx, f.test)) for f in folds]
    return {"config": config, "per": per, "boot": bm, "fold_pos": fold_pos, "n_test": len(idx), "n_folds": len(folds),
            "per_day": series.per_day, "n": c.shape[-1], "idx": idx, "dates": series.dates[series.day[idx]]}


def compare(sc: dict, a: str, b: str, loss: str = "qlike") -> dict:
    """A against B: rel = mean loss A / mean loss B - 1 (negative: A better) with the 95% bootstrap interval of the
    ratio, Diebold-Mariano (Newey-West, small-sample correction) and the folds in which A has the lower loss."""
    la, lb = sc["per"][a][loss], sc["per"][b][loss]
    dm = ev.diebold_mariano(la, lb)
    lo, hi = np.quantile(sc["boot"][a][loss] / sc["boot"][b][loss] - 1.0, [0.025, 0.975])
    wins = int(sum(la[p].mean() < lb[p].mean() for p in sc["fold_pos"]))
    return {"config": sc["config"], "A": a, "B": b, "loss": loss, "loss_A": float(la.mean()), "loss_B": float(lb.mean()),
            "rel": float(la.mean() / lb.mean() - 1.0), "lo": float(lo), "hi": float(hi), "dm": float(dm["stat"]), "p": float(dm["p"]),
            "folds": wins, "n_folds": sc["n_folds"]}


def pooled(scores: list[dict], a: str, b: str, loss: str = "qlike", n_boot: int = 5000, seed: int = SEED) -> dict:
    """Pooled comparison over series as in the plan: fold-level relative differences (loss A / loss B - 1 per fold and
    series), their mean, and a 95% interval from resampling folds (the same fold index in every series, since the
    series share their days)."""
    d = np.array([[sc["per"][a][loss][p].mean() / sc["per"][b][loss][p].mean() - 1.0 for p in sc["fold_pos"]] for sc in scores])
    rng = np.random.default_rng(seed)
    k = d.shape[1]
    pick = rng.integers(0, k, (n_boot, k))
    means = d[:, pick].mean((0, 2))
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"A": a, "B": b, "loss": loss, "mean_rel": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "series_A_better": int((np.array([sc["per"][a][loss].mean() < sc["per"][b][loss].mean() for sc in scores])).sum()),
            "n_series": len(scores)}


def fmt(r: dict, digits: int = 1) -> str:
    return f"{100 * r['rel']:+.{digits}f}% [{100 * r['lo']:+.{digits}f}, {100 * r['hi']:+.{digits}f}]"
