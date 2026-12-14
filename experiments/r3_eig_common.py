"""Shared helpers of the eigen-frame experiments (idea 2, round three): series, references, scoring, runner.

Development names only by default. The validation names (`hold_*`) are opened by r3_eig_validate.py, once.
The test names (`pre_*`, `pre17_*`) are refused here; only the frozen script r3_eig_final.py takes them.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from spdcov import eigframe as ef
from spdcov import evaluate as ev
from spdcov.data import ROOT, standard_folds, standard_series

OUT = ROOT / "results" / "r3_eigframe"
FORECASTS = ROOT / "results" / "forecasts"
DEV_BARS = ["v2_daily", "v2_half", "v2_w70", "v2_six35"]
DEV_TICK = ["tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35", "tick_six15"]
DEV = DEV_BARS + DEV_TICK
HOLD = ["hold_daily", "hold_half", "hold_w70", "hold_six35", "hold_tick_daily", "hold_tick_half", "hold_tick_w70",
        "hold_tick_w35", "hold_tick_w15", "hold_tick_six35", "hold_tick_six15"]
REFS = ["base_har_arith", "base_har_geocorr", "base_har_wins99", "fin_riem_ar_xs", "base_ewma", "base_dcc_wins99",
        "fin_le_kf_xs", "ae_final_tpca"]
MAIN_REFS = ["base_har_arith", "base_har_geocorr", "base_har_wins99", "fin_riem_ar_xs"]
BREAKS = ["2025-04-03", "2025-10-02", "2026-03-06"]
SEED = 0
N_BOOT = 2000


def check_name(name: str, allow_hold: bool = False) -> None:
    if name.startswith(("pre_", "pre17_", "pre_wide_")):
        raise SystemExit(f"{name}: a test name; only experiments/r3_eig_final.py may be run on it")
    if name.startswith("hold_") and not allow_hold:
        raise SystemExit(f"{name}: a validation name; use experiments/r3_eig_validate.py (run once)")


class Data:
    """A series with its folds. drop: assets removed from the matrices (a principal submatrix)."""

    def __init__(self, name: str, drop: tuple[str, ...] = (), allow_hold: bool = False):
        check_name(name, allow_hold)
        s = standard_series(name)
        self.name, self.series = name, s
        self.roots = list(s.roots)
        self.keep = np.array([i for i, r in enumerate(self.roots) if r not in drop])
        self.cov = s.cov if len(self.keep) == len(self.roots) else s.cov[:, self.keep][:, :, self.keep]
        self.slot, self.day = s.slot, s.day
        self.per_day = s.per_day
        self.folds = standard_folds(s)
        self.idx = ev.test_index(self.folds)
        self.fold_pos = [np.flatnonzero(np.isin(self.idx, f.test)) for f in self.folds]
        self.block = max(10, 5 * self.per_day)
        self.dates = s.dates[s.day]


def sub(f: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return f[:, keep][:, :, keep]


def hg_keep(roots: list[str]) -> np.ndarray | None:
    return np.array([i for i, r in enumerate(roots) if r != "HG"]) if "HG" in roots else None


def losses(f: np.ndarray, c: np.ndarray, roots: list[str]) -> dict:
    """Per-window Stein and Frobenius loss, and the same on the matrices with copper (HG) removed."""
    out = {"qlike": ev.loss_qlike(f, c), "frobenius": ev.loss_frobenius(f, c)}
    k = hg_keep(roots)
    if k is not None:
        out["qlike_xhg"] = ev.loss_qlike(sub(f, k), sub(c, k))
        out["frobenius_xhg"] = ev.loss_frobenius(sub(f, k), sub(c, k))
    return out


def ref_losses(data: Data, refresh: bool = False) -> dict:
    """Per-window losses of the reference forecasts on the test indices (cached)."""
    path = OUT / "refs" / f"{data.name}.npz"
    if path.exists() and not refresh:
        with np.load(path) as z:
            return {m: {k.split("|")[1]: z[k] for k in z.files if k.startswith(m + "|")} for m in {k.split("|")[0] for k in z.files}}
    out = {}
    c = data.series.cov[data.idx]
    for m in REFS:
        p = FORECASTS / data.name / f"{m}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            f = z["F"][data.idx]
        if not np.isfinite(f).all():
            continue
        out[m] = losses(f, c, data.roots)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{m}|{k}": v for m, d in out.items() for k, v in d.items()})
    return out


def boot_index(t: int, block: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block))
    starts = rng.integers(0, t, (n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(block)[None, None]) % t).reshape(n_boot, -1)[:, :t]


def compare(a: np.ndarray, b: np.ndarray, block: int, fold_pos: list[np.ndarray], bi: np.ndarray | None = None) -> dict:
    """A against B from per-window losses: rel = mean A / mean B - 1 (negative: A better), 95% circular
    block-bootstrap interval of the ratio of means, Diebold-Mariano (small-sample correction), folds won."""
    bi = boot_index(len(a), block) if bi is None else bi
    ma = np.concatenate([a[bi[i:i + 200]].mean(1) for i in range(0, len(bi), 200)])
    mb = np.concatenate([b[bi[i:i + 200]].mean(1) for i in range(0, len(bi), 200)])
    lo, hi = np.quantile(ma / mb - 1.0, [0.025, 0.975])
    dm = ev.diebold_mariano(a, b)
    wins = int(sum(a[p].mean() < b[p].mean() for p in fold_pos))
    return {"loss_a": float(a.mean()), "loss_b": float(b.mean()), "rel": float(a.mean() / b.mean() - 1.0), "lo": float(lo),
            "hi": float(hi), "dm": float(dm["stat"]), "p": float(dm["p"]), "wins": wins, "folds": len(fold_pos)}


# ---------------------------------------------------------------------------------------------- running variants

def variant_path(stage: str, config: str, variant: str, tag: str = "") -> Path:
    return OUT / stage / (config + tag) / f"{variant}.npz"


def run_variant(config: str, variant: str, spec: ef.Spec, grid: list[dict] | None, stage: str, drop: tuple[str, ...] = (),
                allow_hold: bool = False, keep_forecast: bool = False, force: bool = False) -> dict:
    """Run one specification on all folds of one configuration and store its per-window losses (not the
    forecasts) with the record of every fold. Returns the mean losses."""
    tag = "__x" + "_".join(drop) if drop else ""
    path = variant_path(stage, config, variant, tag)
    if path.exists() and not force:
        with np.load(path) as z:
            return {"config": config + tag, "variant": variant, "qlike": float(z["qlike"].mean()), "frobenius": float(z["frobenius"].mean()),
                    "cached": True}
    t0 = time.time()
    data = Data(config, drop, allow_hold)
    F, infos = ef.run_series(data.cov, data.slot, data.day, data.folds, spec, grid)
    f = F[data.idx]
    if not np.isfinite(f).all() or np.linalg.eigvalsh(f)[:, 0].min() <= 0:
        raise ValueError(f"{config} {variant}: a forecast is missing or not positive definite")
    roots = [data.roots[i] for i in data.keep]
    ls = losses(f, data.cov[data.idx], roots)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **ls, **({"F": F} if keep_forecast else {}))
    meta = {"config": config, "variant": variant, "drop": list(drop), "spec": asdict(spec), "grid": grid, "folds": infos,
            "seconds": round(time.time() - t0, 1), "n_test": int(len(data.idx)), "fallback": int(sum(i["fallback"] for i in infos))}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    return {"config": config + tag, "variant": variant, "qlike": float(ls["qlike"].mean()), "frobenius": float(ls["frobenius"].mean()),
            "seconds": meta["seconds"]}


def run_many(tasks: list[tuple], stage: str, jobs: int = 6, **kw) -> list[dict]:
    """tasks: (config, variant, spec, grid[, drop]). At most `jobs` processes (never more than 6)."""
    from joblib import Parallel, delayed
    jobs = min(jobs, 6)

    def one(t):
        config, variant, spec, grid = t[:4]
        drop = t[4] if len(t) > 4 else ()
        try:
            return run_variant(config, variant, spec, grid, stage, drop, **kw)
        except Exception as e:  # noqa: BLE001
            import traceback
            return {"config": config, "variant": variant, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}

    return Parallel(n_jobs=jobs)(delayed(one)(t) for t in tasks)


def _fold_task(config: str, k: int, variants: dict, drop: tuple[str, ...], allow_hold: bool, keep: bool = False) -> tuple[int, dict]:
    """All `variants` ({name: (spec, grid)}) on fold k of one configuration, sharing the prepared series."""
    data = Data(config, drop, allow_hold)
    fold = data.folds[k]
    roots = [data.roots[i] for i in data.keep]
    cache: dict = {}
    out = {}
    for name, (spec, grid) in variants.items():
        t0 = time.time()
        try:
            f, info = ef.forecast_fold(data.cov, data.slot, data.day, fold.train, fold.test, spec, grid, cache=cache)
            if not np.isfinite(f).all() or np.linalg.eigvalsh(f)[:, 0].min() <= 0:
                raise ValueError("a forecast is missing or not positive definite")
            info["seconds"] = round(time.time() - t0, 2)
            out[name] = (losses(f, data.cov[fold.test], roots), info) + ((f,) if keep else ())
        except Exception as e:  # noqa: BLE001
            import traceback
            out[name] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        for prep in cache.values():                      # keep the alignment, means, frames and smooth matrices; drop the
            for key in [q for q in prep._cache if isinstance(q, tuple) and q[0] in ("panel", "rest")]:   # per-variant panels
                del prep._cache[key]
    return k, out


def run_stage(configs: list[str], variants: dict, stage: str, drop: tuple[str, ...] = (), allow_hold: bool = False, jobs: int = 6,
              force: bool = False, keep_forecast: bool = False) -> list[str]:
    """Run {name: (spec, grid)} on every fold of every configuration, one process per (configuration, fold), at most
    6 at a time; store per-window losses and the fold records per (configuration, variant) as run_variant does.
    Variants already stored are skipped. Returns the error messages."""
    from joblib import Parallel, delayed
    tag = "__x" + "_".join(drop) if drop else ""
    todo, meta = {}, {}
    for c in configs:
        need = {v: sg for v, sg in variants.items()
                if force or not (variant_path(stage, c, v, tag).exists() and variant_path(stage, c, v, tag).with_suffix(".json").exists())}
        if need:
            d = Data(c, drop, allow_hold)
            todo[c] = need
            meta[c] = (len(d.folds), d.idx, [f.test for f in d.folds], d.cov.shape[0], d.cov.shape)
    tasks = [(c, k) for c in sorted(todo, key=lambda c: -meta[c][3]) for k in range(meta[c][0])]
    res = Parallel(n_jobs=min(jobs, 6))(delayed(_fold_task)(c, k, todo[c], drop, allow_hold, keep_forecast) for c, k in tasks)
    errors = []
    for c in todo:
        n_folds, idx, tests, _, shape = meta[c]
        per = {k: out for (cc, _), (k, out) in zip(tasks, res) if cc == c}
        for v, (spec, grid) in todo[c].items():
            bad = [f"{c} {v} fold {k}: {per[k][v]}" for k in range(n_folds) if isinstance(per[k][v], str)]
            if bad:
                errors += bad
                continue
            ls = {key: np.full(len(idx), np.nan) for key in per[0][v][0]}
            for k in range(n_folds):
                pos = np.searchsorted(idx, tests[k])
                for key in ls:
                    ls[key][pos] = per[k][v][0][key]
            if any(np.isnan(x).any() for x in ls.values()):
                errors.append(f"{c} {v}: losses missing")
                continue
            path = variant_path(stage, c, v, tag)
            path.parent.mkdir(parents=True, exist_ok=True)
            extra = {}
            if keep_forecast:
                F = np.full(shape, np.nan)
                for k in range(n_folds):
                    F[tests[k]] = per[k][v][2]
                extra["F"] = F
            np.savez_compressed(path, **ls, **extra)
            infos = [per[k][v][1] for k in range(n_folds)]
            rec = {"config": c, "variant": v, "drop": list(drop), "spec": asdict(spec), "grid": grid, "folds": infos,
                   "seconds": round(sum(i["seconds"] for i in infos), 1), "n_test": int(len(idx)),
                   "fallback": int(sum(i["fallback"] for i in infos))}
            path.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=str))
    return errors


def fold_rel(a: np.ndarray, b: np.ndarray, fold_pos: list[np.ndarray]) -> np.ndarray:
    """Per fold: (mean loss of A in the fold - mean loss of B in the fold) / mean loss of B over the series."""
    return np.array([(a[p].mean() - b[p].mean()) / b.mean() for p in fold_pos])


def pooled(rel_by_config_fold: list[np.ndarray], n_boot: int = 5000, seed: int = SEED) -> dict:
    """Pooled relative loss difference over series and folds (the plan's criterion: fold-level, all series): the
    mean over the series of the mean over folds of fold_rel; 95% interval from a bootstrap over folds (the folds
    are the same calendar blocks in every series, so a resampled fold is taken in all series together). Series
    with fewer folds are padded with NaN and ignored. Same definition as experiments/r3_rob_common.pooled."""
    f = max(len(r) for r in rel_by_config_fold)
    x = np.full((len(rel_by_config_fold), f), np.nan)
    for i, r in enumerate(rel_by_config_fold):
        x[i, : len(r)] = r
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, f, (n_boot, f))
    means = np.array([np.nanmean(np.nanmean(x[:, p], axis=1)) for p in pick])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(np.nanmean(np.nanmean(x, axis=1))), "lo": float(lo), "hi": float(hi), "series": len(rel_by_config_fold), "folds": f}


def load_variant(stage: str, config: str, variant: str, tag: str = "") -> dict | None:
    p = variant_path(stage, config, variant, tag)
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files if k != "F"}


def variants_of(stage: str, config: str, tag: str = "") -> list[str]:
    d = OUT / stage / (config + tag)
    return sorted(p.stem for p in d.glob("*.npz")) if d.exists() else []


def pct(x: float, digits: int = 1) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def table(stage: str, configs: list[str], variants: list[str] | None = None, refs: list[str] = MAIN_REFS, loss: str = "qlike",
          tag: str = "") -> list[dict]:
    """Rows: one per (config, variant): mean loss and rel against each reference with interval, DM p, folds."""
    rows = []
    for config in configs:
        data = Data(config, allow_hold=config.startswith("hold_"))
        rl = ref_losses(data)
        bi = boot_index(len(data.idx), data.block)
        for v in (variants or variants_of(stage, config, tag)):
            d = load_variant(stage, config, v, tag)
            if d is None or loss not in d:
                continue
            row = {"config": config, "variant": v, "loss": float(d[loss].mean())}
            for r in refs:
                if r in rl and loss in rl[r]:
                    row[r] = compare(d[loss], rl[r][loss], data.block, data.fold_pos, bi)
            rows.append(row)
    return rows


def md_table(rows: list[dict], refs: list[str] = MAIN_REFS) -> str:
    L = ["| config | variant | loss | " + " | ".join(f"vs {r} [95%] (DM p; folds)" for r in refs) + " |", "|---|---|---|" + "---|" * len(refs)]
    for r in rows:
        cells = []
        for m in refs:
            c = r.get(m)
            cells.append("" if c is None else f"{pct(c['rel'])} [{pct(c['lo'])}, {pct(c['hi'])}] ({c['p']:.3f}; {c['wins']}/{c['folds']})")
        L.append(f"| {r['config']} | {r['variant']} | {r['loss']:.4f} | " + " | ".join(cells) + " |")
    return "\n".join(L)
