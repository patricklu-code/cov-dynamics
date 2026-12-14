"""r3_rob_inject: what one-window spikes in the test period cost each model afterwards (development series).

    py -m experiments.r3_rob_inject --configs tick_w35 tick_half ... [--jobs 6] [--factor 1000] [--round r13]

The development test blocks contain no event of the size of the copper windows of July 2025 (those are in the
first 200 training days of every fold), so the value of the robust parts as insurance cannot be read from the
development scores. Here one window of every test block is contaminated: the variance of one asset is multiplied
by 1 + factor (an additive rank-one term, the signature of a single jump of one asset; window and asset drawn with
seed 0, never in the last day of a block). Every model is run on the contaminated series exactly as on the clean
one (later folds have the earlier spikes in their training rows). Scored: the Stein loss against the CLEAN
measurements on the test windows that were not contaminated, next to the same model's loss on the clean series,
and the same restricted to the day after each spike.

Models: the candidates of experiments.r3_rob_models and, recomputed on the contaminated series with their own
frozen code, fin_riem_ar_xs, base_har_wins99, base_har_arith (their clean-series forecasts are the stored ones).
Outputs: results/r3_robust/inject/<config>.json and TABLE.md.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import f0_final, f1_final
from experiments import r3_rob_common as C
from experiments import r3_rob_models as M
from spdcov import base_models as bm
from spdcov.data import CovSeries
from spdcov.riem_round2 import run_folds, sanitize

OUT = C.OUT / "inject"
REFS = ("fin_riem_ar_xs", "base_har_wins99", "base_har_arith")


def contaminate(series, folds, factor: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    cov = series.cov.copy()
    n = cov.shape[1]
    events = []
    for f in folds:
        last = max(1, len(f.test) - series.per_day)
        t = int(f.test[rng.integers(0, last)])
        i = int(rng.integers(0, n))
        cov[t, i, i] *= 1.0 + factor
        events.append((t, i))
    s = CovSeries(cov, series.day, series.slot, series.dates, series.roots, series.window, series.step, series.shrink,
                  label=series.name + "+spikes")
    return s, events


def _har(config: str, model: str, factor: float):
    series, folds, idx = C.setup(config)
    dirty, _ = contaminate(series, folds, factor)
    ctx = bm.Ctx(dirty, C.get_panel(config), folds, cache_dir=None)
    f, _ = bm.run_core(ctx, f0_final.make_core(model), "none")
    return model, bm.check_spd(f, idx, model)


def run_config(config: str, n_jobs: int, factor: float, rnd: str | None = None) -> dict:
    from joblib import Parallel, delayed
    t0 = time.time()
    series, folds, idx = C.setup(config)
    dirty, events = contaminate(series, folds, factor)
    if rnd is None:
        make, refs = M.candidates, REFS
    else:                                             # the variants of a development round, without the references
        from experiments.r3_rob_dev import _Maker
        make, refs = _Maker(rnd, {"config": config}), ()
    names = list(make(series.per_day))
    Fc, _ = run_folds(make, series.cov, series.slot, folds, names=names, chunks=[names], n_jobs=n_jobs)
    Fd, _ = run_folds(make, dirty.cov, dirty.slot, folds, names=names, chunks=[names], n_jobs=n_jobs)
    if refs:
        G, _ = run_folds(f1_final.make, dirty.cov, dirty.slot, folds, names=["fin_riem_ar_xs"], chunks=[["fin_riem_ar_xs"]], n_jobs=n_jobs)
        Fd.update(G)
        Fd.update(dict(Parallel(n_jobs=2)(delayed(_har)(config, m, factor) for m in REFS[1:])))
    sanitize(Fc, series.cov, idx)
    rep = sanitize(Fd, dirty.cov, idx)
    for m in refs:
        Fc[m] = np.full(series.cov.shape, np.nan)
        Fc[m][idx] = C.load_ref(config, m, idx)
    hit = np.array([t for t, _ in events])
    keep = ~np.isin(idx, hit)
    after = np.zeros(len(idx), bool)
    for t in hit:
        after |= (idx > t) & (idx <= t + series.per_day)
    after &= keep
    rows = {}
    for m in list(names) + list(refs):
        lc = C.losses(Fc[m][idx], series.cov[idx])["qlike"]
        ld = C.losses(Fd[m][idx], series.cov[idx])["qlike"]
        rows[m] = {"clean": float(lc[keep].mean()), "spiked": float(ld[keep].mean()), "cost": float(ld[keep].mean() / lc[keep].mean() - 1),
                   "clean_day_after": float(lc[after].mean()), "spiked_day_after": float(ld[after].mean()),
                   "worst_window_ratio": float((ld[keep] / lc[keep]).max()), "replaced": rep.get(m, 0)}
    out = {"config": config, "factor": factor, "events": [{"t": t, "date": str(np.asarray(series.dates)[series.day[t]]), "slot": int(series.slot[t]),
                                                            "asset": series.roots[i]} for t, i in events],
           "windows_scored": int(keep.sum()), "windows_day_after": int(after.sum()), "models": rows, "seconds": round(time.time() - t0, 1)}
    C.write_json(OUT / (f"{config}.json" if rnd is None and factor == 1000.0 else f"{rnd or 'cand'}_x{factor:g}_{config}.json"), out)
    print(f"{config}: {time.time() - t0:.0f}s  " + "  ".join(f"{m} {r['clean']:.4f}->{r['spiked']:.4f}" for m, r in rows.items()), flush=True)
    return out


def table(res: list[dict]) -> str:
    L = [f"## Cost of one spike per test block (variance of one asset x {1 + res[0]['factor']:g} in one window)", "",
         "Stein loss against the clean measurements on the test windows that were not contaminated: clean series -> contaminated series "
         "(change); in brackets the same on the day after each spike.", "",
         "| model | " + " | ".join(r["config"] for r in res) + " |", "|---|" + "---|" * len(res)]
    for m in res[0]["models"]:
        cells = []
        for r in res:
            x = r["models"][m]
            cells.append(f"{x['clean']:.3f} -> {x['spiked']:.3f} ({100 * x['cost']:+.1f}%) [{x['clean_day_after']:.2f} -> {x['spiked_day_after']:.2f}]")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--factor", type=float, default=1000.0)
    ap.add_argument("--round", default=None, help="the variants of a round of r3_rob_dev instead of the candidates (no references)")
    args = ap.parse_args()
    res = [run_config(c, min(args.jobs, 6), args.factor, args.round) for c in args.configs]
    OUT.mkdir(parents=True, exist_ok=True)
    name = "TABLE.md" if args.round is None and args.factor == 1000.0 else f"TABLE_{args.round or 'cand'}_x{args.factor:g}.md"
    (OUT / name).write_text(table(res))
    print(table(res))


if __name__ == "__main__":
    main()
