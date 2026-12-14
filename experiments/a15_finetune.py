"""Round 2, item 1, a second look at the nonlinearity with clean targets.

    py -m experiments.a15_finetune --configs w70 tick_w70 tick_w15 tick_six15 --folds 0 3 6 9 12 --jobs 3
    py -m experiments.a15_finetune --summarise

Why. In a11 the network that starts at the best linear map of rank d (reduced-rank regression of one half on
the other) ended at that map in almost every fit (step 0 selected). The cause is an artefact of that start,
not the absence of structure: the start was the map without its constant, i.e. a map through the origin of
the chart. The chart is centred on all training rows, the early-stopping run is fitted on the rows before
the validation block, and the level moves between the two (item 4). In its first hundred steps the network
learns the level of the fit rows, the validation error rises by that drift (0.4 to 0.5, against a possible
gain of 0.1 to 0.2) and never comes back below its starting value. Here the start includes the constant
(spdcov.autoencoder.linear_start), and the question is also asked in a way that needs no optimiser.

1. Gentler fine-tuning from the same start (same network, same data, same validation block):
     ft_all   all weights, learning rate 1e-4
     ft_nl    linear paths frozen at the reduced-rank map, only the nonlinear paths trained, learning rate 3e-4
   both up to 8,000 steps, patience 60 evaluations; seeds 0, 1.
   The same two without early stopping, on all training rows, for a fixed number of steps (ft_all_s1000, _s3000;
   ft_nl_s300, _s1000, _s3000). The step counts were written down before the run and all are reported; none is
   selected. They show what training does when the validation block does not get a veto.
2. No optimiser at all: ridge regression of the residual of the linear map (other half minus prediction) on
   the products z_i z_j of its codes, penalty chosen on the validation block. The noise of the other half is
   independent of the codes, so any out-of-sample gain is structure of the signal.
     rrr_lin    residual on the codes only (a rank-d linear correction: should be nil)
     rrr_quad   residual on the codes and their products (a quadratic decoder on the same linear encoder)
     full_quad  the full-rank ridge map plus products of the 8 leading codes (is anything quadratic left after
                the best linear map of any rank)

Setting and error measure as in a11_noise2noise (truth2 = error against the other half, both directions, minus
the noise of one half); d = 2 and 8; differences between methods do not depend on the noise estimate.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import a1_common as c1

OUT = c1.OUT
PARTS = OUT / "a15_parts"
DIMS = (2, 8)
QUAD_RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
FIXED_STEPS = {"ft_all": (1000, 3000), "ft_nl": (300, 1000, 3000)}


def quad_correction(ae, x, y, fit_map, fit_code, quad: bool):
    """Predictor of the residual y - map(x) from the codes of x (and their products). fit_map(x, y) and
    fit_code(x, y) return the linear map and the code on the rows they are given. The penalty is chosen on the
    last 15% of the rows with map and code fitted on the rows before them; then everything is refitted on all rows."""
    cut = len(x) - max(int(round(0.15 * len(x))), 1)
    m, c = fit_map(x[:cut], y[:cut]), fit_code(x[:cut], y[:cut])
    key = "quadratic_new" if quad else "linear_new"
    score = {r: ae.curvature_r2(c.encode(x[:cut]), y[:cut] - m(x[:cut]), c.encode(x[cut:]), y[cut:] - m(x[cut:]), r)[key] for r in QUAD_RIDGES}
    best = max(score, key=score.get)
    m, c = fit_map(x, y), fit_code(x, y)
    z_tr, r_tr = c.encode(x), y - m(x)
    fit = ae.curvature_r2(z_tr, r_tr, z_tr, r_tr, best)
    if quad:
        return fit["predict"], best, score[best]
    # the linear-only predictor is not returned by curvature_r2: refit it here in the same way
    mu, sd = z_tr.mean(0), np.maximum(z_tr.std(0), 1e-12)
    beta = ae._ridge((z_tr - mu) / sd, r_tr, best)
    return (lambda z: np.column_stack([np.ones(len(z)), (z - mu) / sd]) @ beta), best, score[best]


def run_task(config: str, fold_id: int, seeds=(0, 1)) -> None:
    import torch
    torch.set_num_threads(1)
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    clock = c1.Clock(f"{config} fold {fold_id}")
    name, by_slot = c1.split(config)
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    slot = series.slot
    ha, hb, ok = c1.halves(name, series)
    tr, te = fold.train[ok[fold.train]], fold.test[ok[fold.test]]
    chart = ae.Chart.fit(np.concatenate([ha[tr], hb[tr]]), np.concatenate([slot[tr], slot[tr]]), by_slot)
    to_x = lambda h, idx: chart.to_x(h[idx], slot[idx])
    xa_tr, xb_tr, xa_te, xb_te = to_x(ha, tr), to_x(hb, tr), to_x(ha, te), to_x(hb, te)
    x, y = ae.interleave_pairs(xa_tr, xb_tr)
    sq = lambda u, v: ((u - v) ** 2).sum(1)
    noise = 0.5 * float(sq(xa_te, xb_te).mean())
    base = {"config": config, "fold": fold_id, "n_train": len(tr), "n_test": len(te), "noise_half": noise}
    rows = []

    def evaluate(model: str, d: int, seed: int, f, **extra):
        cross = 0.5 * float(sq(f(xa_te), xb_te).mean() + sq(f(xb_te), xa_te).mean())
        rows.append(dict(base, model=model, d=d, seed=seed, cross=cross, truth2=cross - noise, **extra))

    apply = lambda code: (lambda v: code.decode(code.encode(v)))
    full, r_full = ae.select_ridge(x, y, None)
    evaluate("ridge_full", 0, -1, full, ridge=r_full)
    code8 = fit8 = None
    for d in DIMS:
        code, ridge = ae.select_ridge(x, y, d)
        fit_d = lambda xr, yr, _d=d, _r=ridge: ae.reduced_rank(xr, yr, _d, _r)
        if d == 8:
            code8, fit8 = code, fit_d
        evaluate("rrr", d, -1, code, ridge=ridge)
        for model, quad in (("rrr_lin", False), ("rrr_quad", True)):
            pred, pen, val_r2 = quad_correction(ae, x, y, fit_d, fit_d, quad)
            evaluate(model, d, -1, lambda v, _c=code, _p=pred: _c(v) + _p(_c.encode(v)), ridge=pen, val_r2_of_residual=val_r2)
        clock(f"d = {d}: linear and quadratic")
        start = lambda xr, yr, _d=d, _r=ridge: ae.linear_start(ae.reduced_rank(xr, yr, _d, _r))
        kw = dict(latent=d, linear_skip=True, pca_init=True, max_steps=8000, patience=60)
        for model, spec in (("ft_all", ae.AESpec(lr=1e-4, **kw)), ("ft_nl", ae.AESpec(lr=3e-4, skip_lr_scale=0.0, **kw))):
            for seed in seeds:
                net, info = ae.fit_autoencoder(x, None, spec, seed, y=y, init=start)
                evaluate(model, d, seed, apply(net), best_step=info["best_step"])
            for steps in FIXED_STEPS[model]:
                for seed in seeds:
                    net, _ = ae._train(x, None, None, None, spec, seed, steps, y, None, start)
                    net.eval()
                    evaluate(f"{model}_s{steps}", d, seed, apply(net), best_step=steps)
        clock(f"d = {d}: fine-tuning")
    pred, pen, val_r2 = quad_correction(ae, x, y, lambda xr, yr: ae.reduced_rank(xr, yr, None, r_full), fit8, True)
    evaluate("full_quad", 0, -1, lambda v: full(v) + pred(code8.encode(v)), ridge=pen, val_r2_of_residual=val_r2)
    c1.write_part(PARTS, (config, fold_id), {"rows": rows, "seconds": clock.seconds})
    print(f"done {config} fold {fold_id} in {clock.seconds} s", flush=True)


def summarise() -> None:
    df = pd.DataFrame(c1.load_parts(PARTS))
    if df.empty:
        print("no parts")
        return
    df.to_csv(OUT / "a15_rows.csv", index=False)
    by_fold = df.groupby(["config", "model", "d", "fold"], as_index=False).agg(truth2=("truth2", "mean"), best_step=("best_step", "median"), val_r2=("val_r2_of_residual", "mean"))
    ref = {0: "ridge_full", 2: "rrr", 8: "rrr"}
    out = []
    for (config, model, d), g in by_fold.groupby(["config", "model", "d"]):
        base = by_fold[(by_fold.config == config) & (by_fold.model == ref[d]) & (by_fold.d == d)].set_index("fold").truth2
        diff = g.set_index("fold").truth2 - base
        out.append(dict(config=config, d=d, model=model, truth2=g.truth2.mean(), reference=ref[d], minus_reference=diff.mean(),
                        se_folds=diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan, folds_lower=int((diff < -1e-12).sum()), n_folds=len(diff),
                        median_best_step=g.best_step.median(), share_fits_step0=float((df[(df.config == config) & (df.model == model) & (df.d == d)].best_step == 0).mean()) if model in FIXED_STEPS else np.nan,
                        val_r2_of_residual=g.val_r2.mean()))
    summ = pd.DataFrame(out).sort_values(["config", "d", "model"])
    summ.to_csv(OUT / "a15_summary.csv", index=False)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["w70", "tick_w70", "tick_w15", "tick_six15"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 3, 6, 9, 12])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    if not args.summarise:
        tasks = [(c, f) for f in args.folds for c in args.configs]
        print(f"{len(tasks)} tasks", flush=True)
        c1.run_tasks(run_task, tasks, min(args.jobs, c1.MAX_JOBS), PARTS, args.force)
    summarise()


if __name__ == "__main__":
    main()
