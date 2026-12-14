"""Round 2, item 1: clean targets. Encoder / decoder trained to map one half-sample estimate of a window to
the other half-sample estimate of the same window (noise2noise), against the linear methods given the same
two copies.

    py -m experiments.a11_noise2noise --configs daily w70 w70+slot six35 six35+slot --jobs 6
    py -m experiments.a11_noise2noise --configs tick_w70 tick_six15 tick_w15 --folds 0 3 6 9 12 --jobs 6
    py -m experiments.a11_noise2noise --summarise

Data. For every window two estimates A, B from alternate returns (experiments.a1_common.halves). They share
the true covariance and, if returns are serially independent given the covariance path, have independent
estimation noise. The chart is the Frechet mean of the training halves (per slot with "+slot"); xa, xb are
the chart coordinates.

Why it is a clean target. For any map f, E|f(xa) - xb|^2 = E|f(xa) - s|^2 + E|xb - s|^2 with s = E[xb | truth],
so the minimiser is E[s | xa] and fitting the noise of xa cannot lower the loss. The last term is the noise
of one half, estimated without knowing s by |xa - xb|^2 / 2. Hence

    distance to the truth^2 = (error against the other half, both directions) - |xa - xb|^2 / 2

("truth2"; exact in chart coordinates, where squared distances are squared log-Euclidean distances of the
whitened matrices; also reported with AIRM distances, where it is a first-order statement). The truth here
is the expected half-sample log-matrix, which differs from the log of the true covariance by the estimator's
log-bias, a multiple of the identity that the same for both halves.

Methods at latent dimension d (fitted on the training rows of the fold only):
  identity      f(x) = x: truth2 = the noise of one half        mean  f(x) = 0: truth2 = the whole signal
  tpca          tangent PCA of the pooled halves (round 1's method: directions of signal + noise variance)
  cpca          principal directions of the symmetrised cross-covariance of the two halves, projection
  cpca_gain     the same with the Wiener factor of each direction
  rrr           reduced-rank ridge regression of the other half on this half (the best linear map of rank d;
                penalty chosen on the validation block); ridge_full = no rank constraint
  ae_self       the autoencoder of round 1 on the pooled halves (target = input)
  ae_n2n        the same network, target = the other half
  ae_n2n_init   with linear paths started at rrr
  grae_n2n_l*   ae_n2n + lambda * |z[:2] - PHATE-2 of the full-sample training matrices|^2
Linear methods at d = 2, 3, 4, 8, 16, 32; networks at d = 2 and 8 (ae_n2n also at 32; lambda 0.1 only at 8), seeds 0, 1, 2.
Bar series only (the tick series are the confirmation set for forecasting): the denoised matrix of window t
as a forecast of the full-sample matrix of window t + 1, times the scalar level correction of round 1 fitted
on the validation block; "_den2" averages the denoised halves, "_denf" denoises the full-sample matrix.
"*_next" are the same model classes trained directly on (window t -> window t + 1) pairs of full matrices.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import a1_common as c1

OUT = c1.OUT
PARTS = OUT / "a11_parts"
LIN_DIMS = (2, 3, 4, 8, 16, 32)
NET_DIMS = (2, 8)
FC_METHODS = ("tpca|8", "cpca_gain|8", "rrr|8", "rrr|16", "ridge_full|0", "ae_self|8", "ae_n2n|8", "ae_n2n_init|8", "grae_n2n_l1|8")
REFERENCES = ("ewma", "ewma_slotm", "riem_ewma_bc_dt", "riem_har_bc_dt", "le_har_bc_dl", "har_slotm_q", "ae_tpca8_ar_resb", "ae_slot_tpca8_ar_resb", "ae_slot_ae8_ar_resb")


def run_task(config: str, fold_id: int, seeds=(0, 1, 2)) -> None:
    import torch
    torch.set_num_threads(1)
    from spdcov import airm
    from spdcov import autoencoder as ae
    from spdcov import evaluate as ev
    from spdcov.data import standard_folds, standard_series

    clock = c1.Clock(f"{config} fold {fold_id}")
    name, by_slot = c1.split(config)
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    cov, slot = series.cov, series.slot
    ha, hb, ok = c1.halves(name, series)
    tr_all, te_all = fold.train, fold.test
    tr, te = tr_all[ok[tr_all]], te_all[ok[te_all]]      # windows with a usable pair of halves (fits and scores of the halves)
    ntr = len(tr)
    chart = ae.Chart.fit(np.concatenate([ha[tr], hb[tr]]), np.concatenate([slot[tr], slot[tr]]), by_slot)
    hi = int(te_all.max()) + 1
    xa, xb, xf = chart.to_x(ha[:hi], slot[:hi]), chart.to_x(hb[:hi], slot[:hi]), chart.to_x(cov[:hi], slot[:hi])
    xa[~ok[:hi]] = xb[~ok[:hi]] = xf[~ok[:hi]]            # forecasts only: where a half is unusable the full matrix stands in
    x, y = ae.interleave_pairs(xa[tr], xb[tr])
    sq = lambda u, v: ((u - v) ** 2).sum(1)
    ad2 = lambda u, v: airm.dist(airm.expm(airm.unvech(u)), airm.expm(airm.unvech(v))) ** 2
    noise_t, noise_a = 0.5 * float(sq(xa[te], xb[te]).mean()), 0.5 * float(ad2(xa[te], xb[te]).mean())
    base = {"config": config, "fold": fold_id, "n_train": ntr, "n_test": len(te), "share_ok": float(ok[np.r_[tr_all, te_all]].mean()), "noise_half": noise_t, "noise_half_airm": noise_a,
            "noise_half_train": 0.5 * float(sq(xa[tr], xb[tr]).mean()), "full_minus_halves2": float(sq(xf[te], 0.5 * (xa[te] + xb[te])).mean())}
    forecast = not name.startswith("tick_")
    n_val = max(int(round(0.15 * len(tr_all))), 1)
    val = tr_all[-n_val:]
    val = val[val >= 1]
    te_n2n, te = te, te_all                                # forecasts are made for every test window
    rows, fc, kept = [], {}, {}

    def evaluate(model: str, d: int, seed: int, f, **extra):
        t = te_n2n
        fa, fb = f(xa[t]), f(xb[t])
        cross = 0.5 * float(sq(fa, xb[t]).mean() + sq(fb, xa[t]).mean())
        cross_a = 0.5 * float(ad2(fa, xb[t]).mean() + ad2(fb, xa[t]).mean())
        rows.append(dict(base, model=model, d=d, seed=seed, cross=cross, truth2=cross - noise_t, cross_airm=cross_a, truth2_airm=cross_a - noise_a,
                         self=0.5 * float(sq(fa, xa[t]).mean() + sq(fb, xb[t]).mean()),
                         cross_train=0.5 * float(sq(f(xa[tr]), xb[tr]).mean() + sq(f(xb[tr]), xa[tr]).mean()), **extra))
        if forecast and (f"{model}|{d}" in FC_METHODS) and seed in (-1, seeds[0]):
            den2 = lambda idx: chart.from_x(0.5 * (f(xa[idx - 1]) + f(xb[idx - 1])), slot[idx])
            denf = lambda idx: chart.from_x(f(xf[idx - 1]), slot[idx])
            for tag, g in (("den2", den2), ("denf", denf)):
                k = ae._level_factor(g(val), cov[val])
                put(f"{model}{d}_{tag}", k * g(te), level_factor=k)

    def put(fname: str, f_te: np.ndarray, **info):
        fc[fname] = {"qlike": ev.loss_qlike(f_te, cov[te]), "frobenius": ev.loss_frobenius(f_te, cov[te]), "airm": ev.loss_airm(f_te, cov[te]),
                     "gmv_var": ev.gmv_realized_variance(f_te, cov[te])}
        kept[fname] = info

    apply = lambda code: (lambda v: code.decode(code.encode(v)))
    evaluate("identity", 0, -1, lambda v: v)
    evaluate("mean", 0, -1, lambda v: 0.0 * v)
    full, r_full = ae.select_ridge(x, y, None)
    evaluate("ridge_full", 0, -1, full, ridge=r_full)
    ridge_d = {}
    for d in LIN_DIMS:
        evaluate("tpca", d, -1, apply(ae.TangentPCA.fit(x, d)))
        evaluate("cpca", d, -1, ae.cross_pca(xa[tr], xb[tr], d))
        evaluate("cpca_gain", d, -1, ae.cross_pca(xa[tr], xb[tr], d, gain=True))
        code, ridge_d[d] = ae.select_ridge(x, y, d)
        evaluate("rrr", d, -1, code, ridge=ridge_d[d])
    clock("linear methods")

    # PHATE-2 of the full-sample training matrices, in AIRM units; one target row per (A -> B) and (B -> A) pair
    w_tr = chart.whiten(cov[tr], slot[tr])
    d_tr = c1.airm_distances(w_tr)
    e2 = np.repeat(ae.scale_to_distances(ae.phate_embedding(d_tr, (2,))[2], d_tr)[0], 2, axis=0)
    del d_tr
    clock("PHATE target")
    for d in NET_DIMS + (32,):
        nets = {"ae_n2n": (ae.AESpec(latent=d), y, None, None)}
        if d in NET_DIMS:
            start = lambda xr, yr, _d=d: (lambda c: (c.enc, c.dec))(ae.reduced_rank(xr, yr, _d, ridge_d[_d]))
            nets.update({
                "ae_self": (ae.AESpec(latent=d), None, None, None),
                "ae_n2n_init": (ae.AESpec(latent=d, linear_skip=True, pca_init=True), y, None, start),
                "grae_n2n_l1": (ae.AESpec(latent=d, lam=1.0, n_reg=2), y, e2, None),
            })
            if d == 8:
                nets["grae_n2n_l0.1"] = (ae.AESpec(latent=d, lam=0.1, n_reg=2), y, e2, None)
        for model, (spec, target, emb, init) in nets.items():
            for seed in seeds:
                net, info = ae.fit_autoencoder(x, emb, spec, seed, y=target, init=init)
                evaluate(model, d, seed, apply(net), best_step=info["best_step"])
    clock("networks")

    if forecast:
        put("persistence", cov[te - 1])
        put("persistence_ds", chart.from_x(xf[te - 1], slot[te]))                      # with "+slot": last matrix moved to the slot of the target
        k = ae._level_factor(chart.from_x(0.5 * (xa[val - 1] + xb[val - 1]), slot[val]), cov[val])
        put("identity_den2", k * chart.from_x(0.5 * (xa[te - 1] + xb[te - 1]), slot[te]), level_factor=k)
        # the same model classes trained on (window t -> window t + 1) pairs of full-sample matrices
        xn, yn = xf[tr_all[1:] - 1], xf[tr_all[1:]]
        nxt = {"ridge_next": ae.select_ridge(xn, yn, None)[0], "rrr8_next": ae.select_ridge(xn, yn, 8)[0]}
        for seed in seeds[:1]:
            net, _ = ae.fit_autoencoder(xn, None, ae.AESpec(latent=8), seed, y=yn)
            nxt["ae8_next"] = apply(net)
        for fname, f in nxt.items():
            g = lambda idx, _f=f: chart.from_x(_f(xf[idx - 1]), slot[idx])
            k = ae._level_factor(g(val), cov[val])
            put(fname, k * g(te), level_factor=k)
        PARTS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(PARTS / f"{c1.part_name((config, fold_id))}_fc.npz", idx=te, **{f"{m}|{l}": v for m, per in fc.items() for l, v in per.items()})
    c1.write_part(PARTS, (config, fold_id), {"rows": rows, "forecast_info": kept, "seconds": clock.seconds})
    print(f"done {config} fold {fold_id} in {clock.seconds} s", flush=True)


# ----------------------------------------------------------------------------- tables and figures

PAIRS = (("ae_n2n", "rrr", "nonlinearity: network vs best linear map of the same rank"),
         ("ae_n2n_init", "rrr", "nonlinearity: network started at the linear map vs that map"),
         ("grae_n2n_l1", "ae_n2n", "regulariser, lambda 1"), ("grae_n2n_l0.1", "ae_n2n", "regulariser, lambda 0.1"),
         ("ae_n2n", "ae_self", "clean target vs own input, network"), ("rrr", "tpca", "clean target vs own input, linear"),
         ("cpca", "tpca", "cross-covariance directions vs PCA directions"), ("cpca_gain", "cpca", "Wiener factor"), ("rrr", "cpca_gain", "regression vs cross PCA"))


def summarise() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spdcov import evaluate as ev
    from spdcov.data import forecast_path, standard_series

    df = pd.DataFrame(c1.load_parts(PARTS, "rows"))
    df.to_csv(OUT / "a11_rows.csv", index=False)
    configs = list(dict.fromkeys(df.config))
    keys = ["cross", "truth2", "truth2_airm", "self", "cross_train", "noise_half", "noise_half_airm"]
    pf = df.groupby(["config", "model", "d", "fold"])[keys].mean()          # seeds averaged within a fold
    g = pf.groupby(["config", "model", "d"])
    summ = g.mean().join(g[["truth2", "truth2_airm"]].sem().add_suffix("_se_folds")).join(g.size().rename("n_folds"))
    seeds = df[df.seed >= 0].groupby(["config", "model", "d", "seed"]).truth2.mean().groupby(["config", "model", "d"]).std().rename("truth2_sd_seeds")
    summ = summ.join(seeds).reset_index()
    summ.to_csv(OUT / "a11_summary.csv", index=False)
    comp = []
    t2 = pf.truth2.unstack("fold")
    for cfg in configs:
        for a, b, what in PAIRS:
            for d in LIN_DIMS:
                if (cfg, a, d) in t2.index and (cfg, b, d) in t2.index:
                    diff = (t2.loc[(cfg, a, d)] - t2.loc[(cfg, b, d)]).dropna()
                    comp.append(dict(config=cfg, question=what, a=a, b=b, d=d, a_truth2=t2.loc[(cfg, a, d)].mean(), b_truth2=t2.loc[(cfg, b, d)].mean(),
                                     diff=diff.mean(), se_folds=diff.sem(), folds_a_lower=int((diff < 0).sum()), n_folds=len(diff)))
        if (cfg, "ae_n2n", 32) in t2.index:
            diff = (t2.loc[(cfg, "ae_n2n", 32)] - t2.loc[(cfg, "ridge_full", 0)]).dropna()
            comp.append(dict(config=cfg, question="nonlinearity without a bottleneck: network d = 32 vs full-rank ridge", a="ae_n2n", b="ridge_full", d=32,
                             a_truth2=t2.loc[(cfg, "ae_n2n", 32)].mean(), b_truth2=t2.loc[(cfg, "ridge_full", 0)].mean(), diff=diff.mean(), se_folds=diff.sem(),
                             folds_a_lower=int((diff < 0).sum()), n_folds=len(diff)))
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "a11_comparisons.csv", index=False)

    # figure: distance to the truth by latent dimension
    style = {"tpca": ("black", "-", "tangent PCA (pooled halves)"), "cpca_gain": ("tab:green", "-", "cross-covariance PCA with Wiener factor"),
             "rrr": ("tab:red", "-", "reduced-rank regression (linear optimum)"), "ae_self": ("tab:blue", ":", "autoencoder, target = input"),
             "ae_n2n": ("tab:blue", "-", "autoencoder, target = other half"), "ae_n2n_init": ("tab:cyan", "-", "the same, started at the regression"),
             "grae_n2n_l1": ("tab:orange", "-", "GRAE lambda 1, target = other half")}
    for suffix, group in (("", [c for c in configs if not c.startswith("tick_")]), ("_tick", [c for c in configs if c.startswith("tick_")])):
        if not group:
            continue
        fig, axes = plt.subplots(1, len(group), figsize=(4.4 * len(group), 4.2), squeeze=False)
        for j, cfg in enumerate(group):
            ax = axes[0, j]
            q = summ[summ.config == cfg]
            for m, (col, ls, lab) in style.items():
                s = q[q.model == m].sort_values("d")
                if len(s):
                    ax.errorbar(s.d, s.truth2, yerr=s.truth2_se_folds, color=col, ls=ls, marker="o", ms=3.5, lw=1.2, capsize=2, label=lab)
            for m, lab, ls in (("identity", "one half as it is (its noise)", "--"), ("ridge_full", "full-rank ridge", "-."), ("mean", "Frechet mean only (all signal)", ":")):
                v = q[q.model == m].truth2
                if len(v):
                    ax.axhline(float(v.iloc[0]), color="gray", ls=ls, lw=1)
                    ax.text(33, float(v.iloc[0]), lab + " ", ha="right", va="bottom", fontsize=6.5, color="gray")
            ax.set_xscale("log", base=2)
            ax.set_xticks(LIN_DIMS, LIN_DIMS)
            ax.set_xlabel("latent dimension")
            ax.set_title(f"{cfg} ({int(q.n_folds.max())} folds)", fontsize=10)
            if j == 0:
                ax.set_ylabel("squared distance to the truth (test)\nerror against the other half minus the half's noise")
                ax.legend(fontsize=6.5)
        fig.tight_layout()
        fig.savefig(OUT / f"a11_truth_by_dim{suffix}.png", dpi=150)
        plt.close(fig)

    # forecasts: per-observation losses of every fold, with the saved forecasts of the other experiments on the same windows
    fc_rows, tests = [], []
    for cfg in configs:
        files = sorted(PARTS.glob(f"{cfg}_*_fc.npz"), key=lambda p: int(p.stem.split("_")[-2]))
        if not files:
            continue
        parts = [np.load(p) for p in files]
        idx = np.concatenate([p["idx"] for p in parts])
        names = sorted({k.split("|")[0] for k in parts[0].files if "|" in k})
        per = {m: {l: np.concatenate([p[f"{m}|{l}"] for p in parts]) for l in ("qlike", "frobenius", "airm", "gmv_var")} for m in names}
        name, _ = c1.split(cfg)
        series = standard_series(name)
        for ref in REFERENCES:
            path = forecast_path(name, ref)
            if path.exists():
                f = np.load(path)["F"][idx]
                if np.isfinite(f).all():
                    per["saved:" + ref] = {"qlike": ev.loss_qlike(f, series.cov[idx]), "frobenius": ev.loss_frobenius(f, series.cov[idx]),
                                           "airm": ev.loss_airm(f, series.cov[idx]), "gmv_var": ev.gmv_realized_variance(f, series.cov[idx])}
        for m, v in per.items():
            fc_rows.append(dict(config=cfg, model=m, n=len(idx), n_folds=len(files), **{l: float(a.mean()) for l, a in v.items()}))
        for m in per:
            for ref in ("persistence", "saved:ewma", "saved:ae_slot_tpca8_ar_resb", "saved:ae_tpca8_ar_resb", "saved:riem_har_bc_dt"):
                if ref in per and m != ref and not m.startswith("saved:"):
                    for l in ("qlike", "frobenius"):
                        dm = ev.diebold_mariano(per[m][l], per[ref][l])
                        tests.append(dict(config=cfg, model=m, against=ref, loss=l, mean_diff=dm["mean_diff"], stat=dm["stat"], p=dm["p"]))
    if fc_rows:
        fct = pd.DataFrame(fc_rows)
        for l in ("qlike", "frobenius"):
            ref = fct[fct.model == "saved:ewma"].set_index("config")[l]
            fct[l + "_rel_ewma"] = fct[l] / fct.config.map(ref)
        fct.to_csv(OUT / "a11_forecast_losses.csv", index=False)
        pd.DataFrame(tests).to_csv(OUT / "a11_forecast_dm.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_rows", 600, "display.float_format", "{:.3f}".format):
        print(summ.pivot_table(index=["config", "model"], columns="d", values="truth2").to_string())
        print(comp[comp.d.isin([2, 8, 32])].drop(columns=["a", "b"]).to_string(index=False))
        if fc_rows:
            print(fct.sort_values(["config", "qlike"]).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["daily", "w70", "w70+slot", "six35", "six35+slot"])
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarise:
        return summarise()
    from spdcov.data import standard_folds, standard_series
    tasks = []
    for cfg in args.configs:
        n = len(standard_folds(standard_series(c1.split(cfg)[0])))
        tasks += [(cfg, f) for f in (args.folds if args.folds is not None else range(n))]
    tasks.sort(key=lambda t: (-t[1], t[0]))
    c1.run_tasks(run_task, tasks, args.jobs, PARTS, args.force)
    summarise()


if __name__ == "__main__":
    main()
