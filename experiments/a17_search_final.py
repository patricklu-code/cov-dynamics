"""Round 2, item 3: the search of a13 with its flawed candidates repaired, and the final table.

    py -m experiments.a17_search_final --jobs 8        # the missing final fits, then the tables
    py -m experiments.a17_search_final --summarise

Why. Two of the 14 candidates of a13 start at tangent PCA without its constant. In the early-stopping run
such a start carries the level of the validation block, its validation error at step 0 is lower than that
of any model fitted on the fit rows, it is selected at step 0, and "best" is then tangent PCA itself (see
a16_pca_start). This happened in about half of the cells of the 18-asset series at d = 2, 3, 4.

The repaired search, per (series, fold, d), uses only numbers that existed before any test error was read:
  candidates = the a13 candidates, except a PCA-started one that stopped at step 0,
               plus the three candidates of a16 (PCA start with its constant);
  the winner = the lowest validation error (same validation block and loss in a13 and a16).
If the winner is the a13 winner or an a16 candidate its three final fits exist already. Otherwise it is an
a13 runner-up, and this script runs its final fits (all training rows, seeds 0, 1, 2), exactly as a13 does.
"final" in the tables is the winner of the repaired search.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import a1_common as c1
from experiments.a13_datarich import CONFIGS, LONG, grid

OUT = c1.OUT
PARTS = OUT / "a17_parts"


def plan() -> pd.DataFrame:
    """One row per (config, fold, d): the winner of the repaired search and where its final fits are."""
    s13 = pd.DataFrame(c1.load_parts(OUT / "a13_parts", "search")).assign(source="a13")
    s16 = pd.DataFrame(c1.load_parts(OUT / "a16_parts", "search")).assign(source="a16")
    orig = s13.loc[s13.groupby(["config", "fold", "d"]).val_rec.idxmin()].set_index(["config", "fold", "d"]).cand
    flawed = s13.cand.str.contains("pcainit") & (s13.best_step == 0)
    pool = pd.concat([s13[~flawed], s16], ignore_index=True)
    win = pool.loc[pool.groupby(["config", "fold", "d"]).val_rec.idxmin()].set_index(["config", "fold", "d"])
    keys = [k for k in win.index if k in orig.index and (k[0], k[1]) in set(zip(s16.config, s16.fold))]
    out = win.loc[keys, ["cand", "source", "val_rec", "best_step"]].copy()
    out["a13_choice"] = orig.loc[keys]
    out["a13_choice_flawed"] = [bool(flawed[(s13.config == c) & (s13.fold == f) & (s13.d == d) & (s13.cand == orig.loc[(c, f, d)])].any()) for c, f, d in keys]
    out["where"] = np.where(out.source == "a16", "a16", np.where(out.cand == out.a13_choice, "a13", "a17"))
    return out.reset_index()


def run_task(config: str, fold_id: int, todo: list, seeds=(0, 1, 2)) -> None:
    import torch
    torch.set_num_threads(1)
    from spdcov import airm
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    clock = c1.Clock(f"{config} fold {fold_id}")
    name, by_slot = c1.split(config)
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    cov, slot = series.cov, series.slot
    tr, te = fold.train, fold.test
    chart = ae.Chart.fit(cov[tr], slot[tr], by_slot)
    w_tr, w_te = chart.whiten(cov[tr], slot[tr]), chart.whiten(cov[te], slot[te])
    x_tr, x_te = airm.vech(airm.logm(w_tr)), airm.vech(airm.logm(w_te))
    cands = grid()
    target = None
    if any(cands[c].get("lam", 0) > 0 for _, c in todo):
        d_tr = c1.airm_distances(w_tr)
        target = ae.scale_to_distances(ae.phate_embedding(d_tr, (2,))[2], d_tr)[0]
        del d_tr
        clock("PHATE target")
    rows = []
    for d, cand in todo:
        kw = dict(cands[cand])
        if "n_reg" in kw:
            kw["n_reg"] = min(d, kw["n_reg"])
        spec = ae.AESpec(latent=d, **LONG, **kw)
        for seed in seeds:
            net, info = ae.fit_autoencoder(x_tr, target if spec.lam > 0 else None, spec, seed)
            xh = net.decode(net.encode(x_te))
            rows.append(dict(config=config, fold=fold_id, d=d, seed=seed, model="refit", cand=cand, best_step=info["best_step"], val_rec=info["val_rec"],
                             airm2=float((airm.dist(w_te, airm.expm(airm.unvech(xh))) ** 2).mean()), tangent2=float(((x_te - xh) ** 2).sum(1).mean())))
        clock(f"d={d} {cand} done")
    c1.write_part(PARTS, (config, fold_id), {"rows": rows, "seconds": clock.seconds})
    print(f"done {config} fold {fold_id} in {clock.seconds} s", flush=True)


def summarise() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pl = plan()
    pl.to_csv(OUT / "a17_plan.csv", index=False)
    r13 = pd.DataFrame(c1.load_parts(OUT / "a13_parts", "rows"))
    r16 = pd.DataFrame(c1.load_parts(OUT / "a16_parts", "rows"))
    r17 = pd.DataFrame(c1.load_parts(PARTS, "rows"))
    src = {"a13": r13[r13.model == "best"], "a16": r16[r16.model == "start_c"], "a17": r17}
    parts, missing = [], 0
    for rec in pl.itertuples():
        q = src[rec.where]
        q = q[(q.config == rec.config) & (q.fold == rec.fold) & (q.d == rec.d)] if len(q) else q
        if len(q) and rec.where == "a17":
            q = q[q.cand == rec.cand]
        if not len(q):
            missing += 1
            continue
        parts.append(q[["config", "fold", "d", "seed", "airm2", "best_step"]].assign(model="final", cand=rec.cand, where=rec.where))
    final = pd.concat(parts, ignore_index=True)
    final.to_csv(OUT / "a17_final_rows.csv", index=False)
    cols = ["config", "d", "fold"]
    pf = final.groupby(cols).airm2.mean().rename("final").to_frame()
    for m in ("tpca", "tpca_quad", "best", "round1"):
        pf[m if m != "best" else "a13_best"] = r13[r13.model == m].groupby(cols).airm2.mean()
    pf["start_c"] = r16[r16.model == "start_c"].groupby(cols).airm2.mean()
    pf.reset_index().to_csv(OUT / "a17_by_fold.csv", index=False)
    out = []
    for (cfg, d), g in pf.groupby(level=["config", "d"]):
        rec = {"config": cfg, "d": d, "n_folds": len(g), "tpca": g.tpca.mean()}
        for m in ("final", "start_c", "a13_best", "round1", "tpca_quad"):
            diff = (g[m] - g.tpca).dropna()
            rec.update({m: g[m].mean(), f"{m}_minus_tpca": diff.mean(), f"{m}_se_folds": diff.sem(), f"{m}_folds_lower": int((diff < 0).sum()), f"{m}_rel": diff.mean() / g.tpca.mean()})
        diff = (g.final - g.tpca_quad).dropna()
        rec.update(final_minus_quad=diff.mean(), final_minus_quad_se=diff.sem(), final_sd_seeds=final[(final.config == cfg) & (final.d == d)].groupby("seed").airm2.mean().std())
        q = pl[(pl.config == cfg) & (pl.d == d)]
        rec.update(folds_a13_choice_flawed=int(q.a13_choice_flawed.sum()), folds_winner_pca_start_c=int((q["where"] == "a16").sum()), folds_winner_runner_up=int((q["where"] == "a17").sum()))
        out.append(rec)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "a17_summary.csv", index=False)
    pl.groupby(["config", "d", "source", "cand"]).size().rename("folds").reset_index().to_csv(OUT / "a17_choices.csv", index=False)

    configs = [c for c in CONFIGS if c in set(summ.config)]
    fig, axes = plt.subplots(1, len(configs), figsize=(4.2 * len(configs), 4.2), squeeze=False)
    style = {"final": ("tab:blue", "autoencoder, searched (repaired search)"), "start_c": ("tab:cyan", "autoencoder started at tangent PCA"),
             "tpca_quad": ("tab:green", "tangent PCA + products of scores (no network)")}
    for j, cfg in enumerate(configs):
        ax = axes[0, j]
        q = summ[summ.config == cfg].sort_values("d")
        for k, (m, (col, lab)) in enumerate(style.items()):
            ax.errorbar(np.arange(len(q)) + 0.12 * (k - 1), 100 * q[f"{m}_rel"], yerr=100 * q[f"{m}_se_folds"] / q.tpca, marker="o", ms=4, lw=1.2, capsize=2, color=col, label=lab)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(np.arange(len(q)), q.d)
        ax.set_xlabel("latent dimension")
        ax.set_title(f"{cfg} ({int(q.n_folds.iloc[0])} folds)", fontsize=10)
        if j == 0:
            ax.set_ylabel("test error relative to tangent PCA (%)\nbars: standard error over folds")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "a17_gain_by_dim.png", dpi=150)
    plt.close(fig)

    show = ["config", "d", "n_folds", "tpca", "final", "final_minus_tpca", "final_se_folds", "final_folds_lower", "final_rel", "final_sd_seeds", "start_c_minus_tpca", "start_c_se_folds",
            "a13_best_minus_tpca", "tpca_quad_minus_tpca", "tpca_quad_se_folds", "final_minus_quad", "final_minus_quad_se", "folds_a13_choice_flawed", "folds_winner_pca_start_c", "folds_winner_runner_up"]
    with pd.option_context("display.width", 330, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(f"cells without final fits: {missing}")
        print(summ[show].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    if not args.summarise:
        pl = plan()
        need = pl[pl["where"] == "a17"]
        tasks = [(c, int(f), [(int(d), cand) for d, cand in zip(g.d, g.cand)]) for (c, f), g in need.groupby(["config", "fold"])]
        tasks.sort(key=lambda t: -t[1])
        print(f"{len(need)} cells in {len(tasks)} tasks need final fits; winners by place: {pl['where'].value_counts().to_dict()}", flush=True)
        from joblib import Parallel, delayed
        todo = [t for t in tasks if args.force or not (PARTS / f"{t[0]}_{t[1]}.json").exists()]
        if todo:
            Parallel(n_jobs=min(args.jobs, c1.MAX_JOBS, len(todo)))(delayed(run_task)(*t) for t in todo)
    summarise()


if __name__ == "__main__":
    main()
