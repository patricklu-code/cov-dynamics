"""Question 2: is the affine-invariant distance mostly measuring the overall volatility level?

SPD(n) with the affine-invariant metric is the product of a line (log det, the level) and the unit-determinant
matrices (the shape): d^2(A, B) = (log det A - log det B)^2 / n + d^2(A / det A^(1/n), B / det B^(1/n)).
The experiment checks the identity on the data, reports the two parts for consecutive windows, the same slot
on the next day and random pairs, removes the measurement noise from each part with the split-half method of
g01 (the noise is almost all in the shape), and splits further into volatilities and correlations.

    OMP_NUM_THREADS=1 python -m experiments.g02_volume_shape
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from experiments.g00_common import FAMILY, JOBS, family_panel, SEED, STANDARD, Report, dump, load_config, outdir, pair_sets, plt, savefig
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import load_panel
from spdcov.rcov import shrink_to_diagonal

PAIR_TYPES = ["consecutive", "intraday", "overnight", "next_day_same_slot", "random"]
PARTS = ["airm", "level", "shape", "corr", "diag", "diag_level", "diag_relative", "vol_given_corr"]


def all_parts(a, b):
    return {**dg.d2_parts(a, b), **dg.vol_corr_parts(a, b)}


def signal_stat(mu: dict) -> dict:
    """Noise-free estimates from means of observed, cross-window half and same-window half quantities."""
    sig = {p: mu["cross_" + p] - mu["noise_" + p] for p in PARTS}
    return {"observed_level_share": mu["obs_level"] / mu["obs_airm"],
            "signal_level_share": sig["level"] / (sig["level"] + sig["shape"]),
            "signal_d2": sig["level"] + sig["shape"], "signal_level": sig["level"], "signal_shape": sig["shape"],
            "noise_share_of_level": 1 - sig["level"] / mu["obs_level"], "noise_share_of_shape": 1 - sig["shape"] / mu["obs_shape"],
            "signal_corr": sig["corr"], "signal_diag": sig["diag"], "signal_diag_level": sig["diag_level"],
            "signal_diag_relative": sig["diag_relative"], "noise_share_of_corr": 1 - sig["corr"] / mu["obs_corr"],
            "noise_share_of_diag_relative": 1 - sig["diag_relative"] / mu["obs_diag_relative"]}


def analyse(x, r, shrink, pairs, day, n_days, block=10) -> tuple[dict, dict]:
    a, b = dg.split_half(r, "oddeven", None, shrink)
    ok = dg.spd_mask(a) & dg.spd_mask(b)
    noise = all_parts(a[ok], b[ok])
    out, obs_all = {}, {}
    for name, (i, j) in pairs.items():
        obs = all_parts(x[i], x[j])
        obs_all[name] = obs
        keep = ok[i] & ok[j]
        cross = dg.split_half_cross(a, b, i[keep], j[keep], all_parts)
        q = {}
        for p in PARTS:
            q["obs_" + p] = (obs[p], day[i])
            q["cross_" + p] = (cross[p], day[i[keep]])
            q["noise_" + p] = (noise[p], day[ok])
        boot = dg.day_block_bootstrap(q, n_days, signal_stat, block, 1000)
        d2 = obs["airm"]
        out[name] = {"pairs": len(i), "mean": {p: float(obs[p].mean()) for p in PARTS},
                     "median_pair_level_share": float(np.median(obs["level"] / d2)),
                     "share_of_pairs_with_level_above_half": float((obs["level"] > 0.5 * d2).mean()),
                     "corr_plus_diag_over_d2": float((obs["corr"].mean() + obs["diag"].mean()) / d2.mean()),
                     "spearman_d_level": float(spearmanr(d2, obs["level"])[0]), "spearman_d_shape": float(spearmanr(d2, obs["shape"])[0]),
                     "spearman_d_corr": float(spearmanr(d2, obs["corr"])[0]),
                     "spearman_d_diag_relative": float(spearmanr(d2, obs["diag_relative"])[0]),
                     "pearson_d_level": float(np.corrcoef(np.sqrt(d2), np.sqrt(obs["level"]))[0, 1]),
                     "pearson_d_shape": float(np.corrcoef(np.sqrt(d2), np.sqrt(obs["shape"]))[0, 1]), **boot}
    return out, obs_all


def synthetic_check(rep, rng, matched) -> dict:
    """Pairs of true covariances with known level and shape steps, measured with noise: does the split-half
    estimate recover the true level share of the signal?"""
    rep("\n== Synthetic check: level share of the true step, recovered from noisy measurements ==")
    out, rows = {}, []
    pairs_n = 1500
    for name, info in matched.items():
        n, m, shrink, base = info["n"], info["m"], info["shrink"], info["mean"]
        d = n * (n + 1) // 2
        root = airm.sqrtm(base)
        for lev2, shp2 in ((info["level"], info["shape"]), (0.2 * info["level"], info["shape"]), (0.0, info["shape"])):
            g = dg.goe(n, pairs_n, rng)
            g -= np.trace(g, axis1=-2, axis2=-1)[:, None, None] * np.eye(n) / n
            g *= np.sqrt(shp2 / (d - 1))
            g += (np.sqrt(lev2 / n) * rng.standard_normal(pairs_n))[:, None, None] * np.eye(n)
            sig = np.empty((2 * pairs_n, n, n))
            sig[0::2] = base
            sig[1::2] = airm.sym(root @ airm.expm(g) @ root)
            truth = shrink_to_diagonal(sig, shrink) if shrink else sig
            tp = dg.d2_parts(truth[0::2], truth[1::2])
            true_share = float(tp["level"].mean() / tp["airm"].mean())
            for label, df, vov in (("gaussian", None, 0.0), ("heavy", 4.0, 0.3)):
                r = dg.synthetic_returns(sig, m, rng, df, vov)
                x = np.einsum("tmi,tmj->tij", r, r)
                x = shrink_to_diagonal(x, shrink) if shrink else x
                i = np.arange(0, 2 * pairs_n, 2)
                res, _ = analyse(x, r, shrink, {"consecutive": (i, i + 1)}, np.arange(2 * pairs_n) // 2, pairs_n, block=1)
                c = res["consecutive"]
                row = {"config": name, "returns": label, "true_level_share": true_share, "observed_level_share": c["observed_level_share"]["value"],
                       "signal_level_share": c["signal_level_share"], "true_signal_d2": float(tp["airm"].mean()), "estimated_signal_d2": c["signal_d2"]["value"]}
                out[f"{name}/{label}/{lev2:.2f}"] = row
                s = c["signal_level_share"]
                rows.append([name, label, f"{true_share:.3f}", f"{row['observed_level_share']:.3f}", f"{s['value']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]",
                             f"{row['true_signal_d2']:.2f}", f"{row['estimated_signal_d2']:.2f}"])
    rep.table(["config", "returns", "true level share", "observed level share", "split-half signal level share", "true d2", "estimated signal d2"], rows)
    return out


def main() -> None:
    folder = outdir("g02_volume_shape")
    rep = Report(folder)
    rng = np.random.default_rng(SEED + 2)
    panel = family_panel()
    rep(f"g02 volume against shape; seed {SEED + 2}; block bootstrap over days (blocks of 10, 1000 draws)")
    results, obs_all, matched = {}, {}, {}
    for name in STANDARD:
        s, wr, _ = load_config(name, panel)
        n, m = len(s.roots), s.window
        pairs = pair_sets(s, rng)
        i, j = pairs["random"]
        lev, shp = dg.level_shape_d2(s.cov[i[:3000]], s.cov[j[:3000]])
        d2 = airm.dist(s.cov[i[:3000]], s.cov[j[:3000]]) ** 2
        ident = float(np.abs((lev + shp) / d2 - 1).max())
        res, obs = analyse(s.cov, wr.reshape(len(s), m, n), s.shrink, pairs, s.day, len(s.dates))
        results[name], obs_all[name] = {"identity_max_relative_error": ident, "n": n, "m": m, "pairs": res}, obs
        rep(f"\n== {name}: n={n}, m={m}, shrink={s.shrink:g}; identity level + shape = d2 holds to {ident:.1e} (3000 random pairs) ==")
        rows = []
        for pt in PAIR_TYPES:
            if pt not in res:
                continue
            c = res[pt]
            mu = c["mean"]
            ci = lambda v: f"{v['value']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
            rows.append([pt, f"{mu['airm']:.2f}", f"{mu['level']:.2f}", f"{mu['shape']:.2f}", ci(c["observed_level_share"]), f"{c['median_pair_level_share']:.2f}",
                         ci(c["signal_level_share"]), f"{c['signal_level']['value']:.2f}", f"{c['signal_shape']['value']:.2f}",
                         f"{c['noise_share_of_level']['value']:.2f}", f"{c['noise_share_of_shape']['value']:.2f}"])
        rep.table(["pairs", "d2", "level", "shape", "level share (observed)", "median pair", "level share (signal only)", "signal level",
                   "signal shape", "noise share of level", "noise share of shape"], rows)
        rows = []
        for pt in PAIR_TYPES:
            if pt not in res:
                continue
            c = res[pt]
            mu = c["mean"]
            rows.append([pt, mu["airm"], mu["corr"], mu["diag"], mu["diag_level"], mu["diag_relative"], mu["vol_given_corr"], c["corr_plus_diag_over_d2"],
                         c["signal_corr"]["value"], c["signal_diag_level"]["value"], c["signal_diag_relative"]["value"],
                         c["spearman_d_level"], c["spearman_d_shape"], c["spearman_d_corr"]])
        rep("volatilities and correlations (not an orthogonal split):")
        rep.table(["pairs", "d2", "corr d2", "diag d2", "diag level", "diag relative", "vol | corr", "(corr+diag)/d2", "signal corr",
                   "signal diag level", "signal diag rel.", "Spearman d~level", "d~shape", "d~corr"], rows, "{:.2f}")
        c = res["consecutive"]
        matched[name] = {"n": n, "m": m, "shrink": s.shrink, "mean": airm.frechet_mean(s.cov),
                         "level": max(c["signal_level"]["value"], 0.01), "shape": max(c["signal_shape"]["value"], 0.01)}
    synth = synthetic_check(rep, rng, matched)
    dump(folder / "numbers.json", {"standard": results, "synthetic_check": synth})

    # figure 1: observed and noise-free split of the mean squared distance
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), sharey=True)
    for ax, pt in zip(axes, ("consecutive", "next_day_same_slot", "random")):
        xs = np.arange(len(STANDARD))
        for k, name in enumerate(STANDARD):
            c = results[name]["pairs"][pt]
            tot = c["mean"]["airm"]
            sl, ss = c["signal_level"]["value"], c["signal_shape"]["value"]
            ax.bar(k - 0.2, c["mean"]["level"] / tot, 0.38, color="C3", label="level (log det)" if k == 0 else None)
            ax.bar(k - 0.2, c["mean"]["shape"] / tot, 0.38, bottom=c["mean"]["level"] / tot, color="C0", label="shape" if k == 0 else None)
            ax.bar(k + 0.2, sl / tot, 0.38, color="C3", hatch="//", edgecolor="w", label="level, noise removed" if k == 0 else None)
            ax.bar(k + 0.2, ss / tot, 0.38, bottom=sl / tot, color="C0", hatch="//", edgecolor="w", label="shape, noise removed" if k == 0 else None)
            ax.bar(k + 0.2, 1 - (sl + ss) / tot, 0.38, bottom=(sl + ss) / tot, color="0.8", label="measurement noise" if k == 0 else None)
        ax.set_xticks(xs, STANDARD)
        ax.set_title({"consecutive": "consecutive windows", "next_day_same_slot": "same slot, next day", "random": "random pairs"}[pt])
    axes[0].set_ylabel("share of the mean squared distance")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(folder / "fig_level_shape_shares.png")
    plt.close(fig)

    # figure 2: level distance against total distance, random pairs
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    for ax, name in zip(axes, STANDARD):
        o = obs_all[name]["random"]
        d, lv = np.sqrt(o["airm"]), np.sqrt(o["level"])
        ax.hexbin(d, lv, gridsize=40, cmap="Blues", mincnt=1, bins="log")
        hi = np.quantile(d, 0.999)
        ax.plot([0, hi], [0, hi], color="k", lw=0.6)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_xlabel("affine-invariant distance")
        ax.set_title(f"{name}: Spearman {results[name]['pairs']['random']['spearman_d_level']:.2f}")
    axes[0].set_ylabel("level part |log det A - log det B| / sqrt(n)")
    savefig(fig, folder / "fig_level_vs_distance.png")
    rep.save()


if __name__ == "__main__":
    main()
