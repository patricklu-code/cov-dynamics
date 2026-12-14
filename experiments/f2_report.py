"""f2: tables and figures of the mechanism study and of the round-two models (nothing is fitted here).

    py -m experiments.f2_report

Reads results/f2_mechanism/{pairs,subsets,sim} and results/f1_riemannian/{round2,round2_combo,final}; writes
results/f2_mechanism/TABLES.md with fig_pairs.png, fig_subsets.png, fig_tails.png, fig_sim.png, fig_hybrids.png and
results/f1_riemannian/ROUND2_TABLES.md with fig_round2_models.png, fig_round2_scale.png, fig_round2_filter.png.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.f2_common import CONFIGS, OUT, OUT_MODELS
from experiments.f3_report import dm_stat, md
from spdcov.data import ROOT, forecast_path, standard_folds, standard_series
from spdcov.evaluate import block_bootstrap_mean_diff, diebold_mariano, loss_frobenius, loss_qlike, test_index

F1 = ROOT / "results" / "f1_riemannian"
COMBO = F1 / "round2_combo"
FINAL = F1 / "final"
LOSSES = ("frobenius", "qlike", "airm", "gmv_var")


def perobs(path):
    z = np.load(path / "perobs.npz")
    names = [str(n) for n in z["names"]]
    return {n: {k: z[k][i] for k in ("frobenius", "qlike", "airm", "logeuclid", "gmv_var")} for i, n in enumerate(names)}


def compare(po, a, b, loss="qlike"):
    d = diebold_mariano(po[a][loss], po[b][loss])
    bb = block_bootstrap_mean_diff(po[a][loss], po[b][loss])
    mb = po[b][loss].mean()
    return {"rel": po[a][loss].mean() / mb - 1, "t": d["stat"], "p": d["p"], "lo": bb["ci95"][0] / mb, "hi": bb["ci95"][1] / mb}


# ------------------------------------------------------------------------------------------------ mechanism

PAIR_ROWS = [("euc_ewma_c_ar", "arithmetic EWMA, arithmetic slot means"), ("euc_ewma_c_vol", "arithmetic EWMA, arithmetic slot volatilities"),
             ("euc_ewma_c_arl", "arithmetic EWMA, arithmetic shape at the geometric level"), ("euc_ewma_c_art", "arithmetic EWMA, arithmetic means without the top 5% of levels"),
             ("euc_ewma_c_vg", "arithmetic EWMA, geometric slot volatilities"), ("euc_ewma", "arithmetic EWMA, Frechet slot means"),
             ("le_ewma_c_ar", "EWMA of logs, arithmetic slot means"), ("le_ewma_c_vg", "EWMA of logs, geometric slot volatilities"),
             ("le_ewma", "EWMA of logs, Frechet slot means"), ("riem_ewma", "geodesic EWMA, Frechet slot means"),
             ("euc_har", "arithmetic HAR (Stein-fitted), Frechet slot means"), ("le_har", "HAR of logs (Stein-fitted), Frechet slot means"),
             ("euc_ls", "arithmetic EWMA, separate decay for the level"), ("le_ls", "EWMA of logs, separate decay for the level"),
             ("euc_ewma_nk", "arithmetic EWMA, no scale factor"), ("le_ewma_nk", "EWMA of logs, no scale factor")]


def mechanism() -> None:
    out = ["# f2: tables of the mechanism study\n", "Written by experiments/f2_report.py. Stein loss throughout unless stated; every model has the Stein scale factor "
           "and its decay chosen by Stein loss on the validation block unless stated.\n"]
    S, PO = {}, {}
    for c in CONFIGS:
        p = OUT / "pairs" / c
        if (p / "scores.csv").exists():
            S[c] = pd.read_csv(p / "scores.csv").set_index("model")
            PO[c] = perobs(p)
    out.append("## Matched pairs\n")
    rows = [{"model": label, **{c: s.loc[k, "qlike"] if k in s.index else np.nan for c, s in S.items()}} for k, label in PAIR_ROWS]
    out.append("Stein loss\n\n" + md(pd.DataFrame(rows)) + "\n")
    rows = [{"model": label, **{c: s.loc[k, "frobenius"] / s.loc["euc_ewma", "frobenius"] if k in s.index else np.nan for c, s in S.items()}} for k, label in PAIR_ROWS]
    out.append("Frobenius loss relative to the arithmetic EWMA with Frechet slot means\n\n" + md(pd.DataFrame(rows)) + "\n")
    rows = []
    tests = [("total: EWMA of logs with Frechet slot means against the arithmetic EWMA with arithmetic slot means", "le_ewma", "euc_ewma_c_ar"),
             ("centre: Frechet against arithmetic slot means, arithmetic EWMA", "euc_ewma", "euc_ewma_c_ar"),
             ("centre: geometric against arithmetic slot volatilities, arithmetic EWMA", "euc_ewma_c_vg", "euc_ewma_c_vol"),
             ("centre: Frechet slot means against geometric slot volatilities, arithmetic EWMA", "euc_ewma", "euc_ewma_c_vg"),
             ("domain: EWMA of logs against arithmetic EWMA, Frechet slot means", "le_ewma", "euc_ewma"),
             ("domain: geodesic EWMA against arithmetic EWMA, Frechet slot means", "riem_ewma", "euc_ewma"),
             ("domain: EWMA of logs against arithmetic EWMA, arithmetic slot means", "le_ewma_c_ar", "euc_ewma_c_ar"),
             ("domain: HAR of logs against arithmetic HAR, Frechet slot means", "le_har", "euc_har"),
             ("domain, no scale factor: EWMA of logs against arithmetic EWMA", "le_ewma_nk", "euc_ewma_nk")]
    for label, a, b in tests:
        for c, po in PO.items():
            if a in po and b in po:
                r = compare(po, a, b)
                fr = diebold_mariano(po[a]["frobenius"], po[b]["frobenius"])["stat"]
                rows.append({"comparison": label, "config": c, "Stein loss, relative": r["rel"], "t": r["t"], "p": r["p"], "bootstrap 95% low": r["lo"], "high": r["hi"],
                             "t Frobenius": fr})
    out.append("Relative differences of the mean Stein loss (negative: the first named is better), Diebold-Mariano statistic and p-value, block-bootstrap interval "
               "of the relative difference (20-window blocks, 5000 draws, seed 0), and the statistic for the Frobenius loss\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")

    out.append("## Where the difference sits\n")
    rows = []
    for c in S:
        h = pd.read_csv(OUT / "pairs" / c / "hybrids.csv")
        for _, x in h.iterrows():
            rows.append({"config": c, "arithmetic": x.arith, "log domain": x.log, "loss arithmetic": x.loss_aaa, "loss log": x.loss_ggg, "difference": x.total,
                         "from the level": x.shapley_level, "from the spectrum": x.shapley_spectrum, "from the eigenvectors": x.shapley_vectors})
    out.append("Hybrid forecasts: level det^(1/n), relative spectrum and eigenvectors exchanged between the two forecasts of a pair; the difference of the mean "
               "Stein loss (arithmetic minus log; positive = the log-domain model is better) is attributed to the three parts by the average over the orders of "
               "exchange\n\n" + md(pd.DataFrame(rows), "{:.4f}") + "\n")
    rows = []
    for c in S:
        sc = pd.read_csv(OUT / "pairs" / c / "slotcal.csv")
        for m in ("euc_ewma_c_ar", "euc_ewma_c_vg", "euc_ewma", "le_ewma"):
            x = sc[sc.model == m]
            if len(x) > 1:
                rows.append({"config": c, "model": m, "tr(F^-1 S)/n, lowest slot": x.stein_scale.min(), "highest slot": x.stein_scale.max(),
                             "log det bias per asset, lowest slot": x.logdet_bias.min(), "highest slot ": x.logdet_bias.max(),
                             "Stein loss, best slot": x.qlike.min(), "worst slot": x.qlike.max()})
    out.append("Calibration by window slot on the test indices\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in S:
        sp = pd.read_csv(OUT / "pairs" / c / "spikes.csv")
        x = sp[(sp.arith == "euc_ewma") & (sp.log == "le_ewma")]
        rows.append({"config": c, **{cl: d for cl, d in zip(x["class"], x["diff"] / x.qlike_arith)}})
    out.append("Arithmetic against log-domain EWMA (Frechet slot means) by the size of the last window's level relative to the smoothed level: relative "
               "difference of Stein loss (positive: the log-domain EWMA is better)\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")

    out.append("## Asset subsets\n")
    sub = pd.read_csv(OUT / "subsets" / "subsets.csv")
    ok = sub[sub["euc@ar"].notna()].copy()
    ok["has HG"] = ok.roots.str.split().apply(lambda r: "HG" in r)
    special = ok[ok.subset.isin(["all18", "six", "no_hg17", "six_hg"])]
    rnd = ok[~ok.subset.isin(["six", "no_hg17", "six_hg"])]
    g = rnd.groupby(["window", "has HG", "n"]).agg(subsets=("subset", "count"), centre=("centre", "mean"), centre_sd=("centre", "std"), domain=("domain", "mean"),
                                                    domain_sd=("domain", "std"), total=("total", "mean"), total_sd=("total", "std")).reset_index()
    out.append("Random subsets (and all 18): relative difference of Stein loss; centre = Frechet against arithmetic slot means with the arithmetic EWMA, domain = "
               "EWMA of logs against arithmetic EWMA with Frechet slot means, total = both; means and standard deviations across subsets\n\n" + md(g, "{:.3f}") + "\n")
    out.append("Named subsets\n\n" + md(special[["window", "subset", "n", "euc@ar", "euc@frt", "le@ar", "le@frt", "centre", "t_centre", "domain", "t_domain", "total", "t_total"]], "{:.3f}") + "\n")
    if "error" in sub and sub.error.notna().any():
        e = sub[sub.error.notna()]
        out.append(f"Not run: {len(e)} subsets at window {sorted(e.window.unique())} minutes, because a realized matrix of the subset is singular "
                   f"({', '.join(e.subset)}).\n")
    assets = pd.read_csv(OUT / "subsets" / "assets.csv")
    piv = assets.pivot(index="root", columns="window", values="gap_spread").loc[assets.root.unique()]
    piv2 = assets.pivot(index="root", columns="window", values="gap_max").loc[assets.root.unique()]
    t = pd.DataFrame({"asset": piv.index, **{f"spread, {w} min": piv[w].values for w in (140, 70, 35)}, **{f"largest gap, {w} min": piv2[w].values for w in (280, 140, 70, 35)}})
    out.append("Per asset: gap = log(arithmetic mean of the realized variance of a slot) - mean(log realized variance of the slot); `spread` is its standard "
               "deviation across the slots of the day\n\n" + md(t, "{:.3f}") + "\n")
    if (OUT / "subsets" / "regress.csv").exists():
        out.append("Across subsets: centre effect per asset (difference of Stein loss / n) regressed on the subset mean of spread^2\n\n"
                   + md(pd.read_csv(OUT / "subsets" / "regress.csv"), "{:.3f}") + "\n")

    out.append("## Simulations\n")
    sim = None
    if (OUT / "sim" / "summary.csv").exists():
        sim = pd.read_csv(OUT / "sim" / "summary.csv")
        cols = ["config", "step", "euc@ar", "euc@frt", "le@frt", "centre", "centre_sd", "domain", "domain_sd", "total", "truth_centre", "truth_domain",
                "alpha_euc@frt", "alpha_le@frt", "kappa_euc@frt", "kappa_le@frt"]
        out.append("Mean over three seeds; centre, domain, total as above (scored against the simulated realized matrix); truth_* the same scored against the true "
                   "covariance; alpha the median validated weight; kappa the mean scale factor\n\n" + md(sim[cols], "{:.3f}") + "\n")
        rows = []
        for c in sim.config.unique():
            if c in PO:
                rows.append({"config": c, "data centre": compare(PO[c], "euc_ewma", "euc_ewma_c_ar")["rel"] if "euc_ewma_c_ar" in PO[c] else 0.0,
                             "data domain": compare(PO[c], "le_ewma", "euc_ewma")["rel"]})
        out.append("The data, for comparison\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    (OUT / "TABLES.md").write_text("\n".join(out))

    # figures
    cfg = [c for c in S if "euc_ewma_c_ar" in S[c].index]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    show = [("euc_ewma_c_ar", "arithmetic EWMA, arithmetic slot means", "tab:orange"), ("euc_ewma_c_vg", "arithmetic EWMA, geometric slot volatilities", "gold"),
            ("euc_ewma", "arithmetic EWMA, Frechet slot means", "tab:olive"), ("le_ewma", "EWMA of logs, Frechet slot means", "tab:green"),
            ("riem_ewma", "geodesic EWMA, Frechet slot means", "tab:blue")]
    allc = list(S)
    for i, (k, label, col) in enumerate(show):
        vals = [100 * (S[c].loc[k, "qlike"] / S[c].loc["euc_ewma_c_ar" if c in cfg else "euc_ewma", "qlike"] - 1) if k in S[c].index else 0.0 for c in allc]
        ax.bar(np.arange(len(allc)) + (i - 2) * 0.16, vals, 0.16, color=col, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(allc)), [f"{c}\n(one window per day: no slot means)" if c not in cfg else c for c in allc], fontsize=9)
    ax.set_ylabel("Stein loss relative to the first model (%)")
    ax.legend(fontsize=8)
    ax.set_title("From the classical smoother to the geometric one, one change at a time", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pairs.png", dpi=150)
    plt.close(fig)

    wins = [w for w in (280, 140, 70, 35) if w in set(ok.window)]
    fig, axes = plt.subplots(2, len(wins), figsize=(4.3 * len(wins), 7.2), squeeze=False, sharey="row")
    for j, w in enumerate(wins):
        d = ok[ok.window == w]
        for i, (col, title) in enumerate((("centre", "slot centre: Frechet against arithmetic means"), ("domain", "averaging domain: logs against arithmetic"))):
            ax = axes[i][j]
            for hg, colr, lab in ((True, "tab:red", "subset contains copper (HG)"), (False, "tab:blue", "subset without copper")):
                x = d[(d["has HG"] == hg) & ~d.subset.isin(["six", "six_hg", "no_hg17"])]
                ax.scatter(x.n + (0.15 if hg else -0.15), 100 * x[col], s=14, color=colr, alpha=0.7, label=lab)
            for nm, mk in (("six", "s"), ("six_hg", "D"), ("no_hg17", "^")):
                x = d[d.subset == nm]
                if len(x):
                    ax.scatter(x.n, 100 * x[col], s=40, marker=mk, facecolors="none", edgecolors="k",
                               label={"six": "the six liquid contracts", "six_hg": "the six plus copper", "no_hg17": "all but copper"}[nm])
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks([6, 9, 12, 15, 18])
            if i == 0:
                ax.set_title(f"{w}-minute windows", fontsize=11)
            if i == 1:
                ax.set_xlabel("number of assets")
            if j == 0:
                ax.set_ylabel(f"{title}\nStein loss difference (%)", fontsize=8.5)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Stein gain of the geometric choices against the number of assets (negative = gain)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_subsets.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, w in zip(axes, (140, 70, 35)):
        a = assets[assets.window == w]
        gaps = np.array([[float(v) for v in s.split()] for s in a.gap_by_slot])
        k = gaps.shape[1]
        for j in range(k):
            ax.bar(np.arange(len(a)) + (j - (k - 1) / 2) * 0.8 / k, gaps[:, j], 0.8 / k, color=plt.cm.viridis(j / max(k - 1, 1)))
        ax.set_xticks(np.arange(len(a)), a.root, rotation=90, fontsize=8)
        ax.set_title(f"{w}-minute windows, {k} slots per day (dark = first)", fontsize=10)
    axes[0].set_ylabel("log arithmetic mean - mean log\nof the realized variance, by slot")
    fig.suptitle("How far the arithmetic slot mean of each asset's variance sits above its typical value", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_tails.png", dpi=150)
    plt.close(fig)

    if sim is not None:
        cs = list(sim.config.unique())
        fig, axes = plt.subplots(2, len(cs), figsize=(4.2 * len(cs), 6.6), squeeze=False)
        for j, c in enumerate(cs):
            d = sim[sim.config == c]
            for i, (col, title) in enumerate((("centre", "slot centre"), ("domain", "averaging domain"))):
                ax = axes[i][j]
                ax.bar(np.arange(len(d)), 100 * d[col], yerr=100 * d[col + "_sd"], color="0.6", capsize=2)
                if c in PO:
                    val = compare(PO[c], "euc_ewma", "euc_ewma_c_ar")["rel"] if (col == "centre" and "euc_ewma_c_ar" in PO[c]) else (compare(PO[c], "le_ewma", "euc_ewma")["rel"] if col == "domain" else 0.0)
                    ax.axhline(100 * val, color="tab:red", lw=1.2, label="data")
                ax.axhline(0, color="k", lw=0.8)
                if np.abs(d[col]).max() < 1e-6:                       # one slot per day: the two centres coincide
                    ax.set_ylim(-1, 1)
                    ax.text(0.5, 0.75, "one window per day:\nno time-of-day centre", transform=ax.transAxes, ha="center", fontsize=9)
                ax.set_xticks(np.arange(len(d)), d.step, fontsize=8)
                if i == 0:
                    ax.set_title(c, fontsize=11)
                if j == 0:
                    ax.set_ylabel(f"{title}: Stein loss difference (%)", fontsize=9)
        axes[0][0].legend(fontsize=8)
        fig.suptitle("Simulated series, ingredients added one at a time (bars: mean of three seeds, whiskers: their standard deviation)", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / "fig_sim.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(S), figsize=(4.2 * len(S), 3.8), squeeze=False)
    for ax, c in zip(axes[0], S):
        r = pd.read_csv(OUT / "pairs" / c / "rank.csv")
        for m, col, lab in (("euc_ewma", "tab:orange", "arithmetic EWMA"), ("le_ewma", "tab:green", "EWMA of logs")):
            x = r[r.model == m]
            ax.plot(x["rank"], x.ratio, marker="o", ms=3, color=col, label=lab)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xlabel("eigen-direction of the forecast (1 = largest eigenvalue)")
        ax.set_title(c, fontsize=11)
    axes[0][0].set_ylabel("realized variance along the direction\n/ forecast eigenvalue (test mean)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Calibration of the forecast spectrum (Frechet slot means, with scale factor)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hybrids.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ round-two models

GROUPS = [
    ("reference", ["le_ewma", "riem_ewma", "riem_ar", "le_ar", "riem_ar_vq", "le_ar_vq"]),
    ("level and shape", ["le_ls", "riem_ls", "le_lsh", "riem_lsh", "le_har", "le_ar_tf", "riem_ar_tf"]),
    ("filter", ["le_kf", "le_kf_ls", "le_kf_pc", "le_kf_slot", "le_kf_ls_slot", "le_kf_mr", "le_kf_ls_mr"]),
    ("scale factor", ["riem_ewma_k_all", "riem_ewma_k_last", "riem_ewma_k_shrink", "riem_ewma_k_online", "riem_ewma_k_logmean", "riem_ewma_k_eig",
                      "riem_ar_k_all", "riem_ar_k_last", "riem_ar_k_shrink", "riem_ar_k_online", "riem_ar_k_eig"]),
    ("decay", ["riem_ar_p128", "riem_ard1", "riem_ard2", "riem_ard1s", "riem_ard2s", "le_ard1", "le_ard2", "le_ard2s"]),
]


def med(info, name, *keys):
    vals = []
    for d in info[name]:
        v = d
        for k in keys:
            v = v[k]
        vals.append(v)
    return vals


def baselines(config: str, names: list[str], finals: dict | None):
    """Stein and Frobenius loss of saved baseline forecasts on the standard test indices, and tests against the final models."""
    series = standard_series(config)
    idx = test_index(standard_folds(series))
    c = series.cov[idx]
    out = {}
    for nm in names:
        p = forecast_path(config, nm)
        if p.exists():
            f = np.load(p)["F"][idx]
            if np.isfinite(f).all():
                out[nm] = {"qlike": loss_qlike(f, c), "frobenius": loss_frobenius(f, c)}
    return out


def models() -> None:
    out = ["# f1 round two: tables\n", "Written by experiments/f2_report.py from results/f1_riemannian/round2, round2_combo and final. Every model here runs on the "
           "series with the time of day aligned (transport of the slot Frechet means to the common mean, whitened) and with a scale factor, unless stated.\n"]
    S, DM, INFO = {}, {}, {}
    for c in CONFIGS:
        p = OUT_MODELS / c
        if (p / "scores.csv").exists():
            S[c] = pd.read_csv(p / "scores.csv").set_index("model")
            DM[c] = pd.read_csv(p / "dm.csv")
            INFO[c] = json.loads((p / "info.json").read_text())
    for title, names in GROUPS:
        rows = []
        for nm in names:
            row = {"model": nm}
            for c, s in S.items():
                row[c] = s.loc[nm, "qlike"] if nm in s.index else np.nan
            for c, s in S.items():
                row[c + " Frob."] = s.loc[nm, "frobenius"] / s.loc["le_ewma", "frobenius"] if nm in s.index else np.nan
            rows.append(row)
        out.append(f"## {title}\n\nStein loss, and Frobenius loss relative to le_ewma\n\n" + md(pd.DataFrame(rows)) + "\n")
    pairs = [("le_ls", "le_ewma"), ("le_lsh", "le_ewma"), ("riem_lsh", "riem_ewma"), ("le_lsh", "le_ls"), ("le_har", "le_ewma"), ("riem_ar_tf", "riem_ar_vq"), ("le_ar_tf", "le_ewma"),
             ("riem_ard2", "le_lsh"), ("le_kf", "le_ewma"), ("le_kf_ls", "le_ewma"), ("le_kf_pc", "le_ewma"), ("le_kf_ls", "le_kf"), ("le_kf_pc", "le_kf"),
             ("le_kf_slot", "le_kf"), ("le_kf_mr", "le_kf"), ("le_kf_ls", "le_ls"),
             ("riem_ar_k_last", "riem_ar_k_all"), ("riem_ar_k_shrink", "riem_ar_k_all"), ("riem_ar_k_online", "riem_ar_k_all"), ("riem_ar_k_eig", "riem_ar_k_all"),
             ("riem_ewma_k_last", "riem_ewma_k_all"), ("riem_ewma_k_shrink", "riem_ewma_k_all"), ("riem_ewma_k_online", "riem_ewma_k_all"),
             ("riem_ewma_k_logmean", "riem_ewma_k_all"), ("riem_ewma_k_eig", "riem_ewma_k_all"),
             ("riem_ar_p128", "riem_ar_vq"), ("riem_ard1", "riem_ar_vq"), ("riem_ard2", "riem_ar_vq"), ("riem_ard2", "riem_ard1"), ("riem_ard1s", "riem_ard1"),
             ("riem_ard2s", "riem_ard2"), ("le_ard2", "le_ard1"), ("riem_ard2", "le_ard2"), ("riem_ar", "le_ar"), ("riem_ar_vq", "le_ar_vq")]
    rows = []
    for a, b in pairs:
        row = {"a": a, "b": b}
        for c in S:
            if a in S[c].index and b in S[c].index:
                row[c + " rel"] = S[c].loc[a, "qlike"] / S[c].loc[b, "qlike"] - 1
                row[c + " t"] = dm_stat(DM[c], a, b, "qlike")
                row[c + " t Frob."] = dm_stat(DM[c], a, b, "frobenius")
        rows.append(row)
    out.append("## Tests\n\nRelative difference of Stein loss of a against b, its Diebold-Mariano statistic, and the statistic for the Frobenius loss "
               "(negative: a is better)\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")

    rows = []
    for c, info in INFO.items():
        row = {"config": c, "validated EWMA weight, median": float(np.median(med(info, "le_ewma", "h", "alpha"))),
               "range": f"{min(med(info, 'le_ewma', 'h', 'alpha')):g}-{max(med(info, 'le_ewma', 'h', 'alpha')):g}",
               "filter gain, one for all": float(np.mean([g[0] for g in med(info, "le_kf", "gain")])),
               "noise share of the step variance": float(np.mean([g[0] for g in med(info, "le_kf", "noise_share_of_step")])),
               "gain, level": float(np.mean([g[0] for g in med(info, "le_kf_ls", "gain")])), "gain, shape": float(np.mean([g[1] for g in med(info, "le_kf_ls", "gain")])),
               "gains by band of principal directions": " / ".join(f"{x:.2f}" for x in np.mean(np.array([g for g in med(info, "le_kf_pc", "gain") if len(g) == len(med(info, 'le_kf_pc', 'gain')[0])]), 0)),
               "mean reversion per window": float(np.mean([g[0] for g in med(info, "le_kf_mr", "phi")])),
               "scale factor, fitted": float(np.mean(med(info, "le_kf", "kappa"))), "scale factor, lognormal theory": float(np.mean(med(info, "le_kf", "kappa_theory")))}
        rows.append(row)
    out.append("## The filter: implied and validated weights\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")

    rows = []
    for c, info in INFO.items():
        k = "riem_ar_k_all"
        g = lambda key: np.array(med(info, k, key))
        tr, te = g("rho_train"), g("rho_test")
        h1, h2 = g("rho_train_first_half"), g("rho_train_second_half")
        rows.append({"config": c, "training mean (kappa)": tr.mean(), "training median": g("rho_train_median").mean(), "half with the larger mean": np.maximum(h1, h2).mean(),
                     "other half": np.minimum(h1, h2).mean(), "last 40 training days": g("rho_train_last40").mean(), "test mean": te.mean(), "test median": g("rho_test_median").mean(),
                     "test / kappa": (te / tr).mean(), "shrink exponent chosen (median)": float(np.median(med(info, "riem_ar_k_shrink", "scale_par"))),
                     "online half-life chosen (median, days)": float(np.median(med(info, "riem_ar_k_online", "scale_par")))})
    out.append("## The scale factor: rho_t = tr(F^-1 S)/n of the unscaled step autoregression, means over the folds\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    for c in S:
        p = COMBO / c / "top_rho.csv"
        if p.exists():
            meta = json.loads((COMBO / c / "meta.json").read_text())["top_rho"]
            out.append(f"{c}: the ten training windows of the last fold with the largest rho (mean {meta['mean']:.3f}, median {meta['median']:.3f}, mean without these ten "
                       f"{meta['mean_without_top10']:.3f}, mean capped at the 99% quantile {meta['mean_capped_q99']:.3f}; {meta['n']} windows)\n\n" + md(pd.read_csv(p), "{:.3f}") + "\n")
    rows = []
    for c, info in INFO.items():
        for nm in ("riem_ard1", "riem_ard2", "riem_ard2s", "le_ard2"):
            if nm in info:
                th = np.array(med(info, nm, "h", "theta"), float)
                cc = np.array(med(info, nm, "c"), float)
                rows.append({"config": c, "model": nm, "rates (median over folds)": " ".join(f"{x:.2f}" for x in np.median(th, 0)),
                             "coefficients (mean)": " ".join(f"{x:.3f}" for x in cc.mean(0))})
        for nm in ("riem_ar_vq", "riem_ar_p128"):
            p = med(info, nm, "h", "p")
            rows.append({"config": c, "model": nm, "rates (median over folds)": "", "coefficients (mean)": "p by fold: " + " ".join(str(x) for x in p)})
    out.append("## Decay: chosen rates and coefficients\n\n" + md(pd.DataFrame(rows)) + "\n")

    C = {c: pd.read_csv(COMBO / c / "scores.csv").set_index("model") for c in CONFIGS if (COMBO / c / "scores.csv").exists()}
    if C:
        names = list(next(iter(C.values())).index)
        rows = [{"model": nm, **{c: s.loc[nm, "qlike"] for c, s in C.items()}, **{c + " Frob.": s.loc[nm, "frobenius"] / s.loc["ar_x", "frobenius"] for c, s in C.items()}} for nm in names]
        out.append("## Combinations (results/f1_riemannian/round2_combo)\n\nStein loss, and Frobenius loss relative to ar_x. ar = step autoregression, ard2 = two-rate decay, "
                   "kf = filter with gains per band; x = aligned, xs = aligned with equalised dispersions; ks / ko / kw = shrunk / online / capped scale factor\n\n"
                   + md(pd.DataFrame(rows)) + "\n")
        rows = []
        for c in C:
            dm = pd.read_csv(COMBO / c / "dm.csv")
            for a, b in sorted(set(zip(dm.a, dm.b))):
                rows.append({"config": c, "a": a, "b": b, "rel": C[c].loc[a, "qlike"] / C[c].loc[b, "qlike"] - 1, "t Stein": dm_stat(dm, a, b, "qlike"),
                             "t Frobenius": dm_stat(dm, a, b, "frobenius")})
        t = pd.DataFrame(rows).pivot_table(index=["a", "b"], columns="config", values=["rel", "t Stein"], sort=False)
        t.columns = [f"{c} {v}" for v, c in t.columns]
        out.append("Tests of the combinations (negative: a is better)\n\n" + md(t.reset_index(), "{:.3f}") + "\n")

    Fn = {c: pd.read_csv(FINAL / c / "scores.csv").set_index("model") for c in CONFIGS if (FINAL / c / "scores.csv").exists()}
    if Fn:
        base_names = ["har_slotm_q", "ewma_slotm", "har_q", "ewma", "dcc_garch", "persistence"]
        rows, tests = [], []
        for c, s in Fn.items():
            series = standard_series(c)
            idx = test_index(standard_folds(series))
            cov = series.cov[idx]
            mine = {nm: np.load(forecast_path(c, nm))["F"][idx] for nm in s.index}
            lm = {nm: {"qlike": loss_qlike(f, cov), "frobenius": loss_frobenius(f, cov)} for nm, f in mine.items()}
            bl = baselines(c, base_names, None)
            for nm in s.index:
                rows.append({"config": c, "model": nm, "Stein": s.loc[nm, "qlike"], "Frobenius": s.loc[nm, "frobenius"], "airm": s.loc[nm, "airm"],
                             "min-variance portfolio variance": s.loc[nm, "gmv_var"], "tr(F^-1 S)/n": s.loc[nm, "stein_scale"]})
            for nm, l in bl.items():
                rows.append({"config": c, "model": nm + " (saved baseline)", "Stein": l["qlike"].mean(), "Frobenius": l["frobenius"].mean()})
            if bl:
                best = min(bl, key=lambda k: bl[k]["qlike"].mean())
                for nm in s.index:
                    d = diebold_mariano(lm[nm]["qlike"], bl[best]["qlike"])
                    bb = block_bootstrap_mean_diff(lm[nm]["qlike"], bl[best]["qlike"])
                    mb = bl[best]["qlike"].mean()
                    df = diebold_mariano(lm[nm]["frobenius"], bl[best]["frobenius"])
                    tests.append({"config": c, "model": nm, "best saved baseline (Stein)": best, "Stein, relative": lm[nm]["qlike"].mean() / mb - 1, "t": d["stat"], "p": d["p"],
                                  "bootstrap low": bb["ci95"][0] / mb, "high": bb["ci95"][1] / mb, "Frobenius, relative": lm[nm]["frobenius"].mean() / bl[best]["frobenius"].mean() - 1,
                                  "t Frob.": df["stat"]})
        out.append("## The final list on the four development configurations (experiments/f1_final.py)\n\n" + md(pd.DataFrame(rows)) + "\n")
        if tests:
            out.append("Against the saved baseline with the lowest Stein loss in results/forecasts (development data: the list was chosen on these configurations)\n\n"
                       + md(pd.DataFrame(tests), "{:.3f}") + "\n")
    (F1 / "ROUND2_TABLES.md").write_text("\n".join(out))

    # figures
    show = [("le_ewma", "EWMA of logs"), ("le_ls", "level/shape, two decays"), ("le_lsh", "level HAR x shape EWMA"), ("le_kf", "filter, one gain"),
            ("le_kf_ls", "filter, level and shape gains"), ("le_kf_pc", "filter, gains per band"), ("riem_ar", "step autoregression"),
            ("riem_ard2", "two-rate decay"), ("riem_ar_k_online", "step AR, online scale factor"), ("riem_ar_k_shrink", "step AR, shrunk scale factor")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, loss, yl in zip(axes, ("qlike", "frobenius"), ("Stein loss relative to the EWMA of logs (%)", "Frobenius loss relative to the EWMA of logs (%)")):
        for i, (k, label) in enumerate(show[1:]):
            vals = [100 * (S[c].loc[k, loss] / S[c].loc["le_ewma", loss] - 1) for c in S]
            ax.bar(np.arange(len(S)) + (i - 4) * 0.095, vals, 0.095, label=label, color=plt.cm.tab10(i))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(S)), list(S))
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=7.5, ncol=2)
    fig.suptitle("Round-two models (time of day aligned, scale factor)", fontsize=12)
    fig.tight_layout()
    fig.savefig(F1 / "fig_round2_models.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(INFO), figsize=(4.3 * len(INFO), 3.8), squeeze=False, sharey=True)
    for ax, (c, info) in zip(axes[0], INFO.items()):
        k = "riem_ar_k_all"
        f = np.arange(len(info[k]))
        ax.plot(f, med(info, k, "rho_train"), color="k", label="training mean (the scale factor)")
        ax.plot(f, med(info, k, "rho_train_last40"), color="tab:orange", label="last 40 training days")
        ax.plot(f, med(info, k, "rho_test"), color="tab:blue", marker="o", ms=3, label="test block mean")
        ax.plot(f, med(info, k, "rho_train_median"), color="0.6", ls=":", label="training median")
        ax.set_xlabel("fold")
        ax.set_title(c, fontsize=11)
    axes[0][0].set_ylabel("tr(F^-1 S)/n of the unscaled forecast")
    axes[0][0].legend(fontsize=7.5)
    fig.suptitle("The Stein scale factor by fold (step autoregression)", fontsize=12)
    fig.tight_layout()
    fig.savefig(F1 / "fig_round2_scale.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(INFO))
    ax.bar(x - 0.3, [np.median(med(i, "le_ewma", "h", "alpha")) for i in INFO.values()], 0.2, color="0.5", label="validated EWMA weight (median over folds)")
    ax.bar(x - 0.1, [np.mean([g[0] for g in med(i, "le_kf", "gain")]) for i in INFO.values()], 0.2, color="tab:blue", label="filter gain, one for all directions")
    ax.bar(x + 0.1, [np.mean([g[0] for g in med(i, "le_kf_ls", "gain")]) for i in INFO.values()], 0.2, color="tab:red", label="filter gain, level")
    ax.bar(x + 0.3, [np.mean([g[1] for g in med(i, "le_kf_ls", "gain")]) for i in INFO.values()], 0.2, color="tab:green", label="filter gain, shape")
    ax.set_xticks(x, list(INFO))
    ax.set_ylabel("weight of the newest matrix")
    ax.legend(fontsize=8)
    ax.set_title("Smoothing weight: validated against implied by the step autocovariances", fontsize=11)
    fig.tight_layout()
    fig.savefig(F1 / "fig_round2_filter.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    mechanism()
    models()
    print((OUT / "TABLES.md").read_text())
    print((F1 / "ROUND2_TABLES.md").read_text())
