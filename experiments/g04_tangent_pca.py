"""Question 4: the main directions of variation of the covariance matrices.

Tangent PCA at the Frechet mean (PCA of the whitened logs), read in terms of the assets: a component W (a
unit symmetric matrix in the whitened frame) is the first-order covariance change V = M^(1/2) W M^(1/2); in
units of the mean volatilities, P = D^(-1/2) V D^(-1/2), its diagonal is the change of each log-variance and
P_ij - rho_ij (P_ii + P_jj) / 2 the change of each correlation. Also: how much of each component is signal
(split-half cross-covariance, which measurement noise does not enter), exact PGA for the first directions,
and the comparison with ordinary PCA of the vectorised matrices and PCA of the matrix logs.

    OMP_NUM_THREADS=1 python -m experiments.g04_tangent_pca
"""
from __future__ import annotations

import numpy as np

from experiments.g00_common import FAMILY, JOBS, family_panel, GROUP_OF, SEED, STANDARD, Report, dump, load_config, outdir, plt, savefig
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import GROUPS, load_panel
from spdcov.rcov import to_corr

K_SHOW = 4


def read_component(w: np.ndarray, mean: np.ndarray, sd: float) -> dict:
    """Log-variance and correlation changes for one standard deviation of the score of component w."""
    root = airm.sqrtm(mean)
    v = root @ w @ root * sd
    s = np.sqrt(np.diag(mean))
    p = v / np.outer(s, s)
    rho = to_corr(mean)
    dlogvar = np.diag(p).copy()
    dcorr = p - rho * (dlogvar[:, None] + dlogvar[None, :]) / 2
    np.fill_diagonal(dcorr, 0.0)
    return {"dlogvar": dlogvar, "dcorr": dcorr}


def group_summary(roots: list[str], dlogvar: np.ndarray, dcorr: np.ndarray) -> dict:
    groups = [g for g in GROUPS if any(GROUP_OF[r] == g for r in roots)]
    member = {g: np.array([GROUP_OF[r] == g for r in roots]) for g in groups}
    out = {"dlogvar": {g: float(dlogvar[member[g]].mean()) for g in groups}, "dcorr": {}}
    for a, ga in enumerate(groups):
        for gb in groups[a:]:
            block = dcorr[np.ix_(member[ga], member[gb])]
            if ga == gb:
                iu = np.triu_indices(block.shape[0], 1)
                if len(iu[0]) == 0:
                    continue
                out["dcorr"][f"{ga}-{gb}"] = float(block[iu].mean())
            else:
                out["dcorr"][f"{ga}-{gb}"] = float(block.mean())
    return out


def pca(v: np.ndarray) -> dict:
    v = v - v.mean(0)
    _, s, vt = np.linalg.svd(v, full_matrices=False)
    return {"eigvals": s ** 2 / len(v), "vectors": vt, "scores": v @ vt.T}


def canonical_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa, qb = np.linalg.qr(a - a.mean(0))[0], np.linalg.qr(b - b.mean(0))[0]
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def analyse(name: str, rep: Report, rng, panel, do_pga: bool) -> tuple[dict, dict]:
    s, wr, _ = load_config(name, panel)
    x, t_len, n, m = s.cov, len(s), len(s.roots), s.window
    tp = dg.tangent_pca(x)
    mean, lam = tp["mean"], tp["eigvals"]
    d = len(lam)
    total = lam.sum()
    rep(f"\n== {name}: n={n}, m={m}, shrink={s.shrink:g}, {t_len} matrices, tangent dimension {d} ==")

    # signal content: cross-covariance of the tangent coordinates of the two halves of each window
    if wr is None:  # tick-based series: no bar returns to split, the signal columns are NaN
        c_sig = np.full((d, d), np.nan)
    else:
        a, b = dg.split_half(wr.reshape(t_len, m, n), "oddeven", None, s.shrink)
        ok = dg.spd_mask(a) & dg.spd_mask(b)
        wa, wb = dg.tangent_coords(a[ok], mean), dg.tangent_coords(b[ok], mean)
        wa, wb = wa - wa.mean(0), wb - wb.mean(0)
        c_sig = (wa.T @ wb + wb.T @ wa) / (2 * ok.sum())
    sig_total = float(np.trace(c_sig))
    sig_in_pc = np.einsum("kd,de,ke->k", tp["vectors"], c_sig, tp["vectors"])
    sig_vals, sig_vecs = np.linalg.eigh(c_sig) if wr is not None else (np.full(d, np.nan), np.full((d, d), np.nan))
    sig_vals, sig_vecs = sig_vals[::-1], sig_vecs[:, ::-1]
    level_dir = airm.vech(np.eye(n)) / np.sqrt(n)
    level_var = float(((tp["coords"] @ level_dir) ** 2).mean())
    out = {"n": n, "m": m, "matrices": t_len, "frechet_variance": float(total), "eigvals": lam, "explained": lam / total,
           "cumulative": np.cumsum(lam) / total, "first_order_noise_variance_per_direction": 1.0 / m,
           "level_direction_share": level_var / total, "signal_variance_total": sig_total, "signal_share_of_variance": sig_total / total,
           "signal_share_of_component": sig_in_pc / lam, "signal_eigvals": sig_vals,
           "signal_cumulative": np.cumsum(np.maximum(sig_vals, 0)) / np.maximum(sig_vals, 0).sum(),
           "components_for_80pct": int(np.searchsorted(np.cumsum(lam) / total, 0.8) + 1),
           "signal_components_for_80pct": int(np.searchsorted(np.cumsum(np.maximum(sig_vals, 0)) / np.maximum(sig_vals, 0).sum(), 0.8) + 1),
           "cos_signal_pc_vs_pc": [float(abs(sig_vecs[:, k] @ tp["vectors"][k])) for k in range(K_SHOW)]}
    rep(f"Frechet variance {total:.2f}; the level direction (log det) carries {100 * out['level_direction_share']:.1f}%. "
        f"Signal variance (split-half cross-covariance) {sig_total:.2f} = {100 * sig_total / total:.0f}% of the total; "
        f"first-order noise floor per direction 1/m = {1 / m:.4f} ({d}/m = {d / m:.2f} in total)")
    rep.table(["component", "variance", "share", "cumulative", "signal share of it", "cumulative share of the signal", "|cos| with level"],
              [[f"PC{k + 1}", lam[k], lam[k] / total, out["cumulative"][k], sig_in_pc[k] / lam[k], out["signal_cumulative"][k],
                abs(tp["vectors"][k] @ level_dir)] for k in range(10)])
    rep(f"components needed for 80% of the variance: {out['components_for_80pct']}; of the signal variance: {out['signal_components_for_80pct']}")

    # reading of the first components
    out["components"] = []
    for k in range(K_SHOW):
        w = tp["components"][k]
        sd = float(np.sqrt(lam[k]))
        rc = read_component(w, mean, sd)
        sign = 1.0 if rc["dlogvar"].sum() >= 0 else -1.0
        rc = {key: sign * v for key, v in rc.items()}
        tp["scores"][:, k] *= sign
        tp["components"][k] *= sign
        tp["vectors"][k] *= sign
        gs = group_summary(s.roots, rc["dlogvar"], rc["dcorr"])
        iu = np.triu_indices(n, 1)
        order = np.argsort(np.abs(rc["dcorr"][iu]))[::-1][:5]
        top_pairs = [(f"{s.roots[iu[0][q]]}-{s.roots[iu[1][q]]}", float(rc["dcorr"][iu][q])) for q in order]
        out["components"].append({"k": k + 1, "score_sd": sd, "cos_with_level": float(abs(tp["vectors"][k] @ level_dir)),
                                  "dlogvar_by_asset": dict(zip(s.roots, rc["dlogvar"])), "dlogvar_by_group": gs["dlogvar"],
                                  "dcorr_by_group_block": gs["dcorr"], "largest_correlation_changes": top_pairs, "dcorr": rc["dcorr"]})
        rep(f"PC{k + 1} (per +1 sd of its score): log-variance change by group: " + ", ".join(f"{g} {v:+.2f}" for g, v in gs["dlogvar"].items()))
        big = sorted(gs["dcorr"].items(), key=lambda kv: -abs(kv[1]))[:5]
        rep("     correlation change, largest group blocks: " + ", ".join(f"{g} {v:+.3f}" for g, v in big)
            + "; largest pairs: " + ", ".join(f"{p} {v:+.3f}" for p, v in top_pairs[:3]))

    # largest scores and moves
    dates = s.dates[s.day]
    out["scores"] = {"dates": dates, "slot": s.slot, "pc": tp["scores"][:, :K_SHOW]}
    out["largest"] = {}
    for k in range(3):
        sc = tp["scores"][:, k]
        top = np.argsort(np.abs(sc))[::-1][:5]
        step = np.diff(sc)
        mv = np.argsort(np.abs(step))[::-1][:5]
        out["largest"][f"PC{k + 1}"] = {"scores": [(str(dates[q]), int(s.slot[q]), float(sc[q])) for q in top],
                                        "moves": [(str(dates[q + 1]), int(s.slot[q + 1]), float(step[q])) for q in mv]}
        rep(f"PC{k + 1} largest scores: " + ", ".join(f"{dates[q]}{'/' + str(s.slot[q]) if s.per_day > 1 else ''} {sc[q] / np.sqrt(lam[k]):+.1f} sd" for q in top)
            + " | largest moves: " + ", ".join(f"{dates[q + 1]}{'/' + str(s.slot[q + 1]) if s.per_day > 1 else ''} {step[q] / np.sqrt(lam[k]):+.1f} sd" for q in mv))

    # ordinary PCA of the vectorised matrices and PCA of the matrix logs
    pe, pl = pca(airm.vech(x)), pca(airm.vech(airm.logm(x)))
    grp = np.array([GROUP_OF[r] for r in s.roots])
    var_share = np.diag(x.mean(0)) / np.trace(x.mean(0))
    out["euclidean_pca"] = {"explained": pe["eigvals"][:10] / pe["eigvals"].sum(),
                            "share_of_mean_trace_by_asset": dict(zip(s.roots, var_share)),
                            "corr_pc1_score_with_tangent_pc1": float(abs(np.corrcoef(pe["scores"][:, 0], tp["scores"][:, 0])[0, 1])),
                            "canonical_corr_top5_with_tangent_top5": canonical_corr(pe["scores"][:, :5], tp["scores"][:, :5]), "components": []}
    for k in range(3):
        load = airm.unvech(pe["vectors"][k]) ** 2      # sums to one over the matrix
        by_asset = (load.sum(0) + load.sum(1)) / 2     # share of the squared loading on the row/column of each asset
        top_assets = [(s.roots[q], float(by_asset[q])) for q in np.argsort(by_asset)[::-1][:3]]
        sc2 = pe["scores"][:, k] ** 2
        q = int(np.argmax(sc2))
        top10 = np.sort(sc2)[::-1][:10].sum() / sc2.sum()
        out["euclidean_pca"]["components"].append({
            "k": k + 1, "squared_loading_by_asset_top3": top_assets, "squared_loading_within_group_blocks":
                {g: float(load[np.ix_(grp == g, grp == g)].sum()) for g in dict.fromkeys(grp)},
            "largest_score_date": str(dates[q]), "largest_score_slot": int(s.slot[q]),
            "share_of_component_variance_from_largest_matrix": float(sc2[q] / sc2.sum()),
            "share_of_component_variance_from_10_largest_matrices": float(top10)})
    out["log_pca"] = {"explained": pl["eigvals"][:10] / pl["eigvals"].sum(), "total_variance": float(pl["eigvals"].sum()),
                      "corr_scores_with_tangent": [float(abs(np.corrcoef(pl["scores"][:, k], tp["scores"][:, k])[0, 1])) for k in range(5)],
                      "canonical_corr_top5_with_tangent_top5": canonical_corr(pl["scores"][:, :5], tp["scores"][:, :5]),
                      "canonical_corr_top20_with_tangent_top20": canonical_corr(pl["scores"][:, :20], tp["scores"][:, :20])}
    e, lg = out["euclidean_pca"], out["log_pca"]
    rep(f"ordinary PCA of the vectorised matrices: PC1 {100 * e['explained'][0]:.0f}%, PC1-3 {100 * e['explained'][:3].sum():.0f}% of the variance; "
        f"|corr| of the PC1 score with tangent PC1 {e['corr_pc1_score_with_tangent_pc1']:.2f}; "
        f"canonical correlations of the top-5 score spaces {np.round(e['canonical_corr_top5_with_tangent_top5'], 2).tolist()}")
    for c in e["components"]:
        rep(f"     Euclidean PC{c['k']}: squared loading by asset " + ", ".join(f"{a} {100 * v:.0f}%" for a, v in c["squared_loading_by_asset_top3"])
            + f"; {100 * c['share_of_component_variance_from_largest_matrix']:.0f}% of its variance comes from one matrix ({c['largest_score_date']}"
            + (f" slot {c['largest_score_slot']}" if s.per_day > 1 else "") + f"), {100 * c['share_of_component_variance_from_10_largest_matrices']:.0f}% from ten")
    top_tr = sorted(e["share_of_mean_trace_by_asset"].items(), key=lambda kv: -kv[1])[:4]
    rep("     share of the mean trace: " + ", ".join(f"{a} {100 * v:.0f}%" for a, v in top_tr))
    sc2 = tp["scores"][:, 0] ** 2
    out["tangent_pc1_share_from_10_largest_matrices"] = float(np.sort(sc2)[::-1][:10].sum() / sc2.sum())
    rep(f"     for comparison, the ten largest matrices carry {100 * out['tangent_pc1_share_from_10_largest_matrices']:.0f}% of the variance of tangent PC1")
    rep(f"PCA of the matrix logs: PC1 {100 * lg['explained'][0]:.0f}%, PC1-3 {100 * lg['explained'][:3].sum():.0f}% (tangent PCA: {100 * lam[0] / total:.0f}%, "
        f"{100 * lam[:3].sum() / total:.0f}%); total variance {lg['total_variance']:.2f} against {total:.2f}; |corr| of scores with tangent PCs 1-5 "
        f"{np.round(lg['corr_scores_with_tangent'], 3).tolist()}; canonical correlations top-5 {np.round(lg['canonical_corr_top5_with_tangent_top5'], 3).tolist()}, "
        f"smallest of top-20 {lg['canonical_corr_top20_with_tangent_top20'][-1]:.3f}")

    if do_pga:
        out["pga"] = {}
        for k in (1, 2):
            fixed, free = dg.pga(tp["coords"], k, fix_directions=True), dg.pga(tp["coords"], k)
            cos = np.linalg.svd(free["directions"] @ tp["vectors"][:k].T, compute_uv=False)
            out["pga"][f"k{k}"] = {"total": free["total"], "tangent_pca_residual_in_tangent_space": free["tangent_residual"],
                                   "tangent_pca_directions_geodesic_residual": fixed["residual"], "pga_residual": free["residual"],
                                   "cosines_between_subspaces": cos,
                                   "corr_scores_pc1": float(abs(np.corrcoef(free["scores"][:, 0], tp["scores"][:, 0])[0, 1]))}
            rep(f"PGA with {k} direction(s): unexplained variance {free['residual']:.4f} against {fixed['residual']:.4f} for the tangent-PCA "
                f"direction(s) with exact geodesic projection and {free['tangent_residual']:.4f} measured in the tangent space "
                f"(total {free['total']:.2f}); cosines between the two subspaces {np.round(cos, 4).tolist()}")
    return out, {"tp": tp, "series": s, "pe": pe, "pl": pl}


def figures(folder, results, keep) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, name in zip(axes, STANDARD):
        r = results[name]
        q = min(30, len(r["eigvals"]))
        k = np.arange(1, q + 1)
        ax.semilogy(k, r["eigvals"][:q], marker="o", ms=3, label="tangent PCA variance")
        ax.semilogy(k, np.maximum(r["signal_share_of_component"][:q] * r["eigvals"][:q], 1e-4), marker="s", ms=3, color="C2", label="of which signal (split-half)")
        ax.axhline(1 / r["m"], color="0.4", ls="--", lw=0.8, label="noise floor 1/m (first order)")
        ax.set_xlabel("component")
        ax.set_title(f"{name}: {r['components_for_80pct']} components for 80%")
    axes[0].set_ylabel("variance along the component")
    axes[0].legend(fontsize=7)
    savefig(fig, folder / "fig_scree.png")

    for name in ("daily", "w70"):
        r, s = results[name], keep[name]["series"]
        n = len(s.roots)
        fig, axes = plt.subplots(2, K_SHOW, figsize=(3.4 * K_SHOW, 6.2), gridspec_kw={"height_ratios": [1, 2.4]})
        colors = {g: f"C{q}" for q, g in enumerate(GROUPS)}
        for k in range(K_SHOW):
            c = r["components"][k]
            dl = np.array(list(c["dlogvar_by_asset"].values()))
            axes[0, k].bar(range(n), dl, color=[colors[GROUP_OF[a]] for a in s.roots])
            axes[0, k].set_xticks(range(n), s.roots, rotation=90, fontsize=6)
            axes[0, k].set_title(f"PC{k + 1}: {100 * r['explained'][k]:.0f}% of variance, {100 * min(1.0, r['signal_share_of_component'][k]):.0f}% signal", fontsize=9)
            lim = np.abs(c["dcorr"]).max()
            im = axes[1, k].imshow(c["dcorr"], cmap="RdBu_r", vmin=-lim, vmax=lim)
            axes[1, k].set_xticks(range(n), s.roots, rotation=90, fontsize=6)
            axes[1, k].set_yticks(range(n), s.roots, fontsize=6)
            axes[1, k].grid(False)
            fig.colorbar(im, ax=axes[1, k], fraction=0.046, pad=0.03)
        axes[0, 0].set_ylabel("log-variance change")
        axes[1, 0].set_ylabel("correlation change")
        fig.suptitle(f"{name}: tangent principal components at the Frechet mean, change per +1 sd of the score (bars coloured by asset group)", fontsize=10)
        savefig(fig, folder / f"fig_components_{name}.png")

    r, s = results["daily"], keep["daily"]["series"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True)
    dates = s.dates[s.day].astype("datetime64[D]").astype(object)
    for k, ax in enumerate(axes):
        sc = keep["daily"]["tp"]["scores"][:, k] / np.sqrt(r["eigvals"][k])
        ax.plot(dates, sc, lw=0.8, color="k")
        top = np.argsort(np.abs(sc))[::-1][:4]
        ax.plot([dates[q] for q in top], sc[top], "o", ms=3.5, color="C3")
        ax.text(0.995, 0.95, "largest: " + ", ".join(str(s.dates[s.day[q]]) for q in top), transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="C3")
        ax.set_ylabel(f"PC{k + 1} score (sd)")
    axes[0].set_title("daily: scores of the first three tangent principal components at the Frechet mean")
    savefig(fig, folder / "fig_scores_daily.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for name, ls in (("daily", "-"), ("w70", "--")):
        r = results[name]
        k = np.arange(1, 11)
        axes[0].plot(k, np.cumsum(r["explained"][:10]), ls, color="C0", marker="o", ms=3, label=f"{name}: tangent PCA at the Frechet mean")
        axes[0].plot(k, np.cumsum(r["log_pca"]["explained"]), ls, color="C2", marker="s", ms=3, label=f"{name}: PCA of matrix logs")
        axes[0].plot(k, np.cumsum(r["euclidean_pca"]["explained"]), ls, color="C3", marker="^", ms=3, label=f"{name}: PCA of vectorised matrices")
    axes[0].set_xlabel("components")
    axes[0].set_ylabel("cumulative share of variance")
    axes[0].legend(fontsize=6.5)
    load = airm.unvech(keep["daily"]["pe"]["vectors"][0]) ** 2
    n = load.shape[0]
    im = axes[1].imshow(load, cmap="Reds")
    axes[1].set_xticks(range(n), s.roots, rotation=90, fontsize=6)
    axes[1].set_yticks(range(n), s.roots, fontsize=6)
    axes[1].grid(False)
    axes[1].set_title("daily: squared loadings of PC1 of the vectorised matrices", fontsize=9)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    savefig(fig, folder / "fig_pca_comparison.png")


def main() -> None:
    folder = outdir("g04_tangent_pca")
    rep = Report(folder)
    rng = np.random.default_rng(SEED + 4)
    panel = family_panel()
    rep(f"g04 tangent PCA at the Frechet mean; seed {SEED + 4}; family '{FAMILY}' (PGA is run on the development panel only)")
    results, keep = {}, {}
    for name in STANDARD:
        results[name], keep[name] = analyse(name, rep, rng, panel, do_pga=FAMILY == "" and name in ("daily", "w70"))
    slim = {k: {kk: vv for kk, vv in v.items() if kk != "scores"} for k, v in results.items()}
    dump(folder / "numbers.json", slim)
    for name in STANDARD:
        sc = results[name]["scores"]
        np.savetxt(folder / f"scores_{name}.csv", np.column_stack([sc["dates"].astype(str), sc["slot"], np.round(sc["pc"], 5)]),
                   fmt="%s", delimiter=",", header="date,slot," + ",".join(f"pc{k + 1}" for k in range(K_SHOW)), comments="")
    figures(folder, results, keep)
    rep.save()


if __name__ == "__main__":
    main()
