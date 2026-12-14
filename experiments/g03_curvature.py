"""Question 3: how curved is the region of SPD(n) that the data occupies?

The affine-invariant space has sectional curvature between -1/4 and 0. A flat chart (the tangent space at a
base point C, distances ||Log_C(A) - Log_C(B)||_C) never overstates a distance and is exact along rays through
C and between displacements that commute. This experiment measures, per configuration:

    dispersion        Frechet variance around the Frechet mean, against the curvature scale
    charts            chart distance / affine-invariant distance for three base points: the identity (the
                      log-Euclidean distance), the diagonal of the Frechet mean, and the Frechet mean
    second order      d^2 - chart^2 against the commutator prediction ||[u, v]||^2 / 12
    where             which pairs carry the defect
    triangles         the chart at a data point C, for random triples and for consecutive triples
    transport         rotation of parallel transport between consecutive matrices, holonomy around triangles,
                      and how different the steps look in the transported frame and in the chart at the mean
    noise reference   the same ratios for pure measurement noise around the Frechet mean

    OMP_NUM_THREADS=1 python -m experiments.g03_curvature
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from experiments.g00_common import FAMILY, JOBS, family_panel, SEED, STANDARD, Report, dump, load_config, noise_d2_full, outdir, plt, savefig
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import load_panel

MAX_POINTS = 1500
TRIPLES = 20000


def quantiles(v: np.ndarray) -> dict:
    q = np.quantile(v, [0.01, 0.05, 0.5, 0.95])
    return {"q01": float(q[0]), "q05": float(q[1]), "median": float(q[2]), "q95": float(q[3]), "mean": float(v.mean())}


def chart_table(d_air: np.ndarray, charts: dict[str, np.ndarray], rng) -> dict:
    """Ratio chart / affine-invariant distance over all pairs, overall and by decile of the distance."""
    out = {}
    edges = np.quantile(d_air, np.linspace(0, 1, 11))
    which = np.clip(np.searchsorted(edges, d_air, side="right") - 1, 0, 9)
    sub = rng.choice(len(d_air), min(len(d_air), 300_000), replace=False)
    for name, dc in charts.items():
        ratio = dc / d_air
        out[name] = {**quantiles(ratio), "pearson": float(np.corrcoef(dc, d_air)[0, 1]), "spearman": float(spearmanr(dc[sub], d_air[sub])[0]),
                     "share_of_squared_distance_lost": float(1 - (dc ** 2).sum() / (d_air ** 2).sum()),
                     "by_decile": {"distance": [float(np.median(d_air[which == k])) for k in range(10)],
                                   "median_ratio": [float(np.median(ratio[which == k])) for k in range(10)],
                                   "q05_ratio": [float(np.quantile(ratio[which == k], 0.05)) for k in range(10)]}}
    return out


def analyse(name: str, rep: Report, rng: np.random.Generator, panel) -> tuple[dict, dict]:
    s, wr, _ = load_config(name, panel)
    x, t_len, n, m = s.cov, len(s), len(s.roots), s.window
    mean = airm.frechet_mean(x)
    eye = np.eye(n)
    diag = np.diag(np.diag(mean))
    out = {"n": n, "m": m, "matrices": t_len}
    rep(f"\n== {name}: n={n}, m={m}, shrink={s.shrink:g}, {t_len} matrices ==")

    # ---- dispersion
    parts = dg.d2_parts(np.broadcast_to(mean, x.shape), x)
    r = np.sqrt(parts["airm"])
    tp = dg.tangent_pca(x, mean)
    noise = noise_d2_full(s, wr, rng)
    out["dispersion"] = {"frechet_variance": float(parts["airm"].mean()), "level": float(parts["level"].mean()), "shape": float(parts["shape"].mean()),
                         "rms_distance": float(np.sqrt(parts["airm"].mean())), **{"dist_" + k: v for k, v in quantiles(r).items()},
                         "noise_variance_per_matrix": noise["airm"] / 2, "noise_variance_level": noise["level"] / 2,
                         "top_eigenvalues": tp["eigvals"][:5], "curvature_scale_4_over_n": 4 / n,
                         "directions_with_variance_above_4_over_n": int((tp["eigvals"] > 4 / n).sum()),
                         "distance_mean_to_identity_shape": float(np.sqrt(dg.level_shape_d2(mean, eye)[1])),
                         "distance_mean_to_its_diagonal": float(airm.dist(mean, diag))}
    dsp = out["dispersion"]
    rep(f"dispersion around the Frechet mean: variance {dsp['frechet_variance']:.2f} (level {dsp['level']:.2f}, shape {dsp['shape']:.2f}); "
        f"rms distance {dsp['rms_distance']:.2f}, median {dsp['dist_median']:.2f}, 95% {dsp['dist_q95']:.2f}; of the variance, "
        f"{dsp['noise_variance_per_matrix']:.2f} is measurement noise (split-half)")
    rep(f"largest tangent variances {np.round(tp['eigvals'][:5], 2).tolist()} against 1/|Ricci| = 4/n = {4 / n:.2f}: "
        f"{dsp['directions_with_variance_above_4_over_n']} of {len(tp['eigvals'])} directions above it. "
        f"The Frechet mean is {dsp['distance_mean_to_identity_shape']:.2f} from the nearest multiple of the identity and "
        f"{dsp['distance_mean_to_its_diagonal']:.2f} from its own diagonal.")

    # ---- charts over all pairs of a subsample
    idx = np.sort(rng.choice(t_len, min(t_len, MAX_POINTS), replace=False))
    xs = x[idx]
    iu = np.triu_indices(len(xs), 1)
    d_full = airm.pairwise_dist(xs, n_jobs=JOBS)
    d_air = d_full[iu]

    # ---- neighbourhoods against the noise floor (for kernels and nearest-neighbour graphs)
    dn = d_full.copy()
    np.fill_diagonal(dn, np.inf)
    order = np.argsort(dn, axis=1)[:, :10]
    knn = np.take_along_axis(dn, order, axis=1)
    day_s, slot_s = s.day[idx], s.slot[idx]
    near_time = np.abs(day_s[order] - day_s[:, None]) <= 5
    chance_time = float(np.mean([(np.abs(day_s - q) <= 5).sum() - 1 for q in day_s]) / (len(xs) - 1))
    noise_dist = float(np.sqrt(noise["airm"]))
    out["neighbours"] = {"noise_distance_same_true_covariance": noise_dist, "median_distance_1nn": float(np.median(knn[:, 0])),
                         "median_distance_5nn": float(np.median(knn[:, 4])), "median_distance_10nn": float(np.median(knn[:, 9])),
                         "median_distance_all_pairs": float(np.median(d_air)),
                         "share_of_10nn_within_5_days": float(near_time.mean()), "chance_within_5_days": chance_time,
                         "share_of_10nn_same_slot": float((slot_s[order] == slot_s[:, None]).mean()), "chance_same_slot": 1.0 / s.per_day}
    nb = out["neighbours"]
    rep(f"neighbourhoods ({len(xs)} matrices): median distance to the nearest neighbour {nb['median_distance_1nn']:.2f}, to the 5th {nb['median_distance_5nn']:.2f}, "
        f"to the 10th {nb['median_distance_10nn']:.2f}; all pairs {nb['median_distance_all_pairs']:.2f}; two measurements of one covariance would be "
        f"{noise_dist:.2f} apart (root of the split-half noise). Of the 10 nearest neighbours, {100 * nb['share_of_10nn_within_5_days']:.0f}% are within "
        f"5 trading days (chance {100 * chance_time:.0f}%) and {100 * nb['share_of_10nn_same_slot']:.0f}% in the same slot (chance {100 / s.per_day:.0f}%)")
    bases = {"identity (log-Euclidean)": eye, "diagonal of the mean": diag, "Frechet mean": mean}
    coords = {k: dg.tangent_coords(xs, b) for k, b in bases.items()}
    charts = {k: dg.euclid_pairwise(v)[iu] for k, v in coords.items()}
    out["charts_all_pairs"] = chart_table(d_air, charts, rng)
    rows = [[k, v["median"], v["q05"], v["q01"], v["pearson"], v["spearman"], v["share_of_squared_distance_lost"], v["by_decile"]["median_ratio"][0],
             v["by_decile"]["median_ratio"][-1]] for k, v in out["charts_all_pairs"].items()]
    rep(f"chart distance / affine-invariant distance, all {len(d_air)} pairs of {len(xs)} matrices:")
    rep.table(["base point", "median", "5%", "1%", "Pearson", "Spearman", "share of d2 lost", "median, closest decile", "median, farthest decile"], rows)

    # ---- consecutive pairs
    i = np.arange(t_len - 1)
    d_cons = airm.dist(x[i], x[i + 1])
    out["charts_consecutive"] = {}
    rows = []
    for k, b in bases.items():
        ratio = dg.chart_dist(x[i], x[i + 1], b) / d_cons
        out["charts_consecutive"][k] = quantiles(ratio)
        rows.append([k, np.median(ratio), np.quantile(ratio, 0.05), np.quantile(ratio, 0.01)])
    rep("consecutive pairs:")
    rep.table(["base point", "median", "5%", "1%"], rows)

    # ---- second-order prediction and where the defect sits (chart at the Frechet mean)
    u_all = dg.whitened_log(xs, mean)
    pi, pj = iu[0], iu[1]
    sub = rng.choice(len(pi), min(len(pi), 40000), replace=False)
    a, b = pi[sub], pj[sub]
    defect = d_air[sub] ** 2 - charts["Frechet mean"][sub] ** 2
    pred = dg.commutator_sq(u_all[a], u_all[b]) / 12
    rel = defect / d_air[sub] ** 2
    ra, rb = np.linalg.norm(coords["Frechet mean"][a], axis=1), np.linalg.norm(coords["Frechet mean"][b], axis=1)
    cosang = (coords["Frechet mean"][a] * coords["Frechet mean"][b]).sum(1) / (ra * rb)
    r_sub = np.linalg.norm(coords["Frechet mean"], axis=1)
    far, near = r_sub > np.quantile(r_sub, 0.9), r_sub < np.quantile(r_sub, 0.5)
    both_far, both_near = far[a] & far[b], near[a] & near[b]
    top = np.argsort(rel)[-len(rel) // 100:]
    counts = np.bincount(np.concatenate([a[top], b[top]]), minlength=len(xs))
    worst = np.argsort(counts)[::-1][:8]
    out["second_order"] = {"median_defect_over_prediction": float(np.median(defect / pred)), "spearman_defect_prediction": float(spearmanr(defect, pred)[0]),
                           "sum_defect_over_sum_prediction": float(defect.sum() / pred.sum()),
                           "relative_defect": quantiles(rel), "spearman_relative_defect_with": {
                               "distance": float(spearmanr(rel, d_air[sub])[0]), "product_of_radii": float(spearmanr(rel, ra * rb)[0]),
                               "larger_radius": float(spearmanr(rel, np.maximum(ra, rb))[0]), "cosine_between_displacements": float(spearmanr(rel, cosang)[0])},
                           "median_relative_defect_both_beyond_90pct_radius": float(np.median(rel[both_far])) if both_far.any() else float("nan"),
                           "median_relative_defect_both_inside_median_radius": float(np.median(rel[both_near])),
                           "top1pct_defect_pairs_most_frequent_matrices": [
                               {"date": str(s.dates[s.day[idx[w]]]), "slot": int(s.slot[idx[w]]), "distance_from_mean": float(r_sub[w]),
                                "share_of_top_pairs": float(counts[w] / len(top))} for w in worst]}
    so = out["second_order"]
    rep(f"chart at the Frechet mean: d2 - chart2 against ||[u,v]||2/12: median ratio {so['median_defect_over_prediction']:.2f}, "
        f"sum ratio {so['sum_defect_over_sum_prediction']:.2f}, Spearman {so['spearman_defect_prediction']:.3f}")
    sw = so["spearman_relative_defect_with"]
    rep(f"relative defect (d2 - chart2)/d2: median {so['relative_defect']['median']:.4f}, 95% {so['relative_defect']['q95']:.4f}; "
        f"Spearman with the distance {sw['distance']:.2f}, with the product of the two distances from the mean {sw['product_of_radii']:.2f}, "
        f"with the cosine between the two displacements {sw['cosine_between_displacements']:.2f}")
    rep(f"median relative defect when both matrices are beyond the 90th percentile of distance from the mean "
        f"{so['median_relative_defect_both_beyond_90pct_radius']:.4f}; both inside the median {so['median_relative_defect_both_inside_median_radius']:.4f}")
    rep("matrices most frequent in the 1% of pairs with the largest relative defect: " + "; ".join(
        f"{w['date']} slot {w['slot']} (r={w['distance_from_mean']:.1f}, in {100 * w['share_of_top_pairs']:.0f}%)"
        for w in so["top1pct_defect_pairs_most_frequent_matrices"][:5]))

    # ---- triangles: chart at a data point
    tri = rng.integers(0, t_len, (TRIPLES, 3))
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 0] != tri[:, 2]) & (tri[:, 1] != tri[:, 2])]
    ratio_rand = dg.chart_dist(x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]) / airm.dist(x[tri[:, 0]], x[tri[:, 1]])
    j = np.arange(1, t_len - 1)
    ratio_cons = dg.chart_dist(x[j - 1], x[j + 1], x[j]) / airm.dist(x[j - 1], x[j + 1])
    out["triangles"] = {"random_triples_chart_at_third_point": quantiles(ratio_rand), "consecutive_chart_at_middle_point": quantiles(ratio_cons)}
    rep(f"triangles, chart at a data point C: random triples median ratio {np.median(ratio_rand):.3f} (5% {np.quantile(ratio_rand, 0.05):.3f}); "
        f"C = S_t for the pair (S_t-1, S_t+1): median {np.median(ratio_cons):.3f} (5% {np.quantile(ratio_cons, 0.05):.3f})")

    # ---- parallel transport: rotation between consecutive matrices and holonomy
    rot = dg.transport_rotation(x[:-1], x[1:])
    om = dg.whitened_steps(x)
    g = dg.goe(n, t_len - 1, rng)
    turned = rot @ g @ np.swapaxes(rot, -1, -2)
    rel_generic = np.sqrt(((turned - g) ** 2).sum((-1, -2)) / (g ** 2).sum((-1, -2)))
    prev = om[:-1]
    turned_prev = rot[1:] @ prev @ np.swapaxes(rot[1:], -1, -2)
    rel_prev = np.sqrt(((turned_prev - prev) ** 2).sum((-1, -2)) / (prev ** 2).sum((-1, -2)))
    angle = np.sqrt(((rot - eye) ** 2).sum((-1, -2)))
    hol = {}
    loops = {"consecutive (S_t, S_t+1, S_t+2)": (x[:-2], x[1:-1], x[2:]),
             "through the mean (M, S_t, S_t+1)": (np.broadcast_to(mean, x[:-1].shape), x[:-1], x[1:]),
             "random triples": (x[tri[:5000, 0]], x[tri[:5000, 1]], x[tri[:5000, 2]])}
    for key, (pa, pb, pc) in loops.items():
        root = airm.sqrtm(pa)
        v = root @ dg.goe(n, len(pa), rng) @ root
        dv = dg.holonomy(pa, pb, pc, v) - v
        hol[key] = quantiles(airm.norm(pa, dv) / airm.norm(pa, v))
    # the same step in two frames: transported to the mean, and as a difference in the chart at the mean
    st, sc = dg.steps_transported(x, mean), dg.steps_chart(x, mean)
    cos_frames = (st * sc).sum(1) / (np.linalg.norm(st, axis=1) * np.linalg.norm(sc, axis=1))
    norm_ratio = np.linalg.norm(sc, axis=1) / np.linalg.norm(st, axis=1)
    le_steps = dg.steps_chart(x, eye)
    out["transport"] = {"rotation_norm_O_minus_I": quantiles(angle), "relative_change_generic_vector": quantiles(rel_generic),
                        "relative_change_previous_step": quantiles(rel_prev), "holonomy_relative_change": hol,
                        "cosine_transported_step_vs_mean_chart_step": quantiles(cos_frames), "norm_ratio_mean_chart_over_true_step": quantiles(norm_ratio),
                        "norm_ratio_log_euclidean_over_true_step": quantiles(np.linalg.norm(le_steps, axis=1) / np.linalg.norm(st, axis=1))}
    tr = out["transport"]
    rep(f"parallel transport S_t -> S_t+1 in whitened frames is a rotation O: ||O - I|| median {tr['rotation_norm_O_minus_I']['median']:.3f}; "
        f"it changes a generic tangent vector by {100 * tr['relative_change_generic_vector']['median']:.1f}% of its norm (median), "
        f"the previous step by {100 * tr['relative_change_previous_step']['median']:.1f}%")
    rep("holonomy around geodesic triangles, relative change of a generic vector (median, 95%): " + "; ".join(
        f"{k}: {100 * v['median']:.1f}%, {100 * v['q95']:.1f}%" for k, v in hol.items()))
    rep(f"one step in two frames (transported to the mean / difference in the chart at the mean): cosine median "
        f"{tr['cosine_transported_step_vs_mean_chart_step']['median']:.4f}, 5% {tr['cosine_transported_step_vs_mean_chart_step']['q05']:.4f}; "
        f"norm ratio median {tr['norm_ratio_mean_chart_over_true_step']['median']:.4f}")

    # ---- noise reference: pure measurement noise around the Frechet mean
    w = dg.sample_cov(m, 400, rng, mean, shrink=s.shrink)
    iw = np.triu_indices(len(w), 1)
    dn = airm.pairwise_dist(w, n_jobs=JOBS)[iw]
    null = {k: float(np.median(dg.euclid_pairwise(dg.tangent_coords(w, b))[iw] / dn)) for k, b in bases.items()}
    out["noise_reference_median_ratio"] = null
    rep("pure Gaussian measurement noise around the Frechet mean, median chart/affine-invariant ratio: " + ", ".join(f"{k} {v:.3f}" for k, v in null.items()))

    keep = {"d_air": d_air, "charts": charts, "defect": defect, "pred": pred, "r": r, "ratio_rand": ratio_rand, "ratio_cons": ratio_cons}
    return out, keep


def main() -> None:
    folder = outdir("g03_curvature")
    rep = Report(folder)
    rng = np.random.default_rng(SEED + 3)
    panel = family_panel()
    rep(f"g03 curvature of the region occupied by the data; seed {SEED + 3}; up to {MAX_POINTS} matrices for all-pairs statistics")
    results, keep = {}, {}
    for name in STANDARD:
        results[name], keep[name] = analyse(name, rep, rng, panel)
    dump(folder / "numbers.json", results)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    colors = {"identity (log-Euclidean)": "C3", "diagonal of the mean": "C1", "Frechet mean": "C0"}
    for ax, name in zip(axes, STANDARD):
        for k, v in results[name]["charts_all_pairs"].items():
            d = v["by_decile"]
            ax.plot(d["distance"], d["median_ratio"], marker="o", ms=3, color=colors[k], label=f"chart at {k}")
            ax.plot(d["distance"], d["q05_ratio"], ls=":", color=colors[k])
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xlabel("affine-invariant distance (decile medians)")
        ax.set_title(name)
    axes[0].set_ylabel("chart distance / affine-invariant distance\n(solid: median, dotted: 5th percentile)")
    axes[0].legend(fontsize=7)
    savefig(fig, folder / "fig_chart_ratio.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    k = keep["w70"]
    sub = np.random.default_rng(0).choice(len(k["defect"]), 6000, replace=False)
    axes[0].loglog(k["pred"][sub], k["defect"][sub], ".", ms=2, alpha=0.4)
    lim = [k["pred"][sub].min(), k["pred"][sub].max()]
    axes[0].plot(lim, lim, color="k", lw=0.7)
    axes[0].set_xlabel("second-order prediction ||[u, v]||^2 / 12")
    axes[0].set_ylabel("d^2 - (chart distance at the mean)^2")
    axes[0].set_title("w70: curvature defect of pairs")
    for axis in (axes[0].xaxis, axes[0].yaxis):
        axis.set_minor_formatter(plt.NullFormatter())
        axis.set_ticks([0.3, 1, 3], ["0.3", "1", "3"])
    for name in STANDARD:
        axes[1].hist(keep[name]["r"], 50, density=True, histtype="step", label=name)
        axes[2].hist(keep[name]["ratio_rand"], np.linspace(0.6, 1, 60), density=True, histtype="step", label=name)
    axes[1].set_xlabel("distance from the Frechet mean")
    axes[1].set_title("Dispersion")
    axes[1].legend(fontsize=7)
    axes[2].set_xlabel("chart at a third data point / affine-invariant distance")
    axes[2].set_title("Random geodesic triangles")
    savefig(fig, folder / "fig_curvature_defect.png")
    rep.save()


if __name__ == "__main__":
    main()
