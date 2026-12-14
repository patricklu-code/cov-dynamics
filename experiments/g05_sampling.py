"""Question 5: sampling choices.

    (a) Epps effect: correlations within and across asset groups against the return horizon (daily windows),
        and the share of zero returns per asset
    (b) correlation between affine-invariant, Euclidean and log-Euclidean pairwise distances against window
        length, return horizon and shrinkage weight
    (c) time of day: Frechet mean per slot, distances between slot means against the dispersion inside a
        slot, the share of the Frechet variance the slot explains (with a permutation test), and what removing
        the slot means does to the distances between consecutive windows
    (d) the headline numbers of g01-g03 for correlation matrices only

    OMP_NUM_THREADS=1 python -m experiments.g05_sampling
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from experiments.g00_common import FAMILY, JOBS, family_panel, GROUP_OF, SEED, STANDARD, Report, dump, load_config, noise_d2_full, outdir, pair_sets, plt, savefig
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import GROUPS, SIX, cov_series, load_panel
from spdcov.rcov import realized_cov, to_corr

HORIZONS = [1, 2, 5, 10, 15, 30]
MAX_POINTS = 1200
PERMUTATIONS = 200


# ------------------------------------------------------------------ (a) Epps effect


def epps(rep: Report, panel) -> dict:
    rep("\n== (a) Epps effect: daily windows (280 minutes), subsampled returns at each horizon ==")
    roots = panel.roots
    n = len(roots)
    grp = np.array([GROUP_OF[r] for r in roots])
    iu = np.triu_indices(n, 1)
    same = grp[iu[0]] == grp[iu[1]]
    out = {"horizons": HORIZONS, "by_horizon": {}, "zero_share": {}}
    rows = []
    for h in HORIZONS:
        c = realized_cov(panel.ret, 280, h)[:, 0]
        r = to_corr(c)
        daily_abs = np.abs(r[:, iu[0], iu[1]]).mean(0)          # mean over days of |corr|: inflated by estimation noise
        mean_corr = r[:, iu[0], iu[1]].mean(0)                  # mean over days of the signed correlation
        pooled = to_corr(c.mean(0))[iu]                         # correlation of the covariance averaged over days
        res = {"returns_per_day": 280 // h, "noise_floor_abs_corr": float(np.sqrt(2 / (np.pi * (280 // h)))),
               "mean_daily_abs_corr": {"within": float(daily_abs[same].mean()), "across": float(daily_abs[~same].mean())},
               "abs_mean_daily_corr": {"within": float(np.abs(mean_corr[same]).mean()), "across": float(np.abs(mean_corr[~same]).mean())},
               "abs_pooled_corr": {"within": float(np.abs(pooled[same]).mean()), "across": float(np.abs(pooled[~same]).mean())},
               "mean_daily_corr_within_group": {}}
        for g in GROUPS:
            sel = same & (grp[iu[0]] == g)
            res["mean_daily_corr_within_group"][g] = float(mean_corr[sel].mean())
        cross = {"equity-crypto": ("equity", "crypto"), "equity-metals": ("equity", "metals"), "fx-metals": ("fx", "metals"), "equity-fx": ("equity", "fx")}
        res["mean_daily_corr_between"] = {}
        for key, (ga, gb) in cross.items():
            sel = ((grp[iu[0]] == ga) & (grp[iu[1]] == gb)) | ((grp[iu[0]] == gb) & (grp[iu[1]] == ga))
            res["mean_daily_corr_between"][key] = float(mean_corr[sel].mean())
        out["by_horizon"][h] = res
        rows.append([f"{h} min", str(280 // h), res["abs_mean_daily_corr"]["within"], res["abs_mean_daily_corr"]["across"], res["abs_pooled_corr"]["within"],
                     res["abs_pooled_corr"]["across"], res["mean_daily_abs_corr"]["within"], res["mean_daily_abs_corr"]["across"], res["noise_floor_abs_corr"],
                     *[res["mean_daily_corr_within_group"][g] for g in GROUPS]])
        agg = panel.ret[:, : (280 // h) * h].reshape(panel.ret.shape[0], 280 // h, h, n).sum(2)
        out["zero_share"][h] = dict(zip(roots, (agg == 0).mean((0, 1))))
    rep.table(["horizon", "returns/day", "|mean corr| within", "across", "|pooled corr| within", "across", "mean |corr| within", "across",
               "noise floor of |corr|", *[f"{g} (signed)" for g in GROUPS]], rows)
    rep("'|mean corr|': correlation averaged over days, then absolute value, then averaged over pairs. 'mean |corr|' takes the absolute value "
        "day by day and is inflated by estimation noise (floor = E|r| for uncorrelated series with that many returns).")
    h1, h30 = out["by_horizon"][1], out["by_horizon"][30]
    rep(f"from 1 to 30 minutes the within-group |mean corr| goes {h1['abs_mean_daily_corr']['within']:.3f} -> {h30['abs_mean_daily_corr']['within']:.3f} "
        f"(x{h30['abs_mean_daily_corr']['within'] / h1['abs_mean_daily_corr']['within']:.2f}), across groups "
        f"{h1['abs_mean_daily_corr']['across']:.3f} -> {h30['abs_mean_daily_corr']['across']:.3f} "
        f"(x{h30['abs_mean_daily_corr']['across'] / h1['abs_mean_daily_corr']['across']:.2f})")
    rep("share of zero returns per asset:")
    rep.table(["horizon", *roots], [[f"{h} min", *[out["zero_share"][h][r] for r in roots]] for h in HORIZONS], "{:.2f}")
    return out


# ------------------------------------------------------------------ (b) distance correlations


def distance_correlations(x: np.ndarray, rng) -> dict:
    idx = np.sort(rng.choice(len(x), min(len(x), MAX_POINTS), replace=False))
    xs = x[idx]
    iu = np.triu_indices(len(xs), 1)
    d_air = airm.pairwise_dist(xs, n_jobs=JOBS)[iu]
    d_le = airm.log_euclid_dist(xs)[iu]
    d_euc = dg.euclid_pairwise(xs.reshape(len(xs), -1))[iu]
    d_mean = dg.euclid_pairwise(dg.tangent_coords(xs, airm.frechet_mean(xs)))[iu]
    cs = to_corr(xs)
    dc_air = airm.pairwise_dist(cs, n_jobs=JOBS)[iu]
    dc_euc = dg.euclid_pairwise(cs.reshape(len(cs), -1))[iu]
    sub = rng.choice(len(d_air), min(len(d_air), 200_000), replace=False)
    sp = lambda a, b: float(spearmanr(a[sub], b[sub])[0])
    pe = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    return {"points": len(xs), "pearson_airm_euclid": pe(d_air, d_euc), "spearman_airm_euclid": sp(d_air, d_euc),
            "pearson_airm_logeuclid": pe(d_air, d_le), "spearman_airm_logeuclid": sp(d_air, d_le),
            "median_ratio_logeuclid": float(np.median(d_le / d_air)), "pearson_airm_meanchart": pe(d_air, d_mean),
            "median_ratio_meanchart": float(np.median(d_mean / d_air)),
            "corr_matrices_pearson_airm_euclid": pe(dc_air, dc_euc), "corr_matrices_spearman_airm_euclid": sp(dc_air, dc_euc)}


def distance_grid(rep: Report, rng, panel) -> list[dict]:
    rep("\n== (b) correlation of pairwise distances against window, return horizon and shrinkage ==")
    rows, table = [], []
    grids = [("18 assets", None, [280, 140, 93, 70]), ("six assets", SIX, [280, 140, 70, 35, 20])]
    for label, roots, windows in grids:
        p = panel if roots is None else panel.select(roots)
        for window in windows:
            for step in (1, 5):
                for shrink in (0.0, 0.05, 0.2, 0.5):
                    try:
                        s = cov_series(p, window, step, shrink)
                    except ValueError:
                        continue
                    row = {"panel": label, "window": window, "return_min": step, "shrink": shrink, "matrices": len(s),
                           "returns_per_window": window // step, **distance_correlations(s.cov, rng)}
                    rows.append(row)
                    table.append([label, str(window), str(step), f"{shrink:g}", str(len(s)), row["pearson_airm_euclid"], row["spearman_airm_euclid"],
                                  row["pearson_airm_logeuclid"], row["spearman_airm_logeuclid"], row["median_ratio_logeuclid"], row["median_ratio_meanchart"],
                                  row["corr_matrices_pearson_airm_euclid"], row["corr_matrices_spearman_airm_euclid"]])
    rep.table(["panel", "window", "return min", "shrink", "T", "AIRM~Euclid Pearson", "Spearman", "AIRM~logE Pearson", "Spearman", "logE/AIRM median",
               "mean chart/AIRM", "corr matrices: Pearson", "Spearman"], table)
    return rows


# ------------------------------------------------------------------ (c) time of day


def permutation_p(x, labels, day, observed_within, rng, n_perm=PERMUTATIONS) -> tuple[float, float]:
    """Shuffle the labels inside each day; p-value of the within-label variance and the mean of the null."""
    null = np.array([dg.within_variance(x, _shuffle_within(labels, day, rng)) for _ in range(n_perm)])
    return float((1 + (null <= observed_within).sum()) / (1 + n_perm)), float(null.mean())


def _shuffle_within(labels: np.ndarray, groups: np.ndarray, rng) -> np.ndarray:
    key = groups.astype(float) + rng.random(len(groups)) * 0.5
    order = np.argsort(key, kind="stable")           # positions sorted by group, random inside a group
    home = np.argsort(groups, kind="stable")         # positions sorted by group, original order
    out = np.empty_like(labels)
    out[home] = labels[order]
    return out


def time_of_day(rep: Report, rng, panel) -> dict:
    rep("\n== (c) time of day ==")
    out = {}
    cases = [(name, None) for name in ("half", "w70", "six35")] + [("six20", dict(roots=SIX, window=20, shrink=0.05))]
    for name, spec in cases:
        if spec is None:
            s, wr, p = load_config(name, panel)
        else:
            p = panel.select(spec["roots"])
            try:
                s = cov_series(p, spec["window"], 1, spec["shrink"])
            except ValueError as err:  # a window in which one asset's price does not move
                rep(f"{name}: skipped ({err})")
                continue
            wr = dg.window_returns(p.ret, spec["window"])
        x, n, k = s.cov, len(s.roots), s.per_day
        an = dg.frechet_anova(x, s.slot)
        pval, null_within = permutation_p(x, s.slot, s.day, an["within"], rng)
        grand = an["mean"]
        lvl = np.array([(dg.logdet(mm) - dg.logdet(grand)) / n for mm in an["means"]])
        shape = np.array([np.sqrt(dg.level_shape_d2(mm, grand)[1]) for mm in an["means"]])
        dm = airm.pairwise_dist(an["means"])
        iu = np.triu_indices(k, 1)
        noise = noise_d2_full(s, wr, rng)
        between_level = float((an["counts"] * n * lvl ** 2).sum() / an["counts"].sum())
        # remove the slot means: x -> G_s x G_s' with G_s = M^(1/2) M_s^(-1/2), which maps the slot mean to the grand mean
        root = airm.sqrtm(grand)
        g = root @ airm.invsqrtm(an["means"])
        gx = g[s.slot]
        adj = airm.sym(gx @ x @ np.swapaxes(gx, -1, -2))
        pairs = pair_sets(s, rng, 100)
        cons = {}
        for key in ("consecutive", "intraday", "overnight"):
            i, j = pairs[key]
            before, after = dg.d2_parts(x[i], x[j]), dg.d2_parts(adj[i], adj[j])
            cons[key] = {"d2_before": float(before["airm"].mean()), "d2_after": float(after["airm"].mean()),
                         "level_before": float(before["level"].mean()), "level_after": float(after["level"].mean()),
                         "noise_share_before": noise["airm"] / float(before["airm"].mean()), "noise_share_after": noise["airm"] / float(after["airm"].mean())}
        signal_total = an["total"] - noise["airm"] / 2
        out[name] = {"slots": k, "n": n, "window": s.window, "total": an["total"], "within": an["within"], "between": an["between"],
                     "explained": an["explained"], "between_over_total": an["between"] / an["total"], "permutation_p": pval,
                     "explained_under_permutation": 1 - null_within / an["total"], "noise_variance_per_matrix": noise["airm"] / 2,
                     "explained_share_of_signal_variance": (an["total"] - an["within"]) / signal_total,
                     "level_share_of_between": between_level / an["between"], "slot_level_per_dimension": lvl, "slot_variance_ratio": np.exp(lvl),
                     "slot_shape_distance_to_grand_mean": shape, "within_rms_by_slot": np.sqrt(an["within_by_label"]),
                     "distance_between_slot_means": dm, "mean_distance_between_slot_means": float(dm[iu].mean()),
                     "max_distance_between_slot_means": float(dm[iu].max()), "consecutive_after_removing_slot_means": cons}
        o = out[name]
        rep(f"{name}: {k} slots of {s.window} min, n={n}. Frechet variance {o['total']:.2f}, within slots {o['within']:.2f}, between {o['between']:.2f}: "
            f"the slot explains {100 * o['explained']:.1f}% (permutation inside days: {100 * o['explained_under_permutation']:.1f}%, p = {pval:.3f}); "
            f"{100 * o['explained_share_of_signal_variance']:.1f}% of the variance net of measurement noise; {100 * o['level_share_of_between']:.0f}% of the between-slot part is level")
        rep("  variance level of each slot against the grand mean (ratio): " + " ".join(f"{v:.2f}" for v in o["slot_variance_ratio"])
            + " | shape distance of each slot mean to the grand mean: " + " ".join(f"{v:.2f}" for v in shape))
        rep(f"  distance between slot means: mean {o['mean_distance_between_slot_means']:.2f}, max {o['max_distance_between_slot_means']:.2f}; "
            f"rms distance of a matrix to its slot mean: {np.sqrt(o['within']):.2f}")
        c = cons["intraday"]
        rep(f"  after removing the slot means, next-window (same day) d2 goes {c['d2_before']:.2f} -> {c['d2_after']:.2f} (level part {c['level_before']:.2f} -> "
            f"{c['level_after']:.2f}); the noise share of it goes {c['noise_share_before']:.2f} -> {c['noise_share_after']:.2f}; overnight d2 "
            f"{cons['overnight']['d2_before']:.2f} -> {cons['overnight']['d2_after']:.2f}")
    # calendar labels on the daily configuration
    s, wr, _ = load_config("daily", panel)
    dates = s.dates[s.day]
    weekday = (dates.astype("datetime64[D]").astype(int) + 3) % 7
    quarter = (dates.astype("datetime64[M]").astype(int) // 3)
    out["daily_calendar"] = {}
    for key, lab in (("weekday", weekday), ("quarter", quarter)):
        an = dg.frechet_anova(s.cov, lab)
        null = np.array([dg.within_variance(s.cov, rng.permutation(lab)) for _ in range(PERMUTATIONS)])
        pval = float((1 + (null <= an["within"]).sum()) / (1 + PERMUTATIONS))
        out["daily_calendar"][key] = {"labels": len(an["labels"]), "explained": an["explained"], "explained_under_permutation": float(1 - null.mean() / an["total"]),
                                      "permutation_p": pval}
        rep(f"daily, {key} ({len(an['labels'])} labels): explains {100 * an['explained']:.1f}% of the Frechet variance "
            f"(random labels {100 * (1 - null.mean() / an['total']):.1f}%, p = {pval:.3f})")
    return out


# ------------------------------------------------------------------ (d) correlation matrices only


def correlation_only(rep: Report, rng, panel) -> dict:
    rep("\n== (d) correlation matrices only (affine-invariant metric on the correlation matrices as SPD points) ==")
    out, rows = {}, []
    for name in STANDARD:
        s, wr, _ = load_config(name, panel)
        n, m, t_len = len(s.roots), s.window, len(s)
        x = to_corr(s.cov)
        mean = airm.frechet_mean(x)
        a, b = dg.split_half(wr.reshape(t_len, m, n), "oddeven", None, s.shrink)
        ok = dg.spd_mask(a) & dg.spd_mask(b)
        a, b = to_corr(np.where(ok[:, None, None], a, np.eye(n))), to_corr(np.where(ok[:, None, None], b, np.eye(n)))
        noise = airm.dist(a[ok], b[ok]) ** 2
        pairs = pair_sets(s, rng)
        res = {"dispersion": float((airm.dist(mean, x) ** 2).mean())}
        w1 = to_corr(dg.sample_cov(m, 1500, rng, airm.frechet_mean(s.cov), shrink=s.shrink))
        w2 = to_corr(dg.sample_cov(m, 1500, rng, airm.frechet_mean(s.cov), shrink=s.shrink))
        null = float((airm.dist(w1, w2) ** 2).mean())
        for key in ("consecutive", "next_day_same_slot", "random"):
            i, j = pairs[key]
            keep = ok[i] & ok[j]
            obs = airm.dist(x[i], x[j]) ** 2
            cross = dg.split_half_cross(a, b, i[keep], j[keep], lambda u, v: {"airm": airm.dist(u, v) ** 2})["airm"]
            boot = dg.day_block_bootstrap({"obs": (obs, s.day[i]), "cross": (cross, s.day[i[keep]]), "noise": (noise, s.day[ok])}, len(s.dates),
                                          lambda mu: {"share": 1 - (mu["cross"] - mu["noise"]) / mu["obs"]}, 10, 1000)
            res[key] = {"mean_d2": float(obs.mean()), "noise_share_additive": boot["share"], "noise_share_gaussian": null / float(obs.mean())}
        dc = distance_correlations(s.cov, rng)
        idx = np.sort(rng.choice(t_len, min(t_len, MAX_POINTS), replace=False))
        iu = np.triu_indices(len(idx), 1)
        d_air = airm.pairwise_dist(x[idx], n_jobs=JOBS)[iu]
        res["median_ratio_logeuclid"] = float(np.median(airm.log_euclid_dist(x[idx])[iu] / d_air))
        res["median_ratio_meanchart"] = float(np.median(dg.euclid_pairwise(dg.tangent_coords(x[idx], mean))[iu] / d_air))
        res["pearson_airm_euclid"], res["spearman_airm_euclid"] = dc["corr_matrices_pearson_airm_euclid"], dc["corr_matrices_spearman_airm_euclid"]
        if s.per_day > 1:
            an = dg.frechet_anova(x, s.slot)
            res["slot_explained"] = an["explained"]
        u = dg.steps_chart(x, mean)
        res["step_autocorr_lag1"] = float(dg.trace_autocorr(u, 1)[0])
        out[name] = res
        c = res["consecutive"]["noise_share_additive"]
        rows.append([name, f"{res['dispersion']:.2f}", f"{res['consecutive']['mean_d2']:.2f}", f"{c['value']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]",
                     f"{res['consecutive']['noise_share_gaussian']:.2f}", f"{res['next_day_same_slot']['noise_share_additive']['value']:.2f}",
                     f"{res['random']['noise_share_additive']['value']:.2f}", f"{res['median_ratio_logeuclid']:.3f}", f"{res['median_ratio_meanchart']:.3f}",
                     f"{res['pearson_airm_euclid']:.2f}", f"{res['spearman_airm_euclid']:.2f}", f"{100 * res.get('slot_explained', float('nan')):.1f}%",
                     f"{res['step_autocorr_lag1']:.3f}"])
    rep.table(["config", "Frechet variance", "consecutive d2", "noise share (odd/even)", "(gaussian)", "next-day noise share", "random-pair noise share",
               "logE/AIRM", "mean chart/AIRM", "AIRM~Euclid Pearson", "Spearman", "slot explains", "step autocorr lag 1"], rows)
    return out


def figures(folder, ep, grid, tod, panel) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    hs = HORIZONS
    for key, ls, lab in (("abs_mean_daily_corr", "-", "|mean of daily correlations|"), ("abs_pooled_corr", "--", "|correlation of pooled covariance|")):
        axes[0].plot(hs, [ep["by_horizon"][h][key]["within"] for h in hs], ls, color="C0", marker="o", ms=3, label=f"within groups, {lab}")
        axes[0].plot(hs, [ep["by_horizon"][h][key]["across"] for h in hs], ls, color="C3", marker="o", ms=3, label=f"across groups, {lab}")
    axes[0].set_xscale("log")
    axes[0].set_xticks(hs, [str(h) for h in hs])
    axes[0].set_xlabel("return horizon (minutes)")
    axes[0].set_ylabel("average absolute correlation")
    axes[0].legend(fontsize=6.5)
    for g in GROUPS:
        axes[1].plot(hs, [ep["by_horizon"][h]["mean_daily_corr_within_group"][g] for h in hs], marker="o", ms=3, label=g)
    axes[1].set_xscale("log")
    axes[1].set_xticks(hs, [str(h) for h in hs])
    axes[1].set_xlabel("return horizon (minutes)")
    axes[1].set_ylabel("mean correlation inside the group")
    axes[1].legend(fontsize=7, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 0.12))
    roots = panel.roots
    colors = {g: f"C{q}" for q, g in enumerate(GROUPS)}
    axes[2].bar(range(len(roots)), [ep["zero_share"][1][r] for r in roots], color=[colors[GROUP_OF[r]] for r in roots])
    axes[2].plot(range(len(roots)), [ep["zero_share"][5][r] for r in roots], "k_", ms=9, label="five-minute returns")
    axes[2].set_xticks(range(len(roots)), roots, rotation=90, fontsize=7)
    axes[2].set_ylabel("share of zero returns (bars: one minute)")
    axes[2].legend(fontsize=7)
    savefig(fig, folder / "fig_epps.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for label, color in (("18 assets", "C0"), ("six assets", "C1")):
        for step, ls in ((1, "-"), (5, "--")):
            rows = [r for r in grid if r["panel"] == label and r["return_min"] == step and r["shrink"] == 0.05]
            if rows:
                w = [r["window"] for r in rows]
                axes[0].plot(w, [r["pearson_airm_euclid"] for r in rows], ls, color=color, marker="o", ms=3, label=f"{label}, {step}-min returns")
                axes[1].plot(w, [r["pearson_airm_logeuclid"] for r in rows], ls, color=color, marker="o", ms=3, label=f"{label}, {step}-min returns")
    for ax, lab in ((axes[0], "Pearson: affine-invariant vs Euclidean distance"), (axes[1], "Pearson: affine-invariant vs log-Euclidean distance")):
        ax.set_xscale("log")
        ax.set_xticks([20, 35, 70, 140, 280], ["20", "35", "70", "140", "280"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("window length (minutes), shrink 0.05")
        ax.set_ylabel(lab)
        ax.legend(fontsize=7)
    for label, window, color in (("18 assets", 70, "C0"), ("18 assets", 280, "C2"), ("six assets", 35, "C1")):
        rows = [r for r in grid if r["panel"] == label and r["window"] == window and r["return_min"] == 1]
        axes[2].plot([r["shrink"] for r in rows], [r["pearson_airm_euclid"] for r in rows], color=color, marker="o", ms=3, label=f"{label}, window {window}: vs Euclidean")
        axes[2].plot([r["shrink"] for r in rows], [r["pearson_airm_logeuclid"] for r in rows], ":", color=color, marker="s", ms=3, label=f"{label}, window {window}: vs log-Euclidean")
    axes[2].set_xlabel("shrinkage weight")
    axes[2].set_ylabel("Pearson correlation of pairwise distances")
    axes[2].set_ylim(0.0, 1.03)
    axes[2].legend(fontsize=6, loc="lower left", ncol=2)
    savefig(fig, folder / "fig_distance_correlations.png")

    names = [k for k in ("half", "w70", "six35", "six20") if k in tod]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for name in names:
        o = tod[name]
        centre = (np.arange(o["slots"]) + 0.5) * o["window"]
        axes[0].plot(centre, o["slot_variance_ratio"], marker="o", ms=3, label=name)
    axes[0].axhline(1, color="k", lw=0.6)
    axes[0].set_xlabel("minutes after 08:35 Chicago (slot centre)")
    axes[0].set_ylabel("variance level of the slot mean / grand mean")
    axes[0].legend(fontsize=7)
    xs = np.arange(len(names))
    axes[1].bar(xs - 0.2, [100 * tod[k]["explained"] for k in names], 0.4, label="share of Frechet variance explained by the slot")
    axes[1].bar(xs + 0.2, [100 * tod[k]["explained_share_of_signal_variance"] for k in names], 0.4, label="share of the variance net of measurement noise")
    axes[1].plot(xs - 0.2, [100 * tod[k]["explained_under_permutation"] for k in names], "k_", ms=12, label="slot labels shuffled inside days")
    axes[1].set_xticks(xs, names)
    axes[1].set_ylabel("percent")
    axes[1].set_ylim(0, 1.45 * max(100 * tod[k]["explained_share_of_signal_variance"] for k in names))
    axes[1].legend(fontsize=6.5, loc="upper right")
    o = tod["six35"]
    im = axes[2].imshow(o["distance_between_slot_means"], cmap="viridis")
    axes[2].grid(False)
    axes[2].set_title(f"six35: distance between slot means\n(rms distance of a matrix to its slot mean: {np.sqrt(o['within']):.2f})", fontsize=9)
    axes[2].set_xlabel("slot")
    axes[2].set_ylabel("slot")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03)
    savefig(fig, folder / "fig_time_of_day.png")


def main() -> None:
    folder = outdir("g05_sampling")
    rep = Report(folder)
    rng = np.random.default_rng(SEED + 5)
    panel = family_panel()
    rep(f"g05 sampling choices; seed {SEED + 5}; up to {MAX_POINTS} matrices for all-pairs statistics; {PERMUTATIONS} permutations")
    ep = epps(rep, panel)
    grid = distance_grid(rep, rng, panel)
    tod = time_of_day(rep, rng, panel)
    corr = correlation_only(rep, rng, panel)
    dump(folder / "numbers.json", {"epps": ep, "distance_grid": grid, "time_of_day": tod, "correlation_matrices": corr})
    figures(folder, ep, grid, tod, panel)
    rep.save()


if __name__ == "__main__":
    main()
