"""The rotation that parallel transport corrects, as a function of scale (parts B and C of the confirmation round).

For two matrices A and B, parallel transport along the geodesic followed by whitening at B differs from whitening
at A by the rotation Q = B^-1/2 (B A^-1)^1/2 A^1/2 (dg.transport_rotation). Whitening at A is transport from A to
the identity, so Q is the holonomy of the geodesic triangle (I, A, B). Measured here:

    raw pairs        matrices k windows apart, k = 1, 2, 4, ... (to 256 and beyond while 30 pairs remain)
    smoothed pairs   Frechet means of m days of consecutive matrices (m = 1, 2, 5, 10, 20, 60), blocks that do not
                     overlap, the same separations
    split halves     the two half-sample matrices of one window (or the two half-sample means of one block) have
                     the same true covariance: their Q is noise. Signal = cross-window halves minus same-window
                     halves, in mean squares (exact to first order for ||Q - I||^2 and for the squared distance and
                     its parts; a convention for the largest angle). Second estimate of the signal: the inner
                     product of the generators computed from the first halves and from the second halves.
    slot means       each slot's Frechet mean against the common mean
    period means     epochs (breaks 2025-04-03, 2025-10-02, 2026-03-06), 12-month and 6-month blocks from 1 November
    holonomy         of the triangle of three points k apart, against the small-triangle value [u, v] / 8
    decomposition    of each displacement in the eigenbasis of its base point: level, commuting (same eigenvectors,
                     other eigenvalues), rotating (turns the eigenvectors); dg.displacement_parts
    reference        Q for a displacement of the same length in a direction drawn uniformly, at the Frechet mean
    part C           distance in the flat chart at the common Frechet mean against the affine-invariant distance for
                     the same pairs, and what the difference follows (dg.chart_defect_parts)

Everything is also computed in coordinates whitened at the common Frechet mean M (columns ending in _m): there the
rotation is the holonomy of the triangle (M, A, B) and does not depend on the units of the assets.

    OMP_NUM_THREADS=1 python -m experiments.g08_transport_scale [--families v2,hold,all,tick,hold_tick] [--jobs 8]
    ... --figures-only      report and figures again from the numbers in the folder

writes results/g_geometry/g08_transport_scale/: report.txt, numbers.json, scatter_points.json (subsamples of single
pairs, for the figures), fig_rotation_vs_distance.png (the figure asked for; v2 and holdout), the same in the frame
whitened at the common mean, fig_chart_vs_rotating_share.png (part C), fig_holonomy_smoothed.png, and *_other.png for
the four years and the tick-based series. The synthetic check of the split-half subtraction is g08x_quadrature_check.
"""
from __future__ import annotations

import argparse

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from experiments.g00_common import OUT, SEED, STANDARD, Report, dump, full_name, plt
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import panel_for, standard_series, CONFIGS

SMOOTH_DAYS = [1, 2, 5, 10, 20, 60]
MIN_PAIRS = 30
BREAKS = ["2025-04-03", "2025-10-02", "2026-03-06"]  # epochs found by the embedding study on development data
DEG = 180 / np.pi
ADD = ["d2", "level", "commuting", "rotating", "rotating_eff", "size2", "angle2", "size2_m", "angle2_m", "rotating_eff_m", "rotating_m",
       "commuting_m", "s_commuting", "s_rotating", "s_commuting_m", "s_rotating_m"]
SHARES = ["level", "commuting", "rotating", "rotating_eff", "rotating_m", "commuting_m", "rotating_eff_m", "s_commuting", "s_rotating", "s_commuting_m",
          "s_rotating_m"]


def whiten(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    return airm.sym(ir @ x @ ir)


def measure(a: np.ndarray, b: np.ndarray, ir: np.ndarray) -> dict[str, np.ndarray]:
    """Rotation and displacement for each pair (a_i, b_i), in the asset frame and in the frame whitened at M."""
    n = a.shape[-1]
    q = dg.transport_rotation(a, b)
    p = dg.displacement_parts(a, b)
    aw, bw = whiten(a, ir), whiten(b, ir)
    qm = dg.transport_rotation(aw, bw)
    pm = dg.displacement_parts(aw, bw)
    ang, angm = dg.rotation_angles(q)[..., 0], dg.rotation_angles(qm)[..., 0]
    sp, spm = dg.spectral_parts(a, b), dg.spectral_parts(aw, bw)
    return {"s_commuting": sp["commuting"], "s_rotating": sp["rotating"], "s_commuting_m": spm["commuting"], "s_rotating_m": spm["rotating"],
            "d2": p["d2"], "level": p["level"], "commuting": p["commuting"], "rotating": p["rotating"], "rotating_eff": p["rotating_eff"],
            "angle": ang, "angle2": ang ** 2, "size2": dg.rotation_size(q) ** 2, "k2": p["k_norm"] ** 2 / (2 * n),
            "angle_m": angm, "angle2_m": angm ** 2, "size2_m": dg.rotation_size(qm) ** 2, "rotating_eff_m": pm["rotating_eff"],
            "rotating_m": pm["rotating"], "commuting_m": pm["commuting"], "skew": dg.skew_part(q), "skew_m": dg.skew_part(qm)}


def summarise(ms: dict[str, np.ndarray]) -> dict:
    d2 = ms["d2"].mean()
    out = {"pairs": int(len(ms["d2"])), "dist_rms": float(np.sqrt(d2)), "dist_mean": float(np.sqrt(ms["d2"]).mean()),
           "angle_mean_deg": float(ms["angle"].mean() * DEG), "angle_median_deg": float(np.median(ms["angle"]) * DEG),
           "angle_q90_deg": float(np.quantile(ms["angle"], 0.9) * DEG), "angle_rms_deg": float(np.sqrt(ms["angle2"].mean()) * DEG),
           "size_rms": float(np.sqrt(ms["size2"].mean())), "size_first_order": float(np.sqrt(ms["k2"].mean())),
           "angle_m_mean_deg": float(ms["angle_m"].mean() * DEG), "size_m_rms": float(np.sqrt(ms["size2_m"].mean()))}
    for key in SHARES:
        out["share_" + key] = float(ms[key].mean() / d2)
    return out


def pair_block(pts: np.ndarray, i: np.ndarray, j: np.ndarray, ir: np.ndarray, halves, rng, keep_scatter: int = 300, min_valid: int = 5) -> dict:
    """Everything for the pairs (pts[i], pts[j]). halves = (h1, h2, valid) are the half-sample versions of pts."""
    ms = measure(pts[i], pts[j], ir)
    out = summarise(ms)
    sub = rng.choice(len(i), min(len(i), keep_scatter), replace=False)
    out["scatter"] = {"d": np.sqrt(ms["d2"][sub]), "angle_deg": ms["angle"][sub] * DEG, "angle_m_deg": ms["angle_m"][sub] * DEG}
    if halves is None:
        return out
    h1, h2, valid = halves
    keep = valid[i] & valid[j]
    ii, jj = i[keep], j[keep]
    if len(ii) < min_valid:
        return out
    cross = [measure(h1[ii], h2[jj], ir), measure(h2[ii], h1[jj], ir), measure(h1[ii], h1[jj], ir), measure(h2[ii], h2[jj], ir)]
    pts_used = np.unique(np.concatenate([ii, jj]))
    same = measure(h1[pts_used], h2[pts_used], ir)
    sig = {k: float(np.mean([c[k].mean() for c in cross]) - same[k].mean()) for k in ADD}
    root = lambda v: float(np.sqrt(max(v, 0.0)))
    # reproducible part: generators from the first halves against generators from the second halves
    rep2 = 0.5 * ((cross[2]["skew"] * cross[3]["skew"]).sum((-1, -2)).mean() + (cross[0]["skew"] * cross[1]["skew"]).sum((-1, -2)).mean())
    rep2m = 0.5 * ((cross[2]["skew_m"] * cross[3]["skew_m"]).sum((-1, -2)).mean() + (cross[0]["skew_m"] * cross[1]["skew_m"]).sum((-1, -2)).mean())
    n = pts.shape[-1]
    norm2 = np.mean([(c["skew"] ** 2).sum((-1, -2)).mean() for c in cross])
    out.update({
        "noise_dist_rms": root(same["d2"].mean()), "noise_angle_rms_deg": root(same["angle2"].mean()) * DEG,
        "noise_angle_mean_deg": float(same["angle"].mean() * DEG), "noise_size_rms": root(same["size2"].mean()),
        "noise_size_m_rms": root(same["size2_m"].mean()),
        "noise_share_rotating_eff": float(same["rotating_eff"].mean() / same["d2"].mean()),
        "noise_share_level": float(same["level"].mean() / same["d2"].mean()),
        "half_cross_angle_rms_deg": root(np.mean([c["angle2"].mean() for c in cross])) * DEG,
        "half_cross_size_rms": root(np.mean([c["size2"].mean() for c in cross])),
        "signal_dist_rms": root(sig["d2"]), "signal_angle_deg": root(sig["angle2"]) * DEG, "signal_size_rms": root(sig["size2"]),
        "signal_angle_m_deg": root(sig["angle2_m"]) * DEG, "signal_size_m_rms": root(sig["size2_m"]),
        "signal_size2": sig["size2"], "signal_d2": sig["d2"],
        "reproducible_size_rms": root(rep2 / (2 * n)), "reproducible_size_m_rms": root(rep2m / (2 * n)),
        "generator_cosine_between_halves": float(rep2 / norm2),
        "noise_share_of_size2": float(1 - sig["size2"] / max(out["size_rms"] ** 2, 1e-300)),
        "noise_share_of_d2": float(1 - sig["d2"] / out["dist_rms"] ** 2)})
    for key in SHARES:
        out["signal_share_" + key] = float(sig[key] / sig["d2"]) if sig["d2"] > 0 else float("nan")
    return out


def holonomy_block(pts: np.ndarray, i: np.ndarray, step: int, halves) -> dict:
    """Triangles (pts[i], pts[i + step], pts[i + 2 step]): holonomy rotation against the small-triangle value."""
    n = pts.shape[-1]
    a, b, c = pts[i], pts[i + step], pts[i + 2 * step]
    h = dg.holonomy_rotation(a, b, c)
    k = dg.holonomy_small_triangle(a, b, c)
    ang = dg.rotation_angles(h)[:, 0]
    size = dg.rotation_size(h)
    pred_size = np.sqrt((k * k).sum((-1, -2)) / (2 * n))
    pred_ang = np.linalg.norm(k, 2, axis=(-2, -1))
    u, v = dg.whitened_log(b, a), dg.whitened_log(c, a)
    nu2, nv2 = (u * u).sum((-1, -2)), (v * v).sum((-1, -2))
    out = {"triangles": int(len(i)), "edge_rms": float(np.sqrt(0.5 * (nu2.mean() + nv2.mean()))),
           "angle_mean_deg": float(ang.mean() * DEG), "angle_rms_deg": float(np.sqrt((ang ** 2).mean()) * DEG),
           "size_rms": float(np.sqrt((size ** 2).mean())),
           "predicted_angle_mean_deg": float(pred_ang.mean() * DEG), "predicted_size_rms": float(np.sqrt((pred_size ** 2).mean())),
           "size_over_predicted": float(np.sqrt((size ** 2).mean() / (pred_size ** 2).mean())),
           "corr_size_predicted": float(np.corrcoef(size, pred_size)[0, 1]) if len(i) > 3 else float("nan"),
           # commutator of the two edges relative to two directions drawn uniformly with the same lengths
           "commutator_sq_over_edges": float((8 ** 2 * (k * k).sum((-1, -2))).mean() / (nu2 * nv2).mean())}
    if halves is not None:
        h1, h2, valid = halves
        keep = valid[i] & valid[i + step] & valid[i + 2 * step]
        ii = i[keep]
        if len(ii) >= 5:
            s1 = dg.skew_part(dg.holonomy_rotation(h1[ii], h1[ii + step], h1[ii + 2 * step]))
            s2 = dg.skew_part(dg.holonomy_rotation(h2[ii], h2[ii + step], h2[ii + 2 * step]))
            num = (s1 * s2).sum((-1, -2))
            n1, n2 = (s1 * s1).sum((-1, -2)), (s2 * s2).sum((-1, -2))
            out["generator_cosine_between_halves"] = float(num.mean() / np.sqrt(n1.mean() * n2.mean()))
            out["reproducible_size_rms"] = float(np.sqrt(max(num.mean(), 0.0) / (2 * n)))
            out["half_size_rms"] = float(np.sqrt(0.5 * (n1.mean() + n2.mean()) / (2 * n)))
    return out


def chart_block(pts: np.ndarray, i: np.ndarray, j: np.ndarray, mean: np.ndarray, rng, keep_scatter: int = 300) -> tuple[dict, dict]:
    cd = dg.chart_defect_parts(pts[i], pts[j], mean)
    ratio = cd["chart"] / cd["d"]
    out = {"pairs": int(len(i)), "dist_mean": float(cd["d"].mean()), "ratio_median": float(np.median(ratio)), "ratio_q05": float(np.quantile(ratio, 0.05)),
           "ratio_min": float(ratio.min()), "rel_defect_mean": float(cd["rel_defect"].mean()), "predicted_mean": float(cd["predicted"].mean()),
           "rotating_mean": float(cd["rotating"].mean()), "level_mean": float(cd["level"].mean()), "gap2_mean": float(cd["gap2"].mean())}
    sub = rng.choice(len(i), min(len(i), keep_scatter), replace=False)
    return out, {k: cd[k][sub] for k in ("d", "rel_defect", "predicted", "rotating", "gap2", "level")}


def separations(t_len: int) -> list[int]:
    out, k = [], 1
    while t_len - k >= MIN_PAIRS:
        out.append(k)
        k *= 2
    return out


def period_labels(dates: np.ndarray, kind: str) -> np.ndarray:
    """Labels of the days: `epoch` (the three breaks), `year` (12 months from 1 November), `halfyear` (6 months)."""
    d = dates.astype("datetime64[D]")
    if kind == "epoch":
        return np.searchsorted(np.array(BREAKS, dtype="datetime64[D]"), d, side="right")
    months = d.astype("datetime64[M]").astype(int) - (np.datetime64("2022-11", "M").astype(int))
    return months // (12 if kind == "year" else 6)


def period_block(x, day, dates, kind, ir, halves, rng, mean, min_days: int = 40) -> dict | None:
    lab_day = period_labels(dates, kind)
    keys = [k for k in np.unique(lab_day) if (lab_day == k).sum() >= min_days]
    if len(keys) < 2:
        return None
    lab = lab_day[day]
    means = np.stack([airm.frechet_mean(x[lab == k]) for k in keys])
    hv = None
    if halves is not None:
        a, b, ok = halves
        hv = (np.stack([airm.frechet_mean(a[(lab == k) & ok]) for k in keys]), np.stack([airm.frechet_mean(b[(lab == k) & ok]) for k in keys]),
              np.ones(len(keys), bool))
    spans = [f"{dates[lab_day == k][0]}..{dates[lab_day == k][-1]}" for k in keys]
    pi, pj = np.triu_indices(len(keys), 1)
    out = {"periods": spans, "days": [int((lab_day == k).sum()) for k in keys], "pairs": []}
    for a_, b_ in zip(pi, pj):
        fwd = pair_block(means, np.array([a_]), np.array([b_]), ir, hv, rng, min_valid=1)
        bwd = summarise(measure(means[[b_]], means[[a_]], ir))
        cd = dg.chart_defect_parts(means[[a_]], means[[b_]], mean)
        row = {"a": spans[a_], "b": spans[b_], "adjacent": bool(b_ == a_ + 1), **{k: v for k, v in fwd.items() if k != "scatter"},
               "chart_ratio": float(cd["chart"][0] / cd["d"][0]), "chart_rotating": float(cd["rotating"][0]), "chart_gap2": float(cd["gap2"][0])}
        for key in ("share_level", "share_commuting", "share_rotating", "share_rotating_eff"):
            row[key + "_reverse"] = bwd[key]  # the same displacement decomposed in the eigenbasis of the other end
        out["pairs"].append(row)
    tot = {k: float(np.mean([r[k] for r in out["pairs"]])) for k in ("dist_rms", "angle_mean_deg", "size_rms", "share_level", "share_commuting",
                                                                    "share_rotating", "share_rotating_eff", "angle_m_mean_deg", "size_m_rms", "chart_ratio")}
    # shares pooled over the pairs (weights = squared lengths)
    d2 = np.array([r["dist_rms"] ** 2 for r in out["pairs"]])
    for key in ("share_level", "share_commuting", "share_rotating", "share_rotating_eff", "share_s_commuting", "share_s_rotating",
                "share_s_commuting_m", "share_s_rotating_m", "share_rotating_eff_m"):
        tot[key + "_pooled"] = float((np.array([r[key] for r in out["pairs"]]) * d2).sum() / d2.sum())
    out["mean_over_pairs"] = tot
    return out


def analyse(name: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    s = standard_series(name)
    x, t_len, n, k_day = s.cov, len(s), len(s.roots), s.per_day
    tick = "tick_" in name
    mean = airm.frechet_mean(x)
    ir = airm.invsqrtm(mean)
    out = {"name": name, "n": n, "matrices": t_len, "per_day": k_day, "days": int(len(s.dates)), "first": str(s.dates[0]), "last": str(s.dates[-1]),
           "window": s.window, "shrink": s.shrink}
    halves = None
    if not tick:
        base = name.split("_")[-1]
        cfg = CONFIGS[base]
        panel = panel_for(name)
        p = panel.select(cfg["roots"]) if cfg["roots"] is not None else panel
        wr = dg.window_returns(p.ret, s.window).reshape(t_len, s.window, n)
        a, b = dg.split_half(wr, "oddeven", None, s.shrink)
        ok = dg.spd_mask(a) & dg.spd_mask(b)
        halves = (a, b, ok)
        out["half_windows_dropped"] = int((~ok).sum())

    # reference: a displacement in a direction drawn uniformly, at the Frechet mean (and at raw matrices as base points)
    grid = np.concatenate([[0.05, 0.1, 0.2, 0.35], np.arange(0.5, 8.01, 0.5)])
    gen = dg.generic_rotation_curve(mean, grid, 300, rng)
    gen_shape = dg.generic_rotation_curve(mean, grid, 300, rng, shape_only=True)
    lg = np.log(np.linalg.eigvalsh(mean))
    out["generic"] = {"dist": grid, "angle_deg": gen["angle"] * DEG, "size_rms": gen["size_rms"], "angle_shape_only_deg": gen_shape["angle"] * DEG,
                      "spectral_share_rotating": gen["share_rotating"], "spectral_share_commuting": gen["share_commuting"],
                      "share_rotating_eff": dg.generic_rotating_eff_share(mean), "share_rotating": (n - 1) / (n + 1),
                      "share_commuting": (n - 1) / (n * (n + 1) / 2), "share_level": 1 / (n * (n + 1) / 2),
                      "log_eigenvalue_range_of_mean": float(lg[-1] - lg[0]),
                      "share_rotating_eff_at_raw_matrices": float(np.mean([dg.generic_rotating_eff_share(x[q]) for q in rng.choice(t_len, 100)]))}
    gu, gv = dg.goe(n, 2000, rng), dg.goe(n, 2000, rng)
    out["generic"]["commutator_sq_over_edges"] = float(dg.commutator_sq(gu, gv).mean() / ((gu * gu).sum((-1, -2)) * (gv * gv).sum((-1, -2))).mean())
    gen_angle = lambda d: float(np.interp(d, grid, gen["angle"] * DEG))
    gen_size = lambda d: float(np.interp(d, grid, gen["size_rms"]))

    levels = {0: {"length": 1, "stride": 1, "label": "raw"}}
    for m in SMOOTH_DAYS:
        length = m * k_day
        if length == 1 or t_len - length < MIN_PAIRS + length:
            continue
        stride = max(1, 2 ** int(np.floor(np.log2(length / 4)))) if length >= 4 else 1
        levels[m] = {"length": length, "stride": stride, "label": f"{m}-day means"}
    out["levels"], out["holonomy"], out["chart"] = {}, {}, {}
    chart_scatter = {}
    for m, lv in levels.items():
        length, stride = lv["length"], lv["stride"]
        starts, pts = dg.local_means(x, length, stride)
        hv = None
        if halves is not None:
            if m == 0:
                hv = halves
            else:
                _, h1 = dg.local_means(halves[0], length, stride, halves[2])
                _, h2 = dg.local_means(halves[1], length, stride, halves[2])
                cnt = np.lib.stride_tricks.sliding_window_view(halves[2], length)[::stride].sum(1)
                hv = (h1, h2, cnt >= max(1, length // 2))
        res = {"length_windows": length, "stride": stride, "points": int(len(pts)), "by_separation": {}}
        hol, chart = {}, {}
        chart_scatter[m] = []
        for k in separations(t_len):
            if k < length or k % stride:
                continue
            step = k // stride
            i = np.arange(len(pts) - step)
            if len(i) < MIN_PAIRS:
                continue
            r = pair_block(pts, i, i + step, ir, hv, rng)
            r["generic_angle_deg"], r["generic_size_rms"] = gen_angle(r["dist_mean"]), gen_size(r["dist_rms"])
            r["angle_over_generic"], r["size_over_generic"] = r["angle_mean_deg"] / r["generic_angle_deg"], r["size_rms"] / r["generic_size_rms"]
            if "signal_dist_rms" in r and r["signal_dist_rms"] > 0:
                r["signal_generic_angle_deg"] = gen_angle(r["signal_dist_rms"])
                r["signal_generic_size_rms"] = gen_size(r["signal_dist_rms"])
                r["signal_size_over_generic"] = r["signal_size_rms"] / r["signal_generic_size_rms"]
            res["by_separation"][k] = r
            i3 = np.arange(len(pts) - 2 * step)
            if len(i3) >= MIN_PAIRS:
                hol[k] = holonomy_block(pts, i3, step, hv)
            c, sc = chart_block(pts, i, i + step, mean, rng)
            chart[k] = c
            chart_scatter[m].append(sc)
        if res["by_separation"]:
            out["levels"][m], out["holonomy"][m], out["chart"][m] = res, hol, chart

    # part C: what the chart defect follows, over all pairs of smoothed points kept for the scatter
    out["chart_relations"] = {}
    for label, ms_ in (("smoothed (all block lengths)", [m for m in chart_scatter if m > 0]), ("raw", [0]),
                       ("means of 5 days and more", [m for m in chart_scatter if m >= 5])):
        parts = [sc for m in ms_ for sc in chart_scatter.get(m, [])]
        if not parts:
            continue
        cat = {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}
        rel = {"pairs": int(len(cat["d"])), "ratio_min": float(np.sqrt(1 - cat["rel_defect"].max())), "ratio_median": float(np.sqrt(1 - np.median(cat["rel_defect"]))),
               "spearman_defect_distance": float(spearmanr(cat["rel_defect"], cat["d"])[0]),
               "spearman_defect_rotating": float(spearmanr(cat["rel_defect"], cat["rotating"])[0]),
               "spearman_defect_gap2": float(spearmanr(cat["rel_defect"], cat["gap2"])[0]),
               "spearman_defect_predicted": float(spearmanr(cat["rel_defect"], cat["predicted"])[0]),
               "sum_defect_over_predicted": float(cat["rel_defect"].sum() / cat["predicted"].sum())}
        # mean relative defect by tercile of the distance (rows) and of the rotating share (columns)
        td = np.searchsorted(np.quantile(cat["d"], [1 / 3, 2 / 3]), cat["d"])
        tr = np.searchsorted(np.quantile(cat["rotating"], [1 / 3, 2 / 3]), cat["rotating"])
        rel["defect_by_distance_and_rotating_tercile"] = [[float(cat["rel_defect"][(td == a_) & (tr == b_)].mean()) if ((td == a_) & (tr == b_)).any()
                                                           else float("nan") for b_ in range(3)] for a_ in range(3)]
        # rank regression of the defect on both
        rk = lambda v: (np.argsort(np.argsort(v)) / (len(v) - 1) - 0.5)
        zmat = np.column_stack([rk(cat["d"]), rk(cat["rotating"]), rk(cat["gap2"])])
        coef = np.linalg.lstsq(zmat, rk(cat["rel_defect"]), rcond=None)[0]
        rel["rank_regression_on_distance_rotating_gap2"] = coef
        out["chart_relations"][label] = rel
    out["chart_scatter"] = {m: {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]} for m, parts in chart_scatter.items() if parts}

    # slot means against the common mean
    if k_day > 1:
        an = dg.frechet_anova(x, s.slot, mean)
        sm = an["means"]
        mm = np.broadcast_to(mean, sm.shape)
        fwd = measure(sm, mm, ir)
        p = dg.displacement_parts(mm, sm)
        sp = dg.spectral_parts(mm, sm)
        out["slots"] = {"share_s_commuting": sp["commuting"] / sp["d2"], "share_s_rotating": sp["rotating"] / sp["d2"],
                        "dist": np.sqrt(fwd["d2"]), "angle_deg": fwd["angle"] * DEG, "size": np.sqrt(fwd["size2"]),
                        "share_level": p["level"] / p["d2"], "share_commuting": p["commuting"] / p["d2"], "share_rotating": p["rotating"] / p["d2"],
                        "share_rotating_eff": p["rotating_eff"] / p["d2"],
                        "generic_angle_deg": [gen_angle(d) for d in np.sqrt(fwd["d2"])], "generic_size": [gen_size(d) for d in np.sqrt(fwd["d2"])]}

    # period means
    out["periods"] = {}
    for kind in ("epoch", "year", "halfyear"):
        if kind == "epoch" and not (name.startswith("v2_") or name.startswith("tick_")):
            continue
        pb = period_block(x, s.day, s.dates, kind, ir, halves, rng, mean)
        if pb is not None:
            for row in pb["pairs"]:
                row["generic_angle_deg"], row["generic_size_rms"] = gen_angle(row["dist_rms"]), gen_size(row["dist_rms"])
            out["periods"][kind] = pb
    return out


# ------------------------------------------------------------------ report and figures

LEVEL_COLORS = {0: "#4c78a8", 1: "#f2cf5b", 2: "#f5a742", 5: "#ee7b30", 10: "#dd4f2a", 20: "#b8232a", 60: "#6f0f2c"}


def _legend_below(fig, axes, ncol: int, bottom: float) -> None:
    handles, labels = [], []
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    leg = fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=8.5, frameon=False, markerscale=1.3)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout(rect=(0, bottom, 1, 1))


def _pool(parts: list[dict], keys: tuple, limit: int, seed: int = 0) -> dict:
    cat = {k: np.concatenate([np.asarray(p_[k], float) for p_ in parts]) for k in keys}
    n_all = len(cat[keys[0]])
    if n_all > limit:
        sub = np.random.default_rng(seed).choice(n_all, limit, replace=False)
        cat = {k: v[sub] for k, v in cat.items()}
    return cat


def figure_rotation(results: dict, families: list[str], path, frame: str = "") -> None:
    """Largest rotation angle of Q against the distance between the two base points. Points: single pairs (raw in
    blue, pairs of local Frechet means in orange). Lines: the mean over the pairs at one separation, one line per
    block length. Black: a displacement of the same length in a direction drawn uniformly at the Frechet mean."""
    fig, axes = plt.subplots(len(families), 4, figsize=(16, 4.3 * len(families)), squeeze=False)
    key = "angle_deg" if frame == "" else "angle_m_deg"
    mk = "angle_mean_deg" if frame == "" else "angle_m_mean_deg"
    for r_, fam in enumerate(families):
        for c_, base in enumerate(STANDARD):
            ax = axes[r_, c_]
            res = results.get(full_name(base, fam))
            if res is None:
                ax.set_axis_off()
                continue
            raw = res["levels"][0]["by_separation"]
            sc = _pool([r["scatter"] for r in raw.values()], ("d", key), 1500)
            ax.plot(sc["d"], sc[key], ".", ms=2, alpha=0.22, color="#6baed6", zorder=1, label="raw pairs (single pairs)")
            smooth = [r["scatter"] for m, lv in res["levels"].items() if m > 0 for r in lv["by_separation"].values()]
            if smooth:
                sc = _pool(smooth, ("d", key), 1500)
                ax.plot(sc["d"], sc[key], ".", ms=2, alpha=0.25, color="#fd8d3c", zorder=1, label="pairs of local Frechet means (single pairs)")
            for m, lv in res["levels"].items():
                seps = lv["by_separation"]
                ax.plot([r["dist_mean"] for r in seps.values()], [r[mk] for r in seps.values()], "-o", ms=3.5, lw=1.3, color=LEVEL_COLORS[m], mec="k",
                        mew=0.3, zorder=4, label="raw pairs, mean at each separation" if m == 0 else f"means of {m} day{'s' if m > 1 else ''}, mean at each separation")
            if frame == "":
                if "signal_dist_rms" in next(iter(raw.values())):
                    ax.plot([r["signal_dist_rms"] for r in raw.values()], [r["signal_angle_deg"] for r in raw.values()], "--s", ms=3.5, lw=1.2,
                            color="#08306b", zorder=5, label="raw pairs with the noise removed (split halves, in quadrature)")
                    r1 = raw[min(raw)]
                    ax.plot([r1["noise_dist_rms"]], [r1["noise_angle_mean_deg"]], "x", ms=9, mew=2.2, color="k", zorder=6,
                            label="the two half-sample matrices of one window (noise only)")
                for kind, marker, size in (("epoch", "*", 11), ("year", "D", 6), ("halfyear", "P", 6)):
                    pb = res["periods"].get(kind)
                    if pb:
                        ax.plot([r["dist_rms"] for r in pb["pairs"]], [r["angle_mean_deg"] for r in pb["pairs"]], marker, ms=size, color="#31a354", mec="k",
                                mew=0.4, ls="", zorder=7, label={"epoch": "epoch means", "year": "12-month means", "halfyear": "6-month means"}[kind])
                if "slots" in res:
                    ax.plot(res["slots"]["dist"], res["slots"]["angle_deg"], "^", ms=6, color="#9467bd", mec="k", mew=0.4, ls="", zorder=7,
                            label="slot means against the common mean")
                g = res["generic"]
                gd, ga = np.asarray(g["dist"]), np.asarray(g["angle_deg"])
                ax.plot(gd, ga, color="k", lw=1.8, zorder=3, label="direction drawn uniformly (exact rotation)")
                ax.plot(gd, ga[0] / gd[0] * gd, color="k", lw=0.9, ls="--", zorder=3, label="direction drawn uniformly (curvature formula, first order)")
            ax.axhline(0, color="k", lw=1.4, ls=":", zorder=3, label="directions that commute with the base point")
            xmax = 1.1 * max(r["dist_mean"] for lv in res["levels"].values() for r in lv["by_separation"].values())
            if frame == "":
                xmax = max(xmax, 1.05 * raw[min(raw)].get("noise_dist_rms", 0))
                ax.set_ylim(-1.5, 1.15 * max(float(np.interp(xmax, res["generic"]["dist"], res["generic"]["angle_deg"])),
                                              raw[min(raw)].get("noise_angle_mean_deg", 0)))
            else:
                ax.set_ylim(-0.5, 1.6 * max(r[mk] for r in raw.values()))
            ax.set_xlim(0, xmax)
            ax.set_title(f"{full_name(base, fam)}: {res['n']} assets, {res['days']} days, windows of {res['window']} min", fontsize=10)
            if r_ == len(families) - 1:
                ax.set_xlabel("affine-invariant distance between the two base points")
            if c_ == 0:
                ax.set_ylabel("largest rotation angle of Q (degrees)" if frame == "" else "largest angle of Q in the frame\nwhitened at the common mean (degrees)")
    _legend_below(fig, axes, 4, 0.06 + 0.10 / len(families))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _binned_median(ax, x, y, color, bins: int = 8) -> None:
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    xs = [np.median(x[which == b]) for b in range(bins) if (which == b).sum() >= 5]
    ys = [np.median(y[which == b]) for b in range(bins) if (which == b).sum() >= 5]
    ax.plot(xs, ys, "-o", ms=3.5, lw=1.5, color=color, mec="k", mew=0.3, zorder=5)


def figure_chart(results: dict, families: list[str], path) -> None:
    """Part C. How far the distance in the flat chart at the common Frechet mean falls short of the affine-invariant
    distance, against the distance (first row of each family) and against the rotating share of the displacement in
    the eigenbasis of the midpoint (second row). Lines: medians in eight bins of equal count."""
    fig, axes = plt.subplots(2 * len(families), 4, figsize=(16, 6.4 * len(families)), squeeze=False)
    short = lambda sc: 100 * (1 - np.sqrt(1 - np.asarray(sc["rel_defect"], float)))
    for r_, fam in enumerate(families):
        for c_, base in enumerate(STANDARD):
            res = results.get(full_name(base, fam))
            ax0, ax1 = axes[2 * r_, c_], axes[2 * r_ + 1, c_]
            if res is None:
                ax0.set_axis_off()
                ax1.set_axis_off()
                continue
            groups = [("raw pairs", "#6baed6", "#08519c", [0]), ("pairs of local Frechet means (1 to 60 days)", "#fd8d3c", "#a63603", [m for m in res["chart_scatter"] if m > 0])]
            for label, col, dark, ms_ in groups:
                parts = [res["chart_scatter"][m] for m in ms_ if m in res["chart_scatter"]]
                if not parts:
                    continue
                full = _pool(parts, ("d", "rel_defect", "rotating"), 10 ** 9)
                sc = _pool(parts, ("d", "rel_defect", "rotating"), 2500)
                for ax, xk, scale in ((ax0, "d", 1.0), (ax1, "rotating", 100.0)):
                    ax.plot(scale * sc[xk], np.maximum(short(sc), 1e-3), ".", ms=2, alpha=0.25, color=col, label=label)
                    _binned_median(ax, scale * full[xk], short(full), dark)
            rel = res["chart_relations"].get("smoothed (all block lengths)")
            if rel:
                ax0.text(0.97, 0.05, f"local means: rank correlation {rel['spearman_defect_distance']:+.2f}", transform=ax0.transAxes, ha="right", fontsize=8)
                ax1.text(0.97, 0.05, f"local means: rank correlation {rel['spearman_defect_rotating']:+.2f}", transform=ax1.transAxes, ha="right", fontsize=8)
            ax0.set_title(f"{full_name(base, fam)}", fontsize=10)
            ax0.set_xlabel("affine-invariant distance between the two points")
            ax1.set_xlabel("rotating share of the displacement (%)")
            for ax in (ax0, ax1):
                ax.set_yscale("log")
                ax.set_ylim(1e-2, 20)
                ax.set_yticks([0.01, 0.1, 1, 10])
                ax.set_yticklabels(["0.01", "0.1", "1", "10"])
            if c_ == 0:
                ax0.set_ylabel("chart distance short of the\naffine-invariant distance (%)")
                ax1.set_ylabel("chart distance short of the\naffine-invariant distance (%)")
    _legend_below(fig, axes, 2, 0.05)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_holonomy(results: dict, families: list[str], path) -> None:
    fig, axes = plt.subplots(len(families), 4, figsize=(15, 3.5 * len(families)), squeeze=False)
    for r_, fam in enumerate(families):
        for c_, base in enumerate(STANDARD):
            ax = axes[r_, c_]
            res = results.get(full_name(base, fam))
            if res is None:
                ax.set_axis_off()
                continue
            for m, hol in res["holonomy"].items():
                if not hol:
                    continue
                col = LEVEL_COLORS[m]
                ax.plot([h["predicted_angle_mean_deg"] for h in hol.values()], [h["angle_mean_deg"] for h in hol.values()], "o", ms=4, color=col, mec="k", mew=0.3,
                        label="raw triangles" if m == 0 else f"means of {m} day{'s' if m > 1 else ''}")
            lim = [0.02, 60]
            ax.plot(lim, lim, color="k", lw=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{full_name(base, fam)}", fontsize=9)
            ax.set_xlabel("small-triangle value from the\ncommutator of the edges (degrees)")
            if c_ == 0:
                ax.set_ylabel("largest angle of the holonomy\nof the triangle (degrees)")
    _legend_below(fig, axes, 7, 0.07)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(rep: Report, results: dict) -> None:
    f1 = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.1f}"
    f2 = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.2f}"
    f3 = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.3f}"
    pc = lambda v: "-" if v is None or not np.isfinite(v) else f"{100 * v:.0f}%"
    for name, res in results.items():
        g = res["generic"]
        rep(f"\n== {name}: n={res['n']}, {res['matrices']} matrices, {res['days']} days {res['first']} to {res['last']} ==")
        rep(f"direction drawn uniformly at the Frechet mean: level {pc(g['share_level'])}, commuting {pc(g['share_commuting'])}, rotating {pc(g['share_rotating'])} "
            f"of the squared length, of which {pc(g['share_rotating_eff'])} of the total turns the frame (log-eigenvalue range of the mean "
            f"{g['log_eigenvalue_range_of_mean']:.1f}; at raw matrices as base points {pc(g['share_rotating_eff_at_raw_matrices'])}). "
            f"Its largest angle at distance 1, 2, 4: " + ", ".join(f"{np.interp(d, g['dist'], g['angle_deg']):.1f}" for d in (1, 2, 4)) + " degrees; "
            f"its rotating share by spectra (dg.spectral_parts) at distance 1, 2, 4: "
            + ", ".join(pc(float(np.interp(d, g['dist'], g['spectral_share_rotating']))) for d in (1, 2, 4)))
        rows = []
        for m, lv in res["levels"].items():
            for k, r in lv["by_separation"].items():
                rows.append(["raw" if m == 0 else f"{m}d mean", str(k), f"{k / res['per_day']:g}", str(r["pairs"]), f2(r["dist_mean"]), f1(r["angle_mean_deg"]),
                             f3(r["size_rms"]), f1(r["generic_angle_deg"]), f2(r["angle_over_generic"]), f2(r["size_over_generic"]),
                             pc(r["share_level"]), pc(r["share_s_commuting"]), pc(r["share_s_rotating"]), pc(r["share_rotating"]), pc(r["share_rotating_eff"]),
                             f1(r.get("noise_angle_mean_deg")), f3(r.get("noise_size_rms")), f2(r.get("signal_dist_rms")), f1(r.get("signal_angle_deg")),
                             f3(r.get("signal_size_rms")), f3(r.get("reproducible_size_rms")), f2(r.get("signal_size_over_generic")),
                             pc(r.get("signal_share_level")), pc(r.get("signal_share_s_commuting")), pc(r.get("signal_share_s_rotating")),
                             pc(r.get("signal_share_rotating_eff")),
                             f1(r["angle_m_mean_deg"]), f3(r["size_m_rms"])])
        rep.table(["points", "sep (windows)", "(days)", "pairs", "distance", "angle deg", "size", "generic angle", "angle/generic", "size/generic",
                   "level", "commuting", "rotating", "off-diagonal at base", "frame-turning", "noise angle", "noise size", "signal distance", "signal angle",
                   "signal size", "reproducible size", "signal size/generic", "signal: level", "commuting", "rotating", "frame-turning", "angle (mean frame)",
                   "size (mean frame)"], rows)
        rep("  (level, commuting, rotating: dg.spectral_parts, shares of the mean squared distance; off-diagonal at base and frame-turning: "
            "dg.displacement_parts in the eigenbasis of the first point; signal = cross-window halves minus same-window halves)")
        rep(f"holonomy of triangles (three points one separation apart); ||[u,v]||^2/(|u|^2|v|^2) for two directions drawn uniformly: "
            f"{g['commutator_sq_over_edges']:.3f}")
        rows = []
        for m, hol in res["holonomy"].items():
            for k, h in hol.items():
                rows.append(["raw" if m == 0 else f"{m}d mean", str(k), str(h["triangles"]), f2(h["edge_rms"]), f2(h["angle_mean_deg"]), f2(h["predicted_angle_mean_deg"]),
                             f2(h["size_over_predicted"]), f2(h["corr_size_predicted"]), f3(h["commutator_sq_over_edges"]),
                             f2(h.get("generator_cosine_between_halves")), f3(h.get("reproducible_size_rms")), f3(h["size_rms"])])
        rep.table(["points", "sep (windows)", "triangles", "edge length", "angle deg", "small-triangle value", "size / predicted", "corr", "||[u,v]||^2/(|u|^2|v|^2)",
                   "cosine between halves", "reproducible size", "size"], rows)
        rep("flat chart at the common Frechet mean against the affine-invariant distance:")
        rows = []
        for m, ch in res["chart"].items():
            for k, c in ch.items():
                rows.append(["raw" if m == 0 else f"{m}d mean", str(k), str(c["pairs"]), f2(c["dist_mean"]), f"{c['ratio_median']:.4f}", f"{c['ratio_q05']:.4f}",
                             f"{c['ratio_min']:.4f}", f"{100 * c['rel_defect_mean']:.2f}%", f"{100 * c['predicted_mean']:.2f}%", pc(c["rotating_mean"]),
                             pc(c["level_mean"]), f2(c["gap2_mean"])])
        rep.table(["points", "sep (windows)", "pairs", "distance", "chart/AIRM median", "5%", "min", "d2 lost", "second-order value", "rotating share",
                   "level share", "mean squared gap"], rows)
        for label, rel in res["chart_relations"].items():
            rep(f"  {label} ({rel['pairs']} pairs): chart/AIRM at least {rel['ratio_min']:.4f} (median {rel['ratio_median']:.4f}); rank correlation of the relative "
                f"defect with the distance {rel['spearman_defect_distance']:+.2f}, with the rotating share {rel['spearman_defect_rotating']:+.2f}, with the squared "
                f"eigenvalue gap of the midpoint {rel['spearman_defect_gap2']:+.2f}, with the second-order value {rel['spearman_defect_predicted']:+.2f}; "
                f"rank regression on (distance, rotating share, gap) {np.round(rel['rank_regression_on_distance_rotating_gap2'], 2).tolist()}; "
                f"mean defect by tercile of distance (rows) x rotating share (columns), in %: "
                + " | ".join(" ".join(f"{100 * v:.3f}" for v in row) for row in rel["defect_by_distance_and_rotating_tercile"]))
        if "slots" in res:
            sl = res["slots"]
            rep("slot means against the common mean: distance " + " ".join(f2(v) for v in sl["dist"]) + "; angle (deg) " + " ".join(f1(v) for v in sl["angle_deg"])
                + "; size " + " ".join(f3(v) for v in sl["size"]) + "; generic angle at that distance " + " ".join(f1(v) for v in sl["generic_angle_deg"])
                + "; level share " + " ".join(pc(v) for v in sl["share_level"]) + "; commuting " + " ".join(pc(v) for v in sl["share_s_commuting"])
                + "; rotating " + " ".join(pc(v) for v in sl["share_s_rotating"]) + "; frame-turning " + " ".join(pc(v) for v in sl["share_rotating_eff"]))
        for kind, pb in res["periods"].items():
            rep(f"{kind} means ({len(pb['periods'])} periods: " + "; ".join(f"{p_} [{d_} days]" for p_, d_ in zip(pb["periods"], pb["days"])) + "):")
            rows = [[r["a"][:10] + ".." + r["a"][-10:], r["b"][:10] + ".." + r["b"][-10:], "yes" if r["adjacent"] else "", f2(r["dist_rms"]), f1(r["angle_mean_deg"]),
                     f3(r["size_rms"]), f1(r["generic_angle_deg"]), f2(r["angle_mean_deg"] / r["generic_angle_deg"]), pc(r["share_level"]), pc(r["share_s_commuting"]),
                     pc(r["share_s_rotating"]), pc(r["share_rotating_eff"]), pc(r["share_rotating"]), pc(r["share_rotating_reverse"]), f1(r.get("noise_angle_mean_deg")),
                     f2(r.get("noise_dist_rms")), f1(r["angle_m_mean_deg"]), f"{r['chart_ratio']:.4f}", pc(r["chart_rotating"])] for r in pb["pairs"]]
            rep.table(["from", "to", "adjacent", "distance", "angle deg", "size", "generic angle", "angle/generic", "level", "commuting", "rotating", "frame-turning",
                       "off-diagonal at first", "at second", "noise angle", "noise distance", "angle (mean frame)", "chart/AIRM", "rotating (chart)"], rows)
            t = pb["mean_over_pairs"]
            rep(f"  pooled over pairs: level {pc(t['share_level_pooled'])}, commuting {pc(t['share_s_commuting_pooled'])}, rotating {pc(t['share_s_rotating_pooled'])} "
                f"(frame-turning {100 * t['share_rotating_eff_pooled']:.1f}%, against {100 * res['generic']['share_rotating_eff']:.1f}% for a direction drawn uniformly); "
                f"in the frame whitened at the common mean: commuting {pc(t['share_s_commuting_m_pooled'])}, rotating {pc(t['share_s_rotating_m_pooled'])}, "
                f"frame-turning {100 * t['share_rotating_eff_m_pooled']:.2f}%; mean distance {t['dist_rms']:.2f}, mean angle {t['angle_mean_deg']:.1f} degrees")


def split_points(results: dict) -> tuple[dict, dict]:
    """(numbers without the single-pair subsamples, the subsamples rounded to four significant digits)."""
    rnd = lambda v, cap=100: [float(f"{x:.4g}") for x in np.asarray(v, float)[:: max(1, int(np.ceil(len(v) / cap)))]]
    slim, points = {}, {}
    for name, res in results.items():
        r = {k: v for k, v in res.items() if k != "chart_scatter"}
        pts = {"pairs": {}, "chart": {m: {k: rnd(v, 2500) for k, v in sc.items()} for m, sc in res["chart_scatter"].items()}}
        r["levels"] = {}
        for m, lv in res["levels"].items():
            r["levels"][m] = {**lv, "by_separation": {k: {a_: b_ for a_, b_ in row.items() if a_ != "scatter"} for k, row in lv["by_separation"].items()}}
            pts["pairs"][m] = {k: {a_: rnd(b_) for a_, b_ in row["scatter"].items()} for k, row in lv["by_separation"].items()}
        slim[name], points[name] = r, pts
    return slim, points


def load_results(folder) -> dict:
    """Results as analyse() returns them, from numbers.json (and scatter_points.json) in the folder."""
    import json
    ints = lambda d: {int(k): v for k, v in d.items()}
    results = json.loads((folder / "numbers.json").read_text())
    pfile = folder / "scatter_points.json"
    points = json.loads(pfile.read_text()) if pfile.exists() else None
    for name, res in results.items():
        for key in ("levels", "holonomy", "chart"):
            res[key] = ints(res[key])
        for m in res["levels"]:
            res["levels"][m]["by_separation"] = ints(res["levels"][m]["by_separation"])
            res["holonomy"][m], res["chart"][m] = ints(res["holonomy"][m]), ints(res["chart"][m])
            if points is not None:
                for k, row in res["levels"][m]["by_separation"].items():
                    row["scatter"] = points[name]["pairs"][str(m)][str(k)]
        res["chart_scatter"] = ints(res["chart_scatter"] if points is None else points[name]["chart"])
        for g_key in ("dist", "angle_deg", "size_rms", "spectral_share_rotating", "spectral_share_commuting", "angle_shape_only_deg"):
            res["generic"][g_key] = np.asarray(res["generic"][g_key])
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="v2,hold,all,tick")
    ap.add_argument("--configs", default=",".join(STANDARD))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--figures-only", action="store_true", help="report and figures from the numbers already in the folder")
    args = ap.parse_args()
    families = args.families.split(",")
    names = [full_name(base, fam) for fam in families for base in args.configs.split(",")]
    folder = OUT / ("g08_transport_scale" + args.tag)
    folder.mkdir(parents=True, exist_ok=True)
    rep = Report(folder)
    rep(f"g08 the rotation of parallel transport against scale; seed {SEED + 8} + position in the list; series: {', '.join(names)}")
    if args.figures_only:
        results = load_results(folder)
    else:
        res = Parallel(n_jobs=min(args.jobs, len(names)))(delayed(analyse)(name, SEED + 8 + q) for q, name in enumerate(names))
        results = dict(zip(names, res))
    report(rep, results)
    slim, points = split_points(results)
    dump(folder / "numbers.json", slim)
    dump(folder / "scatter_points.json", points)
    rep.save()
    bar = [f for f in families if f in ("v2", "hold")]
    if bar:
        figure_rotation(results, bar, folder / "fig_rotation_vs_distance.png")
        figure_rotation(results, bar, folder / "fig_rotation_vs_distance_mean_frame.png", frame="m")
        figure_chart(results, bar, folder / "fig_chart_vs_rotating_share.png")
        figure_holonomy(results, bar, folder / "fig_holonomy_smoothed.png")
    rest = [f for f in families if f not in ("v2", "hold")]
    if rest:
        figure_rotation(results, rest, folder / "fig_rotation_vs_distance_other.png")
        figure_chart(results, rest, folder / "fig_chart_vs_rotating_share_other.png")


if __name__ == "__main__":
    main()
