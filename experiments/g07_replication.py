"""Replication of the first-round diagnostics on the rebuilt panel, the tick-based series and the holdout period.

Nothing is measured here that the first round did not define: g01-g06 are rerun unchanged on other data
(G_FAMILY=v2 | hold | tick | hold_tick, see g00_common) and this script puts their numbers side by side, one table
per quantity: development (the first-round panel), v2 (the rebuilt panel, same period), holdout (2022-11 to
2024-10), and the tick-based series on the days of each. Four quantities that do not need bar returns are computed
here for the tick series with the functions of the first round (level share of a step, geometric against
arithmetic mean, time of day, the three distances).

The rule for "falls in the predicted range" was fixed before any holdout number was read (the prediction of
results/CONFIRMATION_PLAN.md, question 6, is "the same ranges as on development"):
  in interval   the holdout value lies inside the development 95% bootstrap interval (where the first round has one);
  in range      the holdout value lies inside the span of the four development values (daily, half, w70, six35).

    OMP_NUM_THREADS=1 python -m experiments.g07_replication
writes results/g_geometry/g07_replication/{TABLES.md, numbers.json}
"""
from __future__ import annotations

import json

import numpy as np

from experiments import g05_sampling as g05
from experiments.g00_common import FAMILIES, OUT, STANDARD, dump, pair_sets
from experiments.g01b_noise_bias import level_shape
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import standard_series

BAR = ["", "v2", "hold"]
TICKS = ["tick", "hold_tick"]
TITLE = {"": "development", "v2": "v2", "hold": "holdout", "tick": "tick (v2 days)", "hold_tick": "tick (holdout days)"}
NAN = float("nan")
SEED = 20261128


def load(exp: str, fam: str) -> dict | None:
    p = OUT / (exp if fam == "" else f"{exp}__{fam}") / "numbers.json"
    return json.loads(p.read_text()) if p.exists() else None


def get(d, *path, default=NAN):
    for key in path:
        if d is None:
            return default
        if isinstance(d, list):
            d = d[key] if isinstance(key, int) and key < len(d) else None
        else:
            d = d.get(key)
    return default if d is None else d


def num(x, fmt="{:.3f}") -> str:
    if isinstance(x, dict):
        if not np.isfinite(get(x, "value")):
            return "-"
        return f"{fmt.format(x['value'])} [{fmt.format(x['lo'])}, {fmt.format(x['hi'])}]"
    if isinstance(x, str):
        return x
    return "-" if x is None or not np.isfinite(x) else fmt.format(x)


def val(x) -> float:
    return float(get(x, "value")) if isinstance(x, dict) else (NAN if x is None or isinstance(x, str) else float(x))


def tick_extras(fam: str) -> dict:
    """Quantities of g02, g01b and g05 that need the matrices only, with the functions those experiments use."""
    out = {}
    rng = np.random.default_rng(SEED)
    for name in STANDARD:
        try:
            s = standard_series(FAMILIES[fam] + name)
        except FileNotFoundError:
            continue
        x, n = s.cov, len(s.roots)
        i, j = pair_sets(s, rng)["consecutive"]
        parts = dg.d2_parts(x[i], x[j])
        q = {"matrices": len(x), "days": int(len(np.unique(s.day))), "first_day": str(s.dates[0])[:10], "last_day": str(s.dates[-1])[:10],
             "observed_level_share": float(parts["level"].mean() / parts["airm"].mean()), "consecutive_d2": float(parts["airm"].mean())}
        lev, shp = level_shape(airm.frechet_mean(x), x.mean(0))
        q["frechet_vs_arithmetic_all"] = lev
        gaps = [level_shape(airm.frechet_mean(x[b * 20:(b + 1) * 20]), x[b * 20:(b + 1) * 20].mean(0))[0] for b in range(len(x) // 20)]
        q["frechet_vs_arithmetic_blocks_of_20"] = float(np.mean(gaps))
        if s.per_day > 1:
            an = dg.frechet_anova(x, s.slot)
            lvl = np.array([(dg.logdet(mm) - dg.logdet(an["mean"])) / n for mm in an["means"]])
            q["time_of_day_explained"] = an["explained"]
            q["time_of_day_level_share"] = float((an["counts"] * n * lvl ** 2).sum() / an["counts"].sum() / an["between"])
        q.update(g05.distance_correlations(x, rng))
        out[name] = q
    return out


def grid_row(d: dict | None, name: str) -> dict:
    """The row of g05's distance grid that is the standard configuration."""
    want = {"daily": ("18 assets", 280, 0.0), "half": ("18 assets", 140, 0.0), "w70": ("18 assets", 70, 0.05), "six35": ("six assets", 35, 0.05)}[name]
    for row in get(d, "distance_grid", default=[]):
        if (row["panel"], row["window"], row["shrink"]) == want and row["return_min"] == 1:
            return row
    return {}


def collect() -> tuple[dict, dict]:
    """quantity -> config -> family -> value (float or {value, lo, hi})."""
    src = {exp: {fam: load(exp, fam) for fam in BAR + TICKS} for exp in
           ("g01_noise_floor", "g01b_noise_bias", "g02_volume_shape", "g03_curvature", "g04_tangent_pca", "g05_sampling", "g06_dynamics")}
    extras = {fam: tick_extras(fam) for fam in TICKS}
    q: dict[str, dict] = {}

    def put(key, name, fam, value):
        q.setdefault(key, {}).setdefault(name, {})[fam] = value

    for name in STANDARD:
        steps = "steps" if name == "daily" else "steps_slot_means_removed"
        for fam in BAR + TICKS:
            g1, g1b, g2 = src["g01_noise_floor"][fam], src["g01b_noise_bias"][fam], src["g02_volume_shape"][fam]
            g3, g4, g5, g6 = src["g03_curvature"][fam], src["g04_tangent_pca"][fam], src["g05_sampling"][fam], src["g06_dynamics"][fam]
            ex = get(extras, fam, name, default={}) if fam in TICKS else {}
            put("noise share of a consecutive squared distance", name, fam, get(g1, "standard", name, "split_half", "oddeven", "pairs", "consecutive", "share_additive"))
            dec = get(g6, "standard", name, "decomposition", default={})
            rho = get(g6, "standard", name, steps, "path_transport", 0)
            put("persistent share of a squared step (1 + 2 rho(1))", name, fam, get(dec, "persistent_share") if np.isfinite(val(get(dec, "persistent_share"))) else 1 + 2 * rho)
            put("persistent share, noise autocorrelation from the pure-noise reference", name, fam, get(g6, "standard", name, "persistent_share_against_noise_reference"))
            put("noise share of a squared step (g06)", name, fam, get(dec, "noise_share"))
            put("transient share of a squared step", name, fam, get(dec, "transient_share"))
            put("lag-1 autocorrelation of steps", name, fam, get(dec, "rho1") if np.isfinite(val(get(dec, "rho1"))) else rho)
            put("MA(1) coefficient of steps", name, fam, get(g6, "standard", name, steps, "ma1", "theta"))
            for chart, label in (("Frechet mean", "Frechet mean"), ("identity (log-Euclidean)", "identity")):
                put(f"chart / affine-invariant distance, chart at the {label}, median over pairs", name, fam, get(g3, name, "charts_all_pairs", chart, "median"))
                put(f"share of squared distance lost, chart at the {label}", name, fam, get(g3, name, "charts_all_pairs", chart, "share_of_squared_distance_lost"))
            put("level share of consecutive squared distance, observed", name, fam,
                get(ex, "observed_level_share") if fam in TICKS else get(g2, "standard", name, "pairs", "consecutive", "observed_level_share"))
            put("level share of consecutive squared distance, noise removed", name, fam, get(g2, "standard", name, "pairs", "consecutive", "signal_level_share"))
            put("level share of squared distance between random pairs, noise removed", name, fam, get(g2, "standard", name, "pairs", "random", "signal_level_share"))
            put("geometric minus arithmetic mean, level per dimension, blocks of 20", name, fam,
                get(ex, "frechet_vs_arithmetic_blocks_of_20") if fam in TICKS else get(g1b, "data_halves", name, "frechet_vs_arithmetic_blocks_of_20", "level_mean"))
            put("geometric minus arithmetic mean, level per dimension, whole series", name, fam,
                get(ex, "frechet_vs_arithmetic_all") if fam in TICKS else get(g1b, "data_halves", name, "frechet_vs_arithmetic_all", "level"))
            if name != "daily":
                put("share of Frechet variance explained by time of day", name, fam,
                    get(ex, "time_of_day_explained") if fam in TICKS else get(g5, "time_of_day", name, "explained"))
                put("level share of the between-slot variance", name, fam,
                    get(ex, "time_of_day_level_share") if fam in TICKS else get(g5, "time_of_day", name, "level_share_of_between"))
                put("time of day: explained share under permutation of slots within days", name, fam, get(g5, "time_of_day", name, "explained_under_permutation"))
            for k in range(3):
                put(f"tangent PCA: variance share of PC{k + 1}", name, fam, get(g4, name, "explained", k))
            put("tangent PCA: components for 80% of the variance", name, fam, get(g4, name, "components_for_80pct"))
            put("tangent PCA: cosine of PC1 with the level direction", name, fam, abs(get(g4, name, "components", 0, "cos_with_level")))
            put("tangent PCA: cosine of PC2 with the level direction", name, fam, abs(get(g4, name, "components", 1, "cos_with_level")))
            put("ordinary PCA of the raw matrices: variance share of PC1", name, fam, get(g4, name, "euclidean_pca", "explained", 0))
            put("ordinary PCA: share of PC1 variance from its largest matrix", name, fam,
                get(g4, name, "euclidean_pca", "components", 0, "share_of_component_variance_from_largest_matrix"))
            put("ordinary PCA: correlation of PC1 scores with tangent PC1 scores", name, fam, abs(get(g4, name, "euclidean_pca", "corr_pc1_score_with_tangent_pc1")))
            row = ex if fam in TICKS else grid_row(g5, name)
            for key, label in (("pearson_airm_logeuclid", "Pearson, affine-invariant and log-Euclidean distance"),
                               ("pearson_airm_euclid", "Pearson, affine-invariant and Euclidean distance"),
                               ("spearman_airm_euclid", "Spearman, affine-invariant and Euclidean distance"),
                               ("corr_matrices_pearson_airm_euclid", "Pearson, affine-invariant and Euclidean distance, correlation matrices")):
                put(label, name, fam, get(row, key))
    # what the components are: loadings and dates
    pca = {}
    for name in STANDARD:
        pca[name] = {}
        ref = get(src["g04_tangent_pca"][""], name, "components", default=[])
        for fam in BAR + TICKS:
            g4 = src["g04_tangent_pca"][fam]
            if g4 is None or name not in g4:
                continue
            comps = g4[name]["components"]
            entry = {"matrices": g4[name]["matrices"], "components": []}
            for k in range(2):
                c = comps[k]
                assets = list(c["dlogvar_by_asset"])
                a = np.array([c["dlogvar_by_asset"][r] for r in assets])
                sign = 1.0 if a.sum() >= 0 else -1.0  # reported with the variances rising
                e = {"k": k + 1, "cos_with_level": abs(c["cos_with_level"]),
                     "dlogvar_by_group": {g: sign * v for g, v in c["dlogvar_by_group"].items()},
                     "largest_scores": [[d, s, sign * v] for d, s, v in g4[name]["largest"][f"PC{k + 1}"]["scores"]],
                     "largest_moves": [[d, s, sign * v] for d, s, v in g4[name]["largest"][f"PC{k + 1}"]["moves"]]}
                top = sorted(c["dcorr_by_group_block"].items(), key=lambda kv: -abs(kv[1]))[:3]
                e["largest_correlation_blocks"] = [[b, sign * v] for b, v in top]
                for j in range(min(2, len(ref))):
                    b = np.array([ref[j]["dlogvar_by_asset"][r] for r in assets])
                    e[f"abs_corr_asset_loadings_with_development_pc{j + 1}"] = abs(float(np.corrcoef(a, b)[0, 1]))
                entry["components"].append(e)
            ec = g4[name]["euclidean_pca"]["components"][0]
            entry["euclidean_pc1"] = {"share": g4[name]["euclidean_pca"]["explained"][0], "top_assets": ec["squared_loading_by_asset_top3"],
                                      "largest_date": ec["largest_score_date"], "largest_slot": ec["largest_score_slot"],
                                      "share_from_largest_matrix": ec["share_of_component_variance_from_largest_matrix"],
                                      "share_from_10_largest": ec["share_of_component_variance_from_10_largest_matrices"]}
            pca[name][fam] = entry
    return q, {"pca": pca, "tick_extras": extras}


def verdicts(q: dict) -> dict:
    out = {}
    for key, by_name in q.items():
        devs = [val(by_name[n].get("")) for n in by_name]
        lo, hi = np.nanmin(devs), np.nanmax(devs)
        out[key] = {"development_span": [float(lo), float(hi)], "by_config": {}}
        for name, fams in by_name.items():
            dev, hold = fams.get(""), fams.get("hold")
            h = val(hold)
            v = {"holdout_minus_development": h - val(dev), "holdout_minus_v2": h - val(fams.get("v2")),
                 "in_range": bool(lo <= h <= hi) if np.isfinite(h) else None, "in_interval": None, "intervals_overlap": None}
            if isinstance(dev, dict) and np.isfinite(h):
                v["in_interval"] = bool(dev["lo"] <= h <= dev["hi"])
                if isinstance(hold, dict):
                    v["intervals_overlap"] = bool(hold["lo"] <= dev["hi"] and dev["lo"] <= hold["hi"])
            for fam in TICKS:
                t = val(fams.get(fam))
                if np.isfinite(t):
                    v[f"{fam}_in_range"] = bool(lo <= t <= hi)
            out[key]["by_config"][name] = v
    return out


def yes(x) -> str:
    return "-" if x is None else ("yes" if x else "no")


def tables(q: dict, ver: dict, extra: dict) -> str:
    lines = ["# Replication of the first-round diagnostics (g07)", "",
             "Development = first-round panel; v2 = rebuilt panel, same period; holdout = 2022-11 to 2024-10; tick = tick-based series "
             "on the v2 days and on the holdout days. Brackets are 95% day-block bootstrap intervals. 'in interval' = holdout inside the "
             "development interval; 'in range' = holdout inside the span of the four development values; '-' = not defined "
             "(tick series have no bar returns for the split-half noise estimate; daily has no time of day).", ""]
    for key, by_name in q.items():
        fmt = "{:.0f}" if "components for" in key else "{:.3f}"
        lines += [f"## {key}", "", "| config | development | v2 | holdout | tick (v2 days) | tick (holdout days) | holdout - dev | in interval | in range | interval overlap |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, fams in by_name.items():
            v = ver[key]["by_config"][name]
            lines.append(f"| {name} | " + " | ".join(num(fams.get(f), fmt) for f in BAR + TICKS) +
                         f" | {num(v['holdout_minus_development'], '{:+.3f}')} | {yes(v['in_interval'])} | {yes(v['in_range'])} | {yes(v['intervals_overlap'])} |")
        span = ver[key]["development_span"]
        lines += ["", f"Development span across configurations: {span[0]:.3f} to {span[1]:.3f}.", ""]
    lines += ["## What the tangent components are", ""]
    for name, fams in extra["pca"].items():
        for k in range(2):
            lines += [f"### {name}, PC{k + 1}", "", "| data | |cos with level| | log-variance change per sd, by group | largest correlation blocks | |corr| of asset loadings with development PC1 / PC2 | five largest scores (date, slot, sd units of the level axis) |",
                      "|---|---|---|---|---|---|"]
            for fam, e in fams.items():
                c = e["components"][k]
                grp = ", ".join(f"{g} {v:+.2f}" for g, v in c["dlogvar_by_group"].items())
                blk = ", ".join(f"{b} {v:+.3f}" for b, v in c["largest_correlation_blocks"])
                cor = " / ".join(num(c.get(f"abs_corr_asset_loadings_with_development_pc{j}", NAN), "{:.2f}") for j in (1, 2))
                dates = ", ".join(f"{d}/{s} ({v:+.1f})" for d, s, v in c["largest_scores"])
                lines.append(f"| {TITLE[fam]} | {c['cos_with_level']:.2f} | {grp} | {blk} | {cor} | {dates} |")
            lines.append("")
        lines += [f"### {name}, ordinary PCA of the raw matrices, PC1", "", "| data | variance share | assets with the largest squared loading | largest matrix | share of PC1 variance from that matrix | from the 10 largest |",
                  "|---|---|---|---|---|---|"]
        for fam, e in fams.items():
            p = e["euclidean_pc1"]
            top = ", ".join(f"{a} {v:.2f}" for a, v in p["top_assets"])
            lines.append(f"| {TITLE[fam]} | {p['share']:.2f} | {top} | {p['largest_date']} slot {p['largest_slot']} | {p['share_from_largest_matrix']:.2f} | {p['share_from_10_largest']:.2f} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    folder = OUT / "g07_replication"
    folder.mkdir(parents=True, exist_ok=True)
    q, extra = collect()
    ver = verdicts(q)
    text = tables(q, ver, extra)
    (folder / "TABLES.md").write_text(text)
    # the count the summary quotes: of the holdout values with a development interval, how many fall inside it
    tally = {"in_interval": [0, 0], "in_range": [0, 0], "intervals_overlap": [0, 0]}
    for key in ver:
        for v in ver[key]["by_config"].values():
            for t in tally:
                if v[t] is not None:
                    tally[t][0] += int(v[t])
                    tally[t][1] += 1
    dump(folder / "numbers.json", {"quantities": q, "verdicts": ver, "tally_yes_of": tally, "seed": SEED, **extra})
    print(text)
    print("tally (yes, of):", tally)


if __name__ == "__main__":
    main()
