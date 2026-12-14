"""r3_brk_jumps: when correlations move, do they jump? (A5, part 2; descriptive, whole development period)

    py -m experiments.r3_brk_jumps [--configs <dev names>] [--jobs 6] [--reps 500]

Daily matrices: the mean of the day's windows (494 days, 2024-11 to 2026-10). Two noise-reduced paths: the
exponentially weighted mean with a half-life of 3 days, and means over blocks of 5 days. Step lengths between
consecutive points of the path:

    corr_airm   affine-invariant distance between the correlation matrices
    corr_fz     Euclidean distance of the Fisher z of the correlations
    var         Euclidean distance of the log variances centred over the assets (relative variances)
    level       absolute change of log det / n

Statistic: share of the total path length in the largest 1%, 5%, 10% of the steps (and the largest step over the
median step). A path that moves by jumps has a large share; a path that drifts has a share close to the fraction.

The same statistic on surrogate paths (spdcov.breaks.Surrogate): a slow part plus the residuals of the data around
that slow part, reassigned to days at random. Same noise (sizes, tails, outlier days), same total slow movement.

    smooth20      slow part = Gaussian kernel mean of the matrix logarithms, bandwidth 20 days: a smooth drift of
                  the same total size. Residuals permuted freely. The null of "no jumps".
    smooth20_b5   the same with the residuals permuted in blocks of 5 days (short bursts of the noise stay
                  together; what is tested is a move that stays).
    smooth10, smooth40   bandwidths 10 and 40 days (sensitivity).
    jumps         slow part = the mean logarithm within each of the four epochs delimited by 2025-04-03,
                  2025-10-02, 2026-03-06: all slow movement in three jumps. What the statistic would be if the
                  movement were only jumps (a reference for the size of the effect, not a null).

p = share of surrogate paths whose statistic is at least the observed one. Seeds: 0 + index of the surrogate set.
Outputs: results/r3_breaks/jumps/<config>.json, JUMPS.md.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments import r3_brk_common as C
from spdcov import breaks as bk

OUT = C.OUT / "jumps"
PATHS = (("ewma", 3.0), ("block", 5.0))
METRICS = ("corr_airm", "corr_fz", "var", "level")
SETS = ("smooth20", "smooth20_b5", "smooth10", "smooth40", "jumps")
STATS = ("top1", "top5", "top10", "max_over_median")


def daily_matrices(data: C.Data) -> np.ndarray:
    d = len(data.day_dates)
    return data.cov.reshape(d, data.per_day, data.n, data.n).mean(1)


def logm(x: np.ndarray) -> np.ndarray:
    w, q = np.linalg.eigh(x)
    return (q * np.log(w)[:, None, :]) @ np.swapaxes(q, 1, 2)


def all_stats(cov: np.ndarray) -> dict:
    out = {}
    for kind, span in PATHS:
        m, _ = bk.smooth_path(cov, kind, span)
        for metric in METRICS:
            out[f"{kind}|{metric}"] = bk.path_shares(bk.path_steps(m, metric))
    return out


def run_config(config: str, reps: int) -> dict:
    t0 = time.time()
    data = C.Data(config)
    cov = daily_matrices(data)
    D = len(cov)
    lg = logm(cov)
    cuts = [data.day_index(b) for b in C.KNOWN_BREAKS]
    truths = {"smooth20": (bk.kernel_smooth(lg, 20.0), 1), "smooth20_b5": (bk.kernel_smooth(lg, 20.0), 5), "smooth10": (bk.kernel_smooth(lg, 10.0), 1),
              "smooth40": (bk.kernel_smooth(lg, 40.0), 1), "jumps": (bk.epoch_means(lg, cuts), 1)}
    obs = all_stats(cov)
    res = {"config": config, "days": D, "n": data.n, "reps": reps, "observed": obs, "sets": {}, "largest_steps": {}}
    for kind, span in PATHS:                                  # where the largest steps of the correlation path are
        m, day = bk.smooth_path(cov, kind, span)
        st = bk.path_steps(m, "corr_airm")
        top = np.argsort(-st)[:8]
        res["largest_steps"][kind] = [{"date": str(data.day_dates[day[j + 1]]), "step_over_median": float(st[j] / np.median(st)),
                                       "days_to_nearest_known_break": int(min(abs(int(day[j + 1]) - c) for c in cuts))} for j in top]
    for i, name in enumerate(SETS):
        truth, block = truths[name]
        sur = bk.Surrogate(cov, truth)
        rng = np.random.default_rng(C.SEED + i)
        draws = {k: {s: np.empty(reps) for s in STATS} for k in obs}
        for b in range(reps):
            st = all_stats(sur.draw(bk.block_permutation(D, block, rng)))
            for k in obs:
                for s in STATS:
                    draws[k][s][b] = st[k][s]
        res["sets"][name] = {k: {s: {"mean": float(draws[k][s].mean()), "lo": float(np.quantile(draws[k][s], 0.025)),
                                     "hi": float(np.quantile(draws[k][s], 0.975)), "p": float((draws[k][s] >= obs[k][s]).mean())}
                                 for s in STATS} for k in obs}
        res["sets"][name]["residual_norm_median"] = float(np.median(np.sqrt((sur.e ** 2).sum((1, 2)))))
    res["seconds"] = round(time.time() - t0, 1)
    C.write_json(OUT / f"{config}.json", res)
    print(f"{config}: {res['seconds']}s  ewma corr_airm top1 {obs['ewma|corr_airm']['top1']:.3f} "
          f"(smooth20 {res['sets']['smooth20']['ewma|corr_airm']['top1']['mean']:.3f}, p {res['sets']['smooth20']['ewma|corr_airm']['top1']['p']:.3f}; "
          f"jumps {res['sets']['jumps']['ewma|corr_airm']['top1']['mean']:.3f})", flush=True)
    return res


def level_steps() -> None:
    """Dates of the largest steps of the level and of the relative variances on the two paths (no simulation)."""
    out = {}
    for config in C.DEV:
        data = C.Data(config)
        cov = daily_matrices(data)
        cuts = [data.day_index(b) for b in C.KNOWN_BREAKS]
        out[config] = {}
        for kind, span in PATHS:
            m, day = bk.smooth_path(cov, kind, span)
            for metric in ("level", "var"):
                st = bk.path_steps(m, metric)
                top = np.argsort(-st)[:6]
                out[config][f"{kind}|{metric}"] = [{"date": str(data.day_dates[day[j + 1]]), "step_over_median": float(st[j] / np.median(st)),
                                                    "days_to_nearest_known_break": int(min(abs(int(day[j + 1]) - c) for c in cuts))} for j in top]
    C.write_json(OUT / "level_steps.json", out)


def write_tables(res: list[dict]) -> None:
    L = ["# Do correlations jump? (A5, part 2)", "", "Written by experiments/r3_brk_jumps.py; definitions in its docstring. Share of the total path "
         "length in the largest steps: observed, then the surrogate mean [95% range] and p (share of surrogates at least as large as "
         "observed).", ""]
    for kind, span in PATHS:
        for metric in METRICS:
            key = f"{kind}|{metric}"
            L += [f"## Path: {kind} ({span:g} days), steps: {metric}", ""]
            for s in ("top1", "top5", "top10"):
                L += [f"### largest {s[3:]}% of the steps", "", "| series | observed | smooth drift (20 d), free permutation | p | blocks of 5 days | p | "
                      "bandwidth 10 d | p | bandwidth 40 d | p | only jumps (reference) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
                for r in res:
                    cells = [f"{r['observed'][key][s]:.3f}"]
                    for name in ("smooth20", "smooth20_b5", "smooth10", "smooth40"):
                        x = r["sets"][name][key][s]
                        cells += [f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]", f"{x['p']:.3f}"]
                    x = r["sets"]["jumps"][key][s]
                    cells.append(f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]")
                    L.append(f"| {r['config']} | " + " | ".join(cells) + " |")
                L.append("")
    L += ["## Dates of the largest steps of the correlation path (affine-invariant)", "",
          "| series | path | dates (step / median step; trading days to the nearest known break) |", "|---|---|---|"]
    for r in res:
        for kind, _ in PATHS:
            L.append(f"| {r['config']} | {kind} | " + ", ".join(f"{e['date']} ({e['step_over_median']:.1f}; {e['days_to_nearest_known_break']})"
                                                               for e in r["largest_steps"][kind][:6]) + " |")
    if (OUT / "level_steps.json").exists():
        ls = json.loads((OUT / "level_steps.json").read_text())
        for metric, label in (("level", "level"), ("var", "relative variances")):
            L += ["", f"## Dates of the largest steps of the {label}", "", "| series | path | dates (step / median step; trading days to the nearest known break) |", "|---|---|---|"]
            for c in C.DEV:
                for kind, _ in PATHS:
                    L.append(f"| {c} | {kind} | " + ", ".join(f"{e['date']} ({e['step_over_median']:.1f}; {e['days_to_nearest_known_break']})"
                                                             for e in ls[c][f"{kind}|{metric}"]) + " |")
    (OUT / "JUMPS.md").write_text("\n".join(L) + "\n")


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=C.DEV)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--level-steps", action="store_true", help="only the dates of the largest level and variance steps, then the tables")
    args = ap.parse_args()
    for c in args.configs:
        C.check_name(c)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.level_steps:
        level_steps()
    elif not args.tables_only:
        Parallel(n_jobs=min(args.jobs, 6))(delayed(run_config)(c, args.reps) for c in args.configs)
    res = [json.loads((OUT / f"{c}.json").read_text()) for c in C.DEV if (OUT / f"{c}.json").exists()]
    write_tables(res)
    print(f"wrote {OUT / 'JUMPS.md'}")


if __name__ == "__main__":
    main()
