"""r4_ladder_report: tables of the ladder and of part 2 from results/r4_ladder/raw (exploratory, A16).

    py -m experiments.r4_ladder_report --configs tick_half tick_w70 tick_w35 v2_w70

Scoring as in round three (functions imported): per series the ratio of mean losses - 1 with the 95% circular
block-bootstrap interval (experiments.f9_final.boot_index, boot_means, compare; blocks of max(10, 5 windows per
day)); pooled, the fold-level relative difference (experiments.r3_rob_common.fold_rel) averaged over folds and
series with folds resampled (experiments.r3_test_score.pooled_by_calendar). A step between two rungs is
(loss of the later rung - loss of the earlier) / mean loss of base_har_arith in the series, so the steps of a base
add up to the difference of its ends. Negative = lower loss throughout. Writes csv files and TABLES.md.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from experiments.f9_final import boot_index, boot_means, compare
from experiments.r3_test_score import N_BOOT, POOL_BOOT, pooled_by_calendar
from spdcov import r4_ladder as L
from spdcov.data import ROOT

OUT = ROOT / "results" / "r4_ladder"
HAR, ROB = "ref:base_har_arith", "ref:r3_rob_slot"
LADDER = ("none", "scalar", "asset", "full", "full_chol", "full_corr", "full_noclip", "av_fc", "fv_bc")
STEPS = (("none", "scalar"), ("scalar", "asset"), ("asset", "full"), ("none", "full"), ("asset", "av_fc"), ("av_fc", "full"),
         ("asset", "fv_bc"), ("fv_bc", "full"), ("asset", "full_corr"), ("full_corr", "full"), ("full", "full_chol"), ("full", "full_noclip"))
RANK_GROUPS = {"eig 1-3": (0, 3), "eig 4-12": (3, 12), "eig 13-18": (12, 18)}


class Series:
    def __init__(self, name: str):
        z = np.load(OUT / "raw" / f"{name}.npz", allow_pickle=False)
        self.name = name
        self.names = [str(x) for x in z["names"]]
        self.loss = {"stein": dict(zip(self.names, z["stein"])), "frobenius": dict(zip(self.names, z["frob"]))}
        if "stein_x" in z.files:
            self.loss["stein_x"] = dict(zip(self.names, z["stein_x"]))
        self.q_names = [str(x) for x in z["q_names"]]
        self.q = dict(zip(self.q_names, z["q"].astype(float)))
        self.labels = [str(x) for x in z["labels"]]
        self.fold, self.slot, self.date, self.roots = z["fold"], z["slot"], z["date"], [str(x) for x in z["roots"]]
        self.ksize = {"B": z["ksize_B"], "H": z["ksize_H"]}
        self.eigenvalues = z["eigenvalues"]
        self.meta = json.loads((OUT / "raw" / f"{name}.json").read_text())
        self.per_day = int(self.meta["per_day"])
        self.n_test = len(self.fold)
        self.fold_ids = sorted(set(self.fold.tolist()))
        self.fold_pos = [np.flatnonzero(self.fold == j) for j in self.fold_ids]
        self.fold_dates = tuple((self.date[p[0]], self.date[p[-1]]) for p in self.fold_pos)
        self.bi = boot_index(self.n_test, max(10, 5 * self.per_day), N_BOOT)
        self._bm = {}

    def bm(self, key: str, x: np.ndarray) -> np.ndarray:
        if key not in self._bm:
            self._bm[key] = boot_means(x, self.bi)
        return self._bm[key]

    def rel_ci(self, k: str, a: str, b: str) -> dict:
        xa, xb = self.loss[k][a], self.loss[k][b]
        return compare(xa, xb, self.bm(k + a, xa), self.bm(k + b, xb), self.fold_pos)

    def step_ci(self, k: str, a: str, b: str, ref: str = HAR) -> tuple[float, float, float]:
        """(loss a - loss b) / loss ref with its bootstrap interval."""
        xa, xb, xr = self.loss[k][a], self.loss[k][b], self.loss[k][ref]
        d = (self.bm(k + a, xa) - self.bm(k + b, xb)) / self.bm(k + ref, xr)
        lo, hi = np.quantile(d, [0.025, 0.975])
        return float((xa.mean() - xb.mean()) / xr.mean()), float(lo), float(hi)


def fold_step(a: np.ndarray, b: np.ndarray, ref: np.ndarray, fold_pos: list, rows: np.ndarray | None = None) -> np.ndarray:
    """(mean of a - mean of b over the fold) / mean of ref over the series; with `rows` (a mask) on those windows only."""
    if rows is None:
        return np.array([(a[p].mean() - b[p].mean()) / ref.mean() for p in fold_pos])
    out = []
    for p in fold_pos:
        p = p[rows[p]]
        out.append((a[p].mean() - b[p].mean()) / ref[rows].mean() if len(p) else np.nan)
    return np.array(out)


def pool(data: dict, get, n_boot: int = POOL_BOOT) -> dict:
    """get(series) -> (a, b, ref) per-window arrays; pooled fold-level (a - b) / mean(ref) with the fold bootstrap."""
    cal_keys, rel, cal = {}, [], []
    for s in data.values():
        a, b, ref = get(s)
        rel.append(fold_step(a, b, ref, s.fold_pos))
        cal.append(cal_keys.setdefault(s.fold_dates, len(cal_keys)))
    return pooled_by_calendar(rel, cal, n_boot)


def pool_share(data: dict, k: str, num: tuple, den: tuple, n_boot: int = POOL_BOOT, seed: int = 0) -> dict:
    """Pooled step num = (later, earlier) as a share of the pooled step den, with the fold bootstrap of the ratio."""
    def cells(pair):
        return np.stack([fold_step(s.loss[k][pair[0]], s.loss[k][pair[1]], s.loss[k][HAR], s.fold_pos) for s in data.values()])
    a, b = cells(num), cells(den)
    f = a.shape[1]
    pick = np.random.default_rng(seed).integers(0, f, (n_boot, f))
    r = a[:, pick].mean((0, 2)) / b[:, pick].mean((0, 2))
    lo, hi = np.quantile(r, [0.025, 0.975])
    return {"mean": float(a.mean() / b.mean()), "lo": float(lo), "hi": float(hi)}


def cell(m, lo=None, hi=None, d: int = 2) -> str:
    if m is None or not np.isfinite(m):
        return ""
    s = f"{100 * m:+.{d}f}"
    return s if lo is None else f"{s} [{100 * lo:+.{d}f}, {100 * hi:+.{d}f}]"


def pc(p: dict, d: int = 2) -> str:
    return cell(p["mean"], p["lo"], p["hi"], d)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- part 1

def rung_names(data: dict) -> list[str]:
    s = next(iter(data.values()))
    return [n for n in s.names if all(n in t.names for t in data.values())]


def ladder_tables(data: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    names = rung_names(data)
    series_rows, pooled_rows, fold_rows = [], [], []
    for s in data.values():
        for n in names:
            for j, p in zip(s.fold_ids, s.fold_pos):
                fold_rows.append({"config": s.name, "rung": n, "fold": j, "first_date": s.date[p[0]], "last_date": s.date[p[-1]], "n": len(p),
                                  "stein": float(s.loss["stein"][n][p].mean()), "frobenius": float(s.loss["frobenius"][n][p].mean())})
            row = {"config": s.name, "rung": n, "stein": float(s.loss["stein"][n].mean()), "frobenius": float(s.loss["frobenius"][n].mean())}
            for k in ("stein", "frobenius"):
                for ref, tag in ((HAR, "har"), (ROB, "rob")):
                    if n == ref:
                        continue
                    c = s.rel_ci(k, n, ref)
                    row.update({f"{k}_vs_{tag}": c["rel"], f"{k}_vs_{tag}_lo": c["ci95_lo"], f"{k}_vs_{tag}_hi": c["ci95_hi"],
                                f"{k}_vs_{tag}_folds_better": c["folds_A_better"]})
            series_rows.append(row)
    for n in names:
        row = {"rung": n}
        for k in ("stein", "frobenius"):
            for ref, tag in ((HAR, "har"), (ROB, "rob")):
                if n == ref:
                    continue
                p = pool(data, lambda s: (s.loss[k][n], s.loss[k][ref], s.loss[k][ref]))
                row.update({f"{k}_vs_{tag}": p["mean"], f"{k}_vs_{tag}_lo": p["lo"], f"{k}_vs_{tag}_hi": p["hi"],
                            f"{k}_series_below_{tag}": int(sum(s.loss[k][n].mean() < s.loss[k][ref].mean() for s in data.values()))})
        pooled_rows.append(row)
    return pd.DataFrame(series_rows), pd.DataFrame(pooled_rows), pd.DataFrame(fold_rows)


def step_table(data: dict) -> pd.DataFrame:
    names = rung_names(data)
    rows = []
    for base in ("H", "B", "Hn"):
        for a, b in STEPS:
            na, nb = f"{base}:{a}", f"{base}:{b}"
            if na not in names or nb not in names:
                continue
            for k in ("stein", "frobenius"):
                p = pool(data, lambda s: (s.loss[k][nb], s.loss[k][na], s.loss[k][HAR]))
                row = {"base": base, "step": f"{a} -> {b}", "loss": k, "pooled": p["mean"], "pooled_lo": p["lo"], "pooled_hi": p["hi"]}
                for s in data.values():
                    m, lo, hi = s.step_ci(k, nb, na)
                    row.update({s.name: m, f"{s.name}_lo": lo, f"{s.name}_hi": hi})
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- part 2

def q_group(s: Series, model: str, cols: list[int]) -> np.ndarray:
    return s.q[model][:, cols].mean(1)


def direction_tables(data: dict, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per direction and per group: mean q of each model (mean over series of the series means) and the pooled
    relative difference of each model against base_har_arith, and of r3_rob_slot against the best H rung."""
    s0 = next(iter(data.values()))
    labels = s0.labels
    assert all(s.labels == labels for s in data.values())
    groups = {g: [i for i, lab in enumerate(labels) if lab.startswith(g)] for g in ("eig", "out:", "pair:", "res:")}
    sets = {lab: [i] for i, lab in enumerate(labels)}
    for g, (a, b) in RANK_GROUPS.items():
        sets[g] = groups["eig"][a:b]
    sets.update({"eig all": groups["eig"], "outright (mean of 18)": groups["out:"], "pairs (mean)": groups["pair:"], "residual (mean of 18)": groups["res:"]})
    rows = []
    for lab, cols in sets.items():
        row = {"direction": lab}
        for m in models:
            row[f"q {m}"] = float(np.mean([q_group(s, m, cols).mean() for s in data.values()]))
        for m in models:
            if m == HAR:
                continue
            p = pool(data, lambda s: (q_group(s, m, cols), q_group(s, HAR, cols), q_group(s, HAR, cols)), 2000)
            row.update({f"{m} vs har": p["mean"], f"{m} vs har lo": p["lo"], f"{m} vs har hi": p["hi"]})
        rows.append(row)
    full = pd.DataFrame(rows)
    per_series = []
    for s in data.values():
        for lab, cols in sets.items():
            if lab in labels and not lab.startswith("eig"):
                continue
            row = {"config": s.name, "direction": lab}
            for m in models:
                row[f"q {m}"] = float(q_group(s, m, cols).mean())
            per_series.append(row)
    return full, pd.DataFrame(per_series)


def slot_table(data: dict, best_h: str) -> pd.DataFrame:
    rows = []
    pairs = (("r3_rob_slot vs base_har_arith", ROB, HAR), ("B: none -> full", "B:full", "B:none"), ("B: none -> asset", "B:asset", "B:none"),
             ("H: none -> full", "H:full", "H:none"), ("H: none -> asset", "H:asset", "H:none"), ("H: none -> scalar", "H:scalar", "H:none"))
    for s in data.values():
        for j in range(s.per_day):
            m = s.slot == j
            row = {"config": s.name, "slot": j, "windows": int(m.sum()), "stein base_har_arith": float(s.loss["stein"][HAR][m].mean()),
                   "stein r3_rob_slot": float(s.loss["stein"][ROB][m].mean())}
            for lab, a, b in pairs:
                x, y = s.loss["stein"][a], s.loss["stein"][b]
                p = pooled_by_calendar([fold_step(x, y, y, s.fold_pos, m)], [0], 2000)
                row.update({lab: p["mean"], lab + " lo": p["lo"], lab + " hi": p["hi"]})
            for tag in ("B", "H"):
                k = s.ksize[tag][m].mean(0)
                row.update({f"{tag} |log K|": k[0], f"{tag} |log K| level": k[1], f"{tag} |log K| diag": k[2], f"{tag} |log K| offdiag": k[3],
                            f"{tag} d(none, full)": k[4], f"{tag} leg level": k[5], f"{tag} leg variances": k[6], f"{tag} leg rest": k[7]})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- writing

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    for c in args.configs:
        L.check_name(c)
    data = {c: Series(c) for c in args.configs}
    cfgs = list(data)
    ser, pooled, folds = ladder_tables(data)
    steps = step_table(data)
    ser.to_csv(OUT / "ladder_series.csv", index=False)
    pooled.to_csv(OUT / "ladder_pooled.csv", index=False)
    folds.to_csv(OUT / "fold_losses.csv", index=False)
    steps.to_csv(OUT / "steps.csv", index=False)
    P = pooled.set_index("rung")
    S = ser.set_index(["config", "rung"])

    def prow(n, label=None):
        r = P.loc[n]
        return {"rung": label or n, "Stein vs base_har_arith %": cell(r.get("stein_vs_har"), r.get("stein_vs_har_lo"), r.get("stein_vs_har_hi")),
                "Stein vs r3_rob_slot %": cell(r.get("stein_vs_rob"), r.get("stein_vs_rob_lo"), r.get("stein_vs_rob_hi")),
                "Frobenius vs base_har_arith %": cell(r.get("frobenius_vs_har"), r.get("frobenius_vs_har_lo"), r.get("frobenius_vs_har_hi"), 1),
                "Frobenius vs r3_rob_slot %": cell(r.get("frobenius_vs_rob"), r.get("frobenius_vs_rob_lo"), r.get("frobenius_vs_rob_hi"), 1),
                f"series below har (Stein, of {len(cfgs)})": "" if n == HAR else int(r["stein_series_below_har"])}

    out = ["# r4_ladder tables (exploratory; development series " + ", ".join(cfgs) + ")", "",
           "Loss differences in percent, negative = lower loss; brackets are 95% intervals. Pooled: fold-level relative difference over "
           f"{len(cfgs)} series and {len(next(iter(data.values())).fold_ids)} test blocks, blocks resampled ({POOL_BOOT} draws). Per series: ratio of "
           f"means - 1, circular block bootstrap ({N_BOOT} draws).", ""]
    names = rung_names(data)
    best_h = min((f"H:{k}" for k in L.MAIN), key=lambda n: P.loc[n, "stein_vs_har"])
    best_hq = best_h if best_h in next(iter(data.values())).q_names else min(
        (f"H:{k}" for k in L.PART2), key=lambda n: P.loc[n, "stein_vs_har"])
    for base, title in (("H", "Base H: base_har_arith as frozen (its own slot adjustment left in; no scalar step)"),
                        ("B", "Base B: the filter bank of r3_rob_slot without its slot factor (scalar step on every rung)")):
        out += [f"## Ladder, pooled. {title}", ""]
        rows = [prow(f"{base}:{k}", k) for k in LADDER if f"{base}:{k}" in names]
        out += [md(pd.DataFrame(rows)), ""]
    out += ["## References and side rungs, pooled", ""]
    side = [HAR, ROB] + [n for n in names if n.startswith("Hn:")] + [n for n in names if n.endswith("+k")]
    out += [md(pd.DataFrame([prow(n) for n in side])), ""]
    out += ["## One factor for all slots against one per slot, pooled", ""]
    al = [f"{b}:{k}" for b in ("H", "B") for k in ("scalar_all", "scalar", "asset_all", "asset", "full_all", "full")]
    out += [md(pd.DataFrame([prow(n) for n in al if n in names])), ""]
    out += ["## Share of the gain of `full` over `none` that lies beyond the per-asset factor (Stein, pooled; fold bootstrap of the ratio)", ""]
    sh = []
    for base in ("H", "B", "Hn"):
        row = {"base": base}
        for lab, num in (("asset -> full", ("full", "asset")), ("of which correlations (asset -> av_fc)", ("av_fc", "asset")),
                         ("scalar -> asset", ("asset", "scalar")), ("none -> scalar", ("scalar", "none"))):
            r = pool_share(data, "stein", tuple(f"{base}:{x}" for x in num), (f"{base}:full", f"{base}:none"))
            row[lab + " %"] = cell(r["mean"], r["lo"], r["hi"], 0)
        sh.append(row)
    out += [md(pd.DataFrame(sh)), ""]
    s0 = next(iter(data.values()))
    if "stein_x" in s0.loss:
        out += ["## Same forecasts scored on the 17 assets without copper (HG row and column dropped from forecast and realised matrix)", "",
                "Pooled Stein loss of the 17 x 17 block, in percent of that of base_har_arith. The models are not refitted.", ""]
        rows = []
        for n in [ROB] + [f"{b}:{k}" for b in ("H", "B") for k in L.MAIN] + ["H:av_fc", "B:av_fc", "Hn:none", "Hn:full"]:
            if n in names:
                rows.append({"rung": n, "17 assets, vs base_har_arith %": pc(pool(data, lambda s: (s.loss["stein_x"][n], s.loss["stein_x"][HAR], s.loss["stein_x"][HAR]))),
                             "18 assets, vs base_har_arith %": pc(pool(data, lambda s: (s.loss["stein"][n], s.loss["stein"][HAR], s.loss["stein"][HAR])))})
        out += [md(pd.DataFrame(rows)), ""]
        rows = []
        for base in ("H", "B"):
            for a, b in (("none", "scalar"), ("scalar", "asset"), ("asset", "full"), ("none", "full"), ("asset", "av_fc"), ("av_fc", "full")):
                x, y = f"{base}:{b}", f"{base}:{a}"
                rows.append({"base": base, "step": f"{a} -> {b}",
                             "17 assets": pc(pool(data, lambda s: (s.loss["stein_x"][x], s.loss["stein_x"][y], s.loss["stein_x"][HAR]))),
                             "18 assets": pc(pool(data, lambda s: (s.loss["stein"][x], s.loss["stein"][y], s.loss["stein"][HAR])))})
        out += [md(pd.DataFrame(rows)), ""]
        out += ["Mean Stein loss of the 17 x 17 block: " + "; ".join(
            f"{s.name} base_har_arith {s.loss['stein_x'][HAR].mean():.4f}, r3_rob_slot {s.loss['stein_x'][ROB].mean():.4f}" for s in data.values()) + ".", ""]
    out += ["## Last window of the session against the other windows (Stein, pooled)", "",
            "Percent of the mean loss of base_har_arith in the same windows; fold bootstrap.", ""]
    rows = []
    for lab, a, b in (("r3_rob_slot vs base_har_arith", ROB, HAR), ("B:none vs base_har_arith", "B:none", HAR), ("H: none -> scalar", "H:scalar", "H:none"),
                      ("H: scalar -> asset", "H:asset", "H:scalar"), ("H: asset -> full", "H:full", "H:asset"), ("H: none -> full", "H:full", "H:none"),
                      ("B: none -> scalar", "B:scalar", "B:none"), ("B: scalar -> asset", "B:asset", "B:scalar"), ("B: asset -> full", "B:full", "B:asset"),
                      ("B: none -> full", "B:full", "B:none"), ("r3_rob_slot vs H:full", ROB, "H:full")):
        row = {"difference": lab}
        for col, sel in (("last window", lambda s: s.slot == s.per_day - 1), ("other windows", lambda s: s.slot != s.per_day - 1)):
            cal_keys, rel, cal = {}, [], []
            for s in data.values():
                rel.append(fold_step(s.loss["stein"][a], s.loss["stein"][b], s.loss["stein"][HAR], s.fold_pos, sel(s)))
                cal.append(cal_keys.setdefault(s.fold_dates, len(cal_keys)))
            row[col] = pc(pooled_by_calendar(rel, cal, 2000))
        rows.append(row)
    rows.append({"difference": "mean Stein loss of base_har_arith (mean of the four series)",
                 "last window": f"{np.mean([s.loss['stein'][HAR][s.slot == s.per_day - 1].mean() for s in data.values()]):.3f}",
                 "other windows": f"{np.mean([s.loss['stein'][HAR][s.slot != s.per_day - 1].mean() for s in data.values()]):.3f}"})
    out += [md(pd.DataFrame(rows)), ""]
    out += ["## Frame of the full factor, pooled (`full` = the frozen frame)", ""]
    fr = [f"{b}:{k}" for b in ("H", "B") for k in ("full", "full@white", "full@unit", "full@raw", "full_chol", "full_chol@raw", "scalar", "scalar@raw")]
    out += [md(pd.DataFrame([prow(n) for n in fr if n in names])), ""]
    out += ["## Half-life of the factor on base H, pooled (days)", ""]
    hl_rows = []
    for k in ("full", "asset"):
        for hl in (30, 60, 120, 240):
            n = f"H:{k}" if hl == 120 else f"H:{k}@hl{hl}"
            if n in names:
                hl_rows.append({**prow(n, k), "half-life": hl})
    out += [md(pd.DataFrame(hl_rows)), ""]

    for k, title in (("stein", "Stein"), ("frobenius", "Frobenius")):
        for tag, ref in (("har", "base_har_arith"), ("rob", "r3_rob_slot")):
            if k == "frobenius" and tag == "rob":
                continue
            out += [f"## Ladder per series: {title} loss against {ref} (%)", ""]
            rows = []
            for n in [HAR, ROB] + [f"{b}:{r}" for b in ("H", "B") for r in LADDER] + [x for x in names if x.startswith("Hn:")]:
                if n not in names or n == (HAR if tag == "har" else ROB):
                    continue
                row = {"rung": n}
                for c in cfgs:
                    r = S.loc[(c, n)]
                    row[c] = cell(r[f"{k}_vs_{tag}"], r[f"{k}_vs_{tag}_lo"], r[f"{k}_vs_{tag}_hi"], 2 if k == "stein" else 1)
                rows.append(row)
            out += [md(pd.DataFrame(rows)), ""]
    out += ["## Mean losses per series", ""]
    rows = []
    for n in [HAR, ROB, "H:none", "B:none", "B:full"]:
        row = {"rung": n}
        for c in cfgs:
            row[f"{c} Stein"] = f"{S.loc[(c, n), 'stein']:.4f}"
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]

    out += ["## Steps (later rung - earlier rung, in percent of the loss of base_har_arith)", ""]
    for k, title in (("stein", "Stein"), ("frobenius", "Frobenius")):
        out += [f"### {title}", ""]
        rows = []
        for r in steps[steps.loss == k].to_dict("records"):
            row = {"base": r["base"], "step": r["step"], "pooled": cell(r["pooled"], r["pooled_lo"], r["pooled_hi"], 2 if k == "stein" else 1)}
            for c in cfgs:
                row[c] = cell(r[c], r[f"{c}_lo"], r[f"{c}_hi"], 2 if k == "stein" else 1)
            rows.append(row)
        out += [md(pd.DataFrame(rows)), ""]

    # ---- part 2
    models = [HAR, best_hq, ROB] + [m for m in ("H:scalar", "H:asset", "H:full", "H:av_fc", "B:none", "B:scalar", "B:asset", "B:full_chol") if m != best_hq]
    dirs, dirs_series = direction_tables(data, models)
    dirs.to_csv(OUT / "part2_directions.csv", index=False)
    dirs_series.to_csv(OUT / "part2_directions_series.csv", index=False)
    # r3_rob_slot against the best H rung, per group
    extra = {}
    grp_names = list(RANK_GROUPS) + ["eig all", "outright (mean of 18)", "pairs (mean)", "residual (mean of 18)"]
    s0 = next(iter(data.values()))
    D = dirs.set_index("direction")
    lab_sets = {lab: [i] for i, lab in enumerate(s0.labels)}
    g_all = {g: [i for i, lab in enumerate(s0.labels) if lab.startswith(g)] for g in ("eig", "out:", "pair:", "res:")}
    for g, (a, b) in RANK_GROUPS.items():
        lab_sets[g] = g_all["eig"][a:b]
    lab_sets.update({"eig all": g_all["eig"], "outright (mean of 18)": g_all["out:"], "pairs (mean)": g_all["pair:"], "residual (mean of 18)": g_all["res:"]})
    extra_b, extra_h, extra_ba, extra_bf, extra_ha = {}, {}, {}, {}, {}
    for lab, cols in lab_sets.items():
        extra[lab] = pool(data, lambda s: (q_group(s, ROB, cols), q_group(s, best_hq, cols), q_group(s, best_hq, cols)), 2000)
    for lab in grp_names:
        cols = lab_sets[lab]
        extra_b[lab] = pool(data, lambda s: (q_group(s, ROB, cols), q_group(s, "B:none", cols), q_group(s, HAR, cols)), 2000)
        extra_h[lab] = pool(data, lambda s: (q_group(s, "H:full", cols), q_group(s, "H:asset", cols), q_group(s, HAR, cols)), 2000)
        extra_ba[lab] = pool(data, lambda s: (q_group(s, "B:asset", cols), q_group(s, "B:none", cols), q_group(s, HAR, cols)), 2000)
        extra_bf[lab] = pool(data, lambda s: (q_group(s, ROB, cols), q_group(s, "B:asset", cols), q_group(s, HAR, cols)), 2000)
        extra_ha[lab] = pool(data, lambda s: (q_group(s, "H:asset", cols), q_group(s, HAR, cols), q_group(s, HAR, cols)), 2000)
    pd.DataFrame([{"direction": k, **v} for k, v in extra.items()]).to_csv(OUT / "part2_rob_vs_best_h.csv", index=False)

    def drow(lab, ms):
        r = D.loc[lab]
        row = {"direction": lab, "q har": f"{r[f'q {HAR}']:.4f}"}
        for m in ms:
            row[f"{m.replace('ref:', '')} vs har %"] = cell(r[f"{m} vs har"], r[f"{m} vs har lo"], r[f"{m} vs har hi"], 1)
        row[f"r3_rob_slot vs {best_hq} %"] = pc(extra[lab], 1)
        return row

    out += ["## Part 2. Where the gain sits", "",
            f"q(u) = s/f - log(s/f) - 1 with s = u'Su, f = u'Fu, averaged over the test windows; directions from the training mean of each fold. "
            f"Best H rung by pooled Stein loss among the main rungs: `{best_h}`" + ("" if best_h == best_hq else f" (directional losses were stored for `{best_hq}`, used below)")
            + ". Columns: pooled relative difference of mean q against base_har_arith (percent, negative = lower loss; fold bootstrap, 2000 draws).", ""]
    grp = list(RANK_GROUPS) + ["eig all", "outright (mean of 18)", "pairs (mean)", "residual (mean of 18)"]
    out += ["### Groups, every rung", "", md(pd.DataFrame([drow(g, [ROB, "B:none", "B:scalar", "B:asset", "H:scalar", "H:asset", "H:full", "H:av_fc"]) for g in grp])), ""]
    out += ["### Groups: the steps of the slot factor, in percent of the mean q of base_har_arith in the group", "",
            md(pd.DataFrame([{"direction": g, "B: none -> full (r3_rob_slot - B:none)": pc(extra_b[g], 1), "B: none -> asset": pc(extra_ba[g], 1),
                                  "B: asset -> full": pc(extra_bf[g], 1), "H: none -> asset": pc(extra_ha[g], 1), "H: asset -> full": pc(extra_h[g], 1)} for g in grp])), ""]
    main_models = list(dict.fromkeys([best_hq, ROB]))
    out += ["### By rank of the eigenvectors of the training mean in correlation scale (1 = largest eigenvalue)", ""]
    ev_mean = np.mean([s.eigenvalues.mean(0) for s in data.values()], 0)
    rows = []
    for i in range(len(g_all["eig"])):
        row = drow(f"eig{i + 1}", main_models)
        row = {"direction": row.pop("direction"), "eigenvalue": f"{ev_mean[i]:.2f}", **row}
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]
    out += ["### Outright contracts (u = e_i)", "", md(pd.DataFrame([drow(lab, main_models) for lab in s0.labels if lab.startswith("out:")]
                                                                        + [drow("outright (mean of 18)", main_models)])), ""]
    out += ["### Hedged pairs (first leg long, second leg short at the minimum-variance ratio of the training mean)", "",
            md(pd.DataFrame([drow(lab, main_models) for lab in s0.labels if lab.startswith("pair:")] + [drow("pairs (mean)", main_models)])), ""]
    out += ["### Each asset hedged with all the others (u proportional to the i-th column of the inverse training mean)", "",
            md(pd.DataFrame([drow(lab, main_models) for lab in s0.labels if lab.startswith("res:")] + [drow("residual (mean of 18)", main_models)])), ""]

    slots = slot_table(data, best_hq)
    slots.to_csv(OUT / "part2_slots.csv", index=False)
    out += ["### By time-of-day slot", "",
            "Relative Stein loss difference in the windows of the slot (percent, fold bootstrap). |log K|: affine-invariant distance of the slot factor from "
            "the identity in the frame in which it is applied, with its three orthogonal parts (squares add up): level (|tr log K| / sqrt n), trace-free "
            "diagonal of log K, off-diagonal of log K. d(none, full): affine-invariant distance between the base forecast and the corrected one in asset "
            "coordinates before any scalar step, and the lengths of the three legs base -> level changed -> variances of the corrected forecast with the "
            "correlations of the base -> corrected forecast. Means over the test windows.", ""]
    rows = []
    for r in slots.to_dict("records"):
        row = {"series": r["config"], "slot": r["slot"], "windows": r["windows"], "Stein har": f"{r['stein base_har_arith']:.3f}"}
        for lab in ("r3_rob_slot vs base_har_arith", "B: none -> full", "B: none -> asset", "H: none -> full", "H: none -> asset"):
            row[lab + " %"] = cell(r[lab], r[lab + " lo"], r[lab + " hi"], 1)
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]
    for tag, title in (("B", "base B (frame of the alignment)"), ("H", "base H (frame of the alignment)")):
        rows = []
        for r in slots.to_dict("records"):
            rows.append({"series": r["config"], "slot": r["slot"], "|log K|": f"{r[f'{tag} |log K|']:.3f}", "level": f"{r[f'{tag} |log K| level']:.3f}",
                         "diagonal": f"{r[f'{tag} |log K| diag']:.3f}", "off-diagonal": f"{r[f'{tag} |log K| offdiag']:.3f}",
                         "share of |log K|^2 off-diagonal %": f"{100 * (r[f'{tag} |log K| offdiag'] / r[f'{tag} |log K|']) ** 2:.0f}",
                         "d(none, full)": f"{r[f'{tag} d(none, full)']:.3f}", "leg level": f"{r[f'{tag} leg level']:.3f}",
                         "leg variances": f"{r[f'{tag} leg variances']:.3f}", "leg correlations": f"{r[f'{tag} leg rest']:.3f}"})
        out += [f"Size of the factor, {title}", "", md(pd.DataFrame(rows)), ""]
    rows = []
    for tag in ("B", "H"):
        cols = [f"{tag} |log K|", f"{tag} |log K| level", f"{tag} |log K| diag", f"{tag} |log K| offdiag", f"{tag} d(none, full)", f"{tag} leg level",
                f"{tag} leg variances", f"{tag} leg rest"]
        v = slots[cols].mean(0).to_numpy()
        rows.append({"base": tag, "|log K|": f"{v[0]:.3f}", "level": f"{v[1]:.3f}", "diagonal": f"{v[2]:.3f}", "off-diagonal": f"{v[3]:.3f}",
                     "d(none, full)": f"{v[4]:.3f}", "leg level": f"{v[5]:.3f}", "leg variances": f"{v[6]:.3f}", "leg correlations": f"{v[7]:.3f}"})
    out += ["Mean over the 18 slots of the four series", "", md(pd.DataFrame(rows)), ""]

    # ---- checks
    out += ["## Checks", ""]
    rows = []
    for s in data.values():
        ch = s.meta["checks_max_over_folds"]
        rows.append({"series": s.name, "test windows": s.n_test, "folds": len(s.fold_ids),
                     "B:full vs frozen r3_rob_slot file (max rel diff)": f"{ch['B:full_vs_frozen_file_rel']:.1e}",
                     "same, affine-invariant distance": f"{ch['B:full_vs_frozen_file_airm']:.1e}",
                     "H:none vs frozen base_har_arith file (max rel diff)": f"{ch['H:none_vs_frozen_file_rel']:.1e}",
                     "forecasts replaced by the last matrix": sum(sum(d.values()) for d in s.meta["replaced_by_last_matrix"]),
                     "scalar-step half-life of B:full = frozen": s.meta["kappa_half_life_per_fold"]["B:full"] == s.meta["frozen_bank_half_life_per_fold"]})
    out += [md(pd.DataFrame(rows)), ""]
    (OUT / "TABLES.md").write_text("\n".join(out))
    (OUT / "report.json").write_text(json.dumps({"configs": cfgs, "best_h": best_h, "best_h_part2": best_hq}, indent=1))
    print(f"written {OUT / 'TABLES.md'}; best H rung {best_h}", flush=True)


if __name__ == "__main__":
    main()
