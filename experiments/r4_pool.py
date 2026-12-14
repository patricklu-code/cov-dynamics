"""r4_pool: pooled tables over output folders of experiments.r4_final, from the per-fold csv files only (A17).

    py -m experiments.r4_pool --folders results/r4_final/f1_bars results/r4_final/f2_bars --out results/r4_final/pool_bars
                              [--only <run> ...] [--title "..."]
    py -m experiments.r4_pool --last results/r4_final/f1_bars [...]        # writes <run>/folds_last.csv, see below
    py -m experiments.r4_pool --check results/r4_final/f1_bars [--only ..] # against comparisons_<all|xHG>.csv of that call

A folder is the output of one call of the frozen scorer (results/r4_final/<period>/, renamed): one subfolder per run
(`<series>` = all roots, `<series>_xHG` = the side run without copper) with `folds.csv` (statistic, model, fold,
first_date, last_date, n, mean). Nothing else is read for the tables: no window, no forecast, no realised matrix.

Pooling, as in the frozen scorer (experiments.r4_final.pooled) and in round three: for series s and test block f,
    rel[s][f] = (mean of A over the block - mean of B over the block) / (mean of the reference over the series),
reference = B (a relative difference) or har_matrix (a step); the series mean is rebuilt from the block means and
their window counts. Pooled figure = mean over blocks, then over series; 95% interval from 5000 resamples of the
blocks, jointly for the series that have the same blocks (same period), with experiments.r3_test_score.
pooled_by_calendar and its seed. Series of different periods are resampled independently. A single series: the same
with its own blocks (the csv files hold no windows, so the per-series intervals here are block resamples, not the
circular window bootstrap of the per-call summaries).

`--last` is the one step that reads something else: it writes `<run>/folds_last.csv` (the Stein loss of every model
per block on the last window of the session and on the other windows; same columns) from `<run>/windows.npz`, which
the scorer wrote; the frozen scorer puts that split in its summary but not in folds.csv. Intraday runs only.

Outputs in --out: pool.md (all roots, then the side run), pool.csv (every figure), block_rel.csv (the relative loss
of every block, per series, for the comparisons below).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.r3_test_score import POOL_BOOT, pooled_by_calendar
from experiments.r4_final import BANK, BANK0, HARS, MATRIX, Q_GROUPS, STEPS, cell, md, pc   # names and formatting only
from spdcov.data import ROOT

GEO, WINS, FIN = "har_geocorr", "har_wins99", "fin_riem_ar_xs"
# the comparisons of A17 (A against B) and those of the frozen summary that go with them
COMPARISONS = ((BANK, MATRIX), (BANK, WINS), (BANK, GEO), (BANK, FIN), (BANK, "har_arith"), (BANK0, MATRIX), (BANK, BANK0),
               ("H:full", "H:asset"), (BANK, "B:asset"), ("B:full_chol", BANK), (FIN, MATRIX), ("H:asset", MATRIX), ("H:full", MATRIX),
               ("r3_avg", BANK), ("r3_avg", MATRIX))
HEDGE_MODELS = (GEO, MATRIX, WINS, "ewma", "persistence", BANK0, BANK, "H:asset", "H:full", FIN, "r3_avg", "ref:static", "ref:oracle")
HEDGE_STATS = (("hedge|residual", "hedged with all others"), ("hedge|pairs", "pairs"), ("hedge|minvar", "min-variance"))
LAST_STATS = ("stein|last window", "stein|other windows")
COVID = ("2020-02-24", "2020-04-30")          # prediction 7 of A17


class FoldRun:
    """The block means of one run (one series, all roots or without copper)."""

    def __init__(self, path: Path):
        self.path, self.name = path, path.name
        self.side = "xHG" if self.name.endswith("_xHG") else "all"
        self.series = self.name[:-4] if self.side == "xHG" else self.name
        self.period = self.series.split("_")[0]
        df = pd.read_csv(path / "folds.csv")
        if (path / "folds_last.csv").exists():
            df = pd.concat([df, pd.read_csv(path / "folds_last.csv")], ignore_index=True)
        one = df[(df["statistic"] == "stein") & (df["model"] == MATRIX)].sort_values("fold")
        self.fold_ids = [int(x) for x in one["fold"]]
        self.fold_dates = tuple(zip(one["first_date"].astype(str), one["last_date"].astype(str)))
        self.n_test = int(one["n"].sum())
        self.mean, self.w = {}, {}
        for (st, m), g in df.groupby(["statistic", "model"], sort=False):
            g = g.sort_values("fold")
            assert [int(x) for x in g["fold"]] == self.fold_ids, (self.name, st, m)
            self.mean[st, m], self.w[st, m] = g["mean"].to_numpy(float), g["n"].to_numpy(float)
        self.models = [m for (st, m) in self.mean if st == "stein"]

    def has(self, st: str, *models) -> bool:
        return all((st, m) in self.mean for m in models if m is not None)

    def series_mean(self, st: str, m: str) -> float:
        w = self.w[st, m]
        return float(np.nansum(self.mean[st, m] * w) / w.sum())

    def fold_rel(self, st: str, a: str, b: str, ref: str | None = None) -> np.ndarray:
        return (self.mean[st, a] - self.mean[st, b]) / self.series_mean(st, b if ref is None else ref)

    def block_ratio(self, st: str, a: str, b: str) -> np.ndarray:
        return self.mean[st, a] / self.mean[st, b] - 1.0


def read(folders: list, only: list | None = None) -> dict:
    """{"all": [FoldRun ...], "xHG": [...]} in the order of the folders, runs by name inside a folder."""
    runs = {"all": [], "xHG": []}
    for f in folders:
        f = Path(f)
        for p in sorted(q.parent for q in f.glob("*/folds.csv")):
            r = FoldRun(p)
            if only is None or r.series in only or r.name in only:
                runs[r.side].append(r)
    return runs


def pooled(runs: list, st: str, a: str, b: str, ref: str | None = None) -> dict | None:
    rel, cal, keys = [], [], {}
    for s in runs:
        if s.has(st, a, b, ref):
            rel.append(s.fold_rel(st, a, b, ref))
            cal.append(keys.setdefault(s.fold_dates, len(keys)))
    if not rel:
        return None
    out = pooled_by_calendar(rel, cal, POOL_BOOT)
    out.update({"n_series": len(rel), "folds": int(sum(len(r) for r in rel)), "calendars": len(keys)})
    return out


def scopes(runs: list, series: bool = True) -> dict:
    """pooled, then every period (when there are several), then every series."""
    out = {"pooled": runs}
    periods = list(dict.fromkeys(r.period for r in runs))
    if len(periods) > 1:
        out.update({p: [r for r in runs if r.period == p] for p in periods})
    if series and len(runs) > 1:
        out.update({r.name: [r] for r in runs})
    return out


class Tables:
    """Builds the markdown tables for one list of runs and keeps every figure (records)."""

    def __init__(self, runs: list, side: str):
        self.runs, self.side, self.rec = runs, side, []
        self.models = [m for m in runs[0].models if all(m in r.models for r in runs)]
        self.optional = [m for m in dict.fromkeys(m for r in runs for m in r.models) if m not in self.models]

    def p(self, scope: str, runs: list, st: str, a: str, b: str, ref: str | None = None) -> dict | None:
        x = pooled(runs, st, a, b, ref)
        if x is not None:
            self.rec.append({"side": self.side, "scope": scope, "statistic": st, "a": a, "b": b, "ref": ref or b, **x})
        return x

    def by_scope(self, rows: list, d: int = 2, first: str = "A vs B", series: bool = True) -> str:
        """rows: (label, statistic, a, b, ref). One column per scope."""
        out = []
        for lab, st, a, b, ref in rows:
            row = {first: lab}
            for sc, rs in scopes(self.runs, series).items():
                row[sc] = pc(self.p(sc, rs, st, a, b, ref), d)
            out.append(row)
        return md(pd.DataFrame(out))

    def against(self, ref: str, st: str = "stein", d: int = 2) -> str:
        return self.by_scope([(m, st, m, ref, None) for m in self.models + self.optional if m != ref], d, "model")

    def levels(self, st: str = "stein") -> str:
        rows = []
        for m in self.models + self.optional:
            row = {"model": m}
            for r in self.runs:
                row[r.name] = f"{r.series_mean(st, m):.4f}" if r.has(st, m) else ""
            rows.append(row)
        return md(pd.DataFrame(rows))

    def steps(self) -> str:
        return self.by_scope([(lab, "stein", a, b, MATRIX) for lab, a, b in STEPS], 2, "step")

    def groups(self, scope: str, runs: list) -> str:
        rows = []
        for a, b in COMPARISONS:
            row = {"A vs B": f"{a} vs {b}"}
            for st in ("stein", "frobenius") + tuple(f"q|{g}" for g in Q_GROUPS):
                row[st[2:] if st.startswith("q|") else st] = pc(self.p(scope, runs, st, a, b), 1)
            if any(v for k, v in row.items() if k != "A vs B"):
                rows.append(row)
        return md(pd.DataFrame(rows))

    def hedges(self, scope: str, runs: list) -> str:
        rows = []
        for m in HEDGE_MODELS:
            use = [r for r in runs if r.has("hedge|residual", m)]
            if not use:
                continue
            row = {"model": m + ("" if len(use) == len(runs) else f" ({len(use)} of {len(runs)} series)")}
            for st, lab in HEDGE_STATS:
                u = [r for r in use if r.has(st, m)]
                row[f"{lab}: " + ("share left" if st != "hedge|minvar" else "realised variance")] = f"{np.mean([r.series_mean(st, m) for r in u]):.4f}" if u else ""
                row[f"{lab}: vs {GEO} %"] = "" if m == GEO else pc(self.p(scope, runs, st, m, GEO), 1)
            rows.append(row)
        return md(pd.DataFrame(rows))

    def last(self) -> str | None:
        runs = [r for r in self.runs if r.has(LAST_STATS[0], MATRIX)]
        if not runs:
            return None
        rows = []
        for a, b in COMPARISONS:
            row = {"A vs B": f"{a} vs {b}"}
            for sc, rs in scopes(runs, False).items():
                for st in LAST_STATS:
                    row[f"{sc}: {st[6:]}"] = pc(self.p(sc, rs, st, a, b), 1)
            if any(v for k, v in row.items() if k != "A vs B"):
                rows.append(row)
        return md(pd.DataFrame(rows))

    def blocks(self, a: str, b: str, st: str = "stein") -> tuple[str, pd.DataFrame]:
        """The relative loss of every block (mean of A in the block / mean of B in the block - 1), per period."""
        text, frames = [], []
        for per in dict.fromkeys(r.period for r in self.runs):
            runs = [r for r in self.runs if r.period == per and r.has(st, a, b)]
            for dates in dict.fromkeys(r.fold_dates for r in runs):
                rs = [r for r in runs if r.fold_dates == dates]
                x = np.stack([r.block_ratio(st, a, b) for r in rs])
                rows = []
                for j, (d0, d1) in enumerate(dates):
                    row = {"block": rs[0].fold_ids[j], "first day": d0, "last day": d1, "windows (first series)": int(rs[0].w[st, a][j]),
                           "2020-02-24..04-30": "yes" if (d0 <= COVID[1] and d1 >= COVID[0]) else ""}
                    row.update({r.name: cell(x[i, j], d=1) for i, r in enumerate(rs)})
                    row["mean of series"] = cell(x[:, j].mean(), d=1)
                    rows.append(row)
                    for i, r in enumerate(rs):
                        frames.append({"side": self.side, "period": per, "series": r.name, "statistic": st, "a": a, "b": b, "fold": rs[0].fold_ids[j],
                                       "first_date": d0, "last_date": d1, "covid": bool(d0 <= COVID[1] and d1 >= COVID[0]),
                                       "block_ratio_minus_1": x[i, j], "fold_rel": r.fold_rel(st, a, b)[j]})
                text += [f"Period {per}, {a} against {b} ({st}), percent, per test block:", "", md(pd.DataFrame(rows)), ""]
        return "\n".join(text), pd.DataFrame(frames)

    def everything(self, title: str) -> list:
        runs = self.runs
        out = [f"## {title}: " + ", ".join(r.name for r in runs), "",
               f"{len(runs)} series, {sum(len(r.fold_ids) for r in runs)} test blocks, {sum(r.n_test for r in runs)} test windows. Percent; negative = A "
               "lower (better); brackets: 95% interval from 5000 resamples of the test blocks (jointly inside a period).", ""]
        for ref in HARS:
            out += [f"### Every model against `{ref}` (Stein loss)", "", self.against(ref), ""]
        out += [f"### Every model against `{MATRIX}` (Frobenius loss, secondary)", "", self.against(MATRIX, "frobenius", 1), ""]
        out += ["### Mean Stein loss per series", "", self.levels(), ""]
        out += ["### Steps of the two ladders (later rung minus earlier rung, percent of the Stein loss of har_matrix)", "", self.steps(), ""]
        for sc, rs in scopes(runs, False).items():
            out += [f"### Losses and directional loss q by group, {sc} (relative difference A against B, %)", "", self.groups(sc, rs), ""]
        for sc, rs in scopes(runs, False).items():
            out += [f"### Hedges chosen by the model, {sc}", "",
                    "Share left: realised variance of the hedged position / realised variance of the asset (first leg for pairs), mean over "
                    "assets (pairs) and series. The calibration ratios are in the per-call summaries.", "", self.hedges(sc, rs), ""]
        t = self.last()
        if t:
            out += ["### Last window of the session against the other windows (Stein, relative difference A against B, %)", "", t, ""]
        text, _ = self.blocks(BANK, MATRIX)
        out += [f"### Relative loss of `{BANK}` against `{MATRIX}` per test block", "", text]
        return out


def make_last(folder: Path) -> None:
    for p in sorted(q.parent for q in Path(folder).glob("*/windows.npz")):
        meta = json.loads((p / "meta.json").read_text())
        per_day = int(meta["per_day"])
        if per_day < 2:
            continue
        z = np.load(p / "windows.npz", allow_pickle=False)
        fold, slot, date, names, stein = z["fold"], z["slot"], z["date"], [str(x) for x in z["names"]], z["stein"]
        rows = []
        for lab, mask in zip(LAST_STATS, (slot == per_day - 1, slot != per_day - 1)):
            for f in sorted(set(fold.tolist())):
                pos = np.flatnonzero(fold == f)
                sel = pos[mask[pos]]
                for j, m in enumerate(names):
                    rows.append({"statistic": lab, "model": m, "fold": f, "first_date": str(date[pos[0]]), "last_date": str(date[pos[-1]]),
                                 "n": len(sel), "mean": float(stein[j][sel].mean())})
        pd.DataFrame(rows).to_csv(p / "folds_last.csv", index=False)
        print(f"written {p / 'folds_last.csv'}", flush=True)


def check(folder: Path, only: list | None) -> None:
    """The pooled figures rebuilt from folds.csv against comparisons_<tag>.csv of the scorer's own call."""
    runs = read([folder], only)
    steps = {lab: (a, b) for lab, a, b in STEPS}
    worst = (0.0, None)
    n = 0
    for tag in ("all", "xHG"):
        p = Path(folder) / f"comparisons_{tag}.csv"
        if not p.exists() or not runs[tag]:
            continue
        df = pd.read_csv(p)
        for row in df[df["scope"] == "pooled"].itertuples():
            comp, st = row.comparison, row.statistic
            ref = None
            if st == "stein step":
                (a, b), st, ref = steps[comp], "stein", MATRIX
            else:
                a, b = comp.split(" vs ")
                st = {"stein, last window": LAST_STATS[0], "stein, other windows": LAST_STATS[1]}.get(st, st)
            if "har_best" in (a, b):
                continue
            x = pooled(runs[tag], st, a, b, ref)
            if x is None:
                continue
            d = max(abs(x["mean"] - row.mean), abs(x["lo"] - row.lo), abs(x["hi"] - row.hi))
            n += 1
            if d > worst[0]:
                worst = (d, f"{tag}|{comp}|{row.statistic}")
    print(f"{folder}: {n} pooled figures of the scorer rebuilt from folds.csv, largest absolute difference {worst[0]:.2e} ({worst[1]})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", nargs="+", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--title", default="Pooled")
    ap.add_argument("--last", nargs="+", default=[])
    ap.add_argument("--check", nargs="+", default=[])
    args = ap.parse_args()
    for f in args.last:
        make_last(ROOT / f)
    for f in args.check:
        check(ROOT / f, args.only)
    if not args.folders:
        return
    runs = read([ROOT / f for f in args.folders], args.only)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# {args.title}", "", "Folders: " + ", ".join(args.folders) + ". From the per-fold csv files of the frozen scorer only "
             "(experiments/r4_pool.py).", ""]
    rec, blocks = [], []
    for side, title in (("all", "All roots"), ("xHG", "Side run without copper")):
        if not runs[side]:
            continue
        t = Tables(runs[side], side)
        lines += t.everything(title)
        for a, b in COMPARISONS:
            blocks.append(t.blocks(a, b)[1])
        rec += t.rec
    (out / "pool.md").write_text("\n".join(lines) + "\n")
    pd.DataFrame(rec).drop_duplicates(["side", "scope", "statistic", "a", "b", "ref"]).to_csv(out / "pool.csv", index=False)
    pd.concat(blocks, ignore_index=True).to_csv(out / "block_rel.csv", index=False)
    print(f"written {out / 'pool.md'} ({len(rec)} figures)", flush=True)


if __name__ == "__main__":
    main()
