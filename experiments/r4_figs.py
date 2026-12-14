"""Forest plot of the test of the filter bank on the fresh periods: report/fig/r4_forest.pdf and a png copy
results/r4_final/fig/r4_forest.png (6.5 in wide, 8 pt, no title).

    python3 -m experiments.r4_figs

Reads results/r4_final/HEADLINE.csv (experiments/r4_test.py; periods f1, f2; bars and ticks) and, when it exists,
results/r6_final/HEADLINE.csv (the three early periods on repaired bars, h1, h2, h3; bars only; same layout). The
run on the faulty bars, results/r5_final/HEADLINE.csv, is not read. Period codes, their years and the series of a
period are taken from the files (a series is <period>_<suffix>, suffixes in SERIES), so any prefix works. Every
plotted value (point and 95% interval of the Stein-loss difference in percent, set "primary, all roots") and every
period label (column `years`) comes from those files; nothing is typed in. Three panels share the rows: the filter
bank against the classical HAR, against the geometric variant of the HAR and against the first geometric design.
Rows: the series of a period, then the period pooled; last the pool of all series (the first file's pooled row when
it is alone; the second file's pool over all the periods shown when it has one, set "five periods ... primary, all
roots ...", with the number of series of that row in the label; otherwise each file's pooled row under its own span
of years). A filled marker has an interval that excludes zero.

The second file's pooled set repeats the per-series and per-period figures of the first file's periods; the script
prints the largest difference between the two files on those (the figure shows the first file's).

Options for a dry run on other files: --first, --second, --pdf, --png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIRST, SECOND = ROOT / "results" / "r4_final" / "HEADLINE.csv", ROOT / "results" / "r6_final" / "HEADLINE.csv"
PDF, PNG = ROOT / "report" / "fig" / "r4_forest.pdf", ROOT / "results" / "r4_final" / "fig" / "r4_forest.png"

SET, STAT = "primary, all roots", "stein"
# panels: comparison key of the csv, panel label
PANELS = (("r3_rob_slot vs har_matrix", "(a) against the\nclassical HAR"),
          ("r3_rob_slot vs har_geocorr", "(b) against the geometric\nvariant of the HAR"),
          ("r3_rob_slot vs fin_riem_ar_xs", "(c) against the first\ngeometric design"))
# series = <period>_<suffix>; the order here is the order of the rows inside a period (half = 140 minutes)
SERIES = {"half": "bars, 140 min", "w70": "bars, 70 min", "tick_half": "ticks, 140 min", "tick_w70": "ticks, 70 min",
          "tick_w35": "ticks, 35 min"}
DARK, ACCENT, GREY = "0.2", "#b2182b", "0.45"
WIDTH, ROW_IN, MARGIN_IN, MAX_HEIGHT = 6.5, 0.158, 0.83, 4.6   # inches: width, one row, panel labels + x axis, cap
GROUP_ROW = 0.75   # height of a period label row, in rows
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
DASH, INDENT = "\u2013", "   "


def years(text: str) -> tuple[str, str]:
    """('2018', '2020') of '2018-11 to 2020-10'."""
    a, b = text.split(" to ")
    return a.split("-")[0], b.split("-")[0]


def span(a: str, b: str) -> str:
    """'2018-20' of ('2018', '2020'), with an en dash."""
    return f"{a}{DASH}{b[len(b) // 2:]}"


class Head:
    """One HEADLINE.csv: the figures of one set for the panel comparisons."""

    def __init__(self, path: Path):
        d = pd.read_csv(path, dtype={"years": str}, keep_default_na=False)
        self.d = d[(d.statistic == STAT) & d.comparison.isin([c for c, _ in PANELS])]
        self.path = path

    def sets(self) -> list:
        return list(dict.fromkeys(self.d.set))

    def get(self, comparison: str, kind: str, scope: str, which: str = SET) -> tuple | None:
        d = self.d
        r = d[(d.set == which) & (d.comparison == comparison) & (d.scope_kind == kind) & (d.scope == scope)]
        assert len(r) <= 1, f"{self.path}: {len(r)} rows for {which} | {comparison} | {kind} | {scope}"
        return None if r.empty else tuple(float(r.iloc[0][c]) for c in ("point_pct", "lo_pct", "hi_pct"))

    def n_series(self, kind: str, scope: str, which: str = SET) -> int:
        d = self.d
        r = d[(d.set == which) & (d.scope_kind == kind) & (d.scope == scope)]
        n = set(int(x) for x in r.n_series)
        assert len(n) == 1, f"{self.path}: n_series of {which} | {kind} | {scope}: {sorted(n)}"
        return n.pop()

    def scopes(self, kind: str, which: str = SET) -> list:
        d = self.d
        return list(dict.fromkeys(d[(d.set == which) & (d.scope_kind == kind)].scope))

    def periods(self, which: str = SET) -> dict:
        """period code -> (first year, last year), in the order of the file."""
        r = self.d[(self.d.set == which) & (self.d.scope_kind == "period")]
        return {p: years(y) for p, y in dict(zip(r.scope, r.years)).items()}

    def series(self, period: str) -> list:
        r = self.d[(self.d.set == SET) & (self.d.scope_kind == "series")]
        have = set(r.scope)
        other = sorted(s for s in have if s.split("_")[0] == period and s[len(period) + 1:] not in SERIES)
        assert not other, f"{self.path}: series without a label: {other}"
        return [(f"{period}_{k}", lab) for k, lab in SERIES.items() if f"{period}_{k}" in have]

    def span(self) -> str:
        ys = list(self.periods().values())
        return span(min(a for a, _ in ys), max(b for _, b in ys))


def wide_set(heads: list) -> str | None:
    """The set of the last file that pools every period shown ("five periods ..., primary, all roots (...)"), if any."""
    if len(heads) == 1:
        return None
    shown = {p for h in heads for p in h.periods()}
    wide = [s for s in heads[-1].sets() if SET in s and s != SET and shown <= set(heads[-1].periods(s))]
    return wide[0] if wide else None


def repeated(heads: list) -> str:
    """Largest difference between the first file and the last file's pooled set on the per-series and per-period
    figures (point and both ends of the interval) of the first file's periods, for the panel comparisons."""
    wide = wide_set(heads)
    if wide is None:
        return "no pooled set in a second file: nothing to compare"
    a, b = heads[0], heads[-1]
    diffs, missing = [], []
    for comp, _ in PANELS:
        for kind in ("series", "period"):
            for sc in a.scopes(kind):
                x, y = a.get(comp, kind, sc), b.get(comp, kind, sc, wide)
                if x is None or y is None:
                    missing.append(f"{comp} | {sc}")
                    continue
                diffs += [(abs(u - v), comp, sc, c, u, v) for u, v, c in zip(x, y, ("point_pct", "lo_pct", "hi_pct"))]
    d = max(diffs)
    pt = max(x for x in diffs if x[3] == "point_pct")
    if not d[0] and not missing:
        return (f"{len(diffs)} values of {a.path.parent.name} (per series and per period; point, lower, upper) against '{wide}' of "
                f"{b.path.parent.name}: largest absolute difference {d[0]:.4f}, all equal")
    return (f"{len(diffs)} values of {a.path.parent.name} (per series and per period) against '{wide}' of {b.path.parent.name}: "
            f"largest absolute difference {d[0]:.4f} ({d[1]} | {d[2]} | {d[3]}: {d[4]} against {d[5]}); "
            f"largest on the points alone {pt[0]:.4f} ({pt[1]} | {pt[2]}: {pt[4]} against {pt[5]}); "
            f"{sum(x[0] > 0 for x in diffs)} values differ" + (f"; MISSING in the second file: {missing}" if missing else ""))


def rows(heads: list) -> list:
    """Rows top to bottom: dicts with kind (group, series, pooled), label and the lookup of the figure."""
    out, per = [], []
    for h in heads:
        per += [(ys, p, h) for p, ys in h.periods().items()]
    for ys, p, h in sorted(per, key=lambda x: x[0], reverse=True):   # latest period first
        out.append({"kind": "group", "label": span(*ys)})
        out += [{"kind": "series", "label": INDENT + lab, "src": (h, "series", s, SET)} for s, lab in h.series(p)]
        out.append({"kind": "pooled", "label": INDENT + f"{span(*ys)} pooled", "src": (h, "period", p, SET), "last": True})
    wide = wide_set(heads)
    if len(heads) == 1:
        out.append({"kind": "pooled", "label": "All series pooled", "src": (heads[0], "pooled", "pooled", SET)})
    elif wide:
        k, shown = heads[-1].n_series("pooled", "pooled", wide), sum(r["kind"] == "series" for r in out)
        assert k == shown, f"{wide}: pools {k} series, the figure shows {shown}"
        out.append({"kind": "pooled", "label": f"All {WORDS[k] if k < len(WORDS) else k} series pooled",
                    "src": (heads[-1], "pooled", "pooled", wide)})
    else:
        out += [{"kind": "pooled", "label": f"{h.span()} pooled", "src": (h, "pooled", "pooled", SET)} for h in heads]
    return out


def figure(heads: list):
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "pdf.fonttype": 42})
    rs = rows(heads)
    # row centres; a period label row is lower than a data row
    hs = [GROUP_ROW if r["kind"] == "group" else 1.0 for r in rs]
    ys = [sum(hs[:i]) + h / 2 for i, h in enumerate(hs)]
    n = sum(hs)
    height = min(MARGIN_IN + ROW_IN * n, MAX_HEIGHT)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(WIDTH, height), sharex=True, sharey=True)
    seen = []
    for ax, (comp, title) in zip(axes, PANELS):
        ax.axvline(0, color="0.5", lw=0.6, zorder=1)
        for y, r in zip(ys, rs):
            if r.get("last"):   # light separator under a period
                ax.axhline(y + 0.5, color="0.85", lw=0.5, zorder=0)
            x = r["src"][0].get(comp, *r["src"][1:]) if "src" in r else None
            if x is None:
                continue
            pt, lo, hi = x
            pooled, solid = r["kind"] == "pooled", not lo <= 0 <= hi
            col = ACCENT if pooled else DARK
            ax.plot([lo, hi], [y, y], color=col, lw=1.4 if pooled else 0.9, solid_capstyle="butt", zorder=2)
            ax.plot([pt], [y], "D" if pooled else "o", ms=4.6 if pooled else 3.4, mfc=col if solid else "white", mec=col,
                    mew=1.0 if pooled else 0.8, zorder=3)
            seen.append((title.split()[0], r["label"].strip(), pt, lo, hi, "filled" if solid else "hollow"))
        ax.set_title(title, loc="left", pad=4)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.5, width=0.5)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.margins(x=0.06)
    ax = axes[0]
    ax.set_ylim(n + 0.1, -0.1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rs], ha="left")
    for t, r in zip(ax.get_yticklabels(), rs):
        if r["kind"] == "pooled":
            t.set_fontweight("bold")
            t.set_color(ACCENT)
        elif r["kind"] == "group":
            t.set_fontstyle("italic")
            t.set_color(GREY)
    # left-aligned labels: the pad of the ticks is the widest label
    fig.canvas.draw()
    w = max(t.get_window_extent().width for t in ax.get_yticklabels())
    ax.tick_params(axis="y", pad=w * 72 / fig.dpi + 3)
    lab = fig.supxlabel("Stein loss difference (%); negative = filter bank better", fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=0.9)
    lab.set_x((axes[0].get_position().x0 + axes[-1].get_position().x1) / 2)
    return fig, seen, height


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=Path, default=FIRST)
    ap.add_argument("--second", type=Path, default=SECOND, help="included when the file exists")
    ap.add_argument("--pdf", type=Path, default=PDF)
    ap.add_argument("--png", type=Path, default=PNG)
    args = ap.parse_args()
    assert args.first.exists(), f"missing {args.first}"
    heads = [Head(args.first)]
    if args.second.exists() and args.second.stat().st_size:
        h = Head(args.second)
        if h.periods():   # a second file with no row of the primary set yet is left out
            heads.append(h)
        else:
            print(f"left out (no period row of the set '{SET}'): {args.second}")
    fig, seen, height = figure(heads)
    for p, kw in ((args.pdf, {}), (args.png, {"dpi": 200})):
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, **kw)
    plt.close(fig)
    print("read:", ", ".join(str(h.path) for h in heads))
    print(pd.DataFrame(seen, columns=["panel", "row", "point", "lo", "hi", "marker"]).to_string(index=False))
    print("first file's periods repeated in the second file:", repeated(heads))
    print(f"written ({WIDTH} x {height:.2f} in):", args.pdf, args.png)


if __name__ == "__main__":
    main()
