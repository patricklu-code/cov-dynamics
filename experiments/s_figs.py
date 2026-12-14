"""Forest plot of the frozen models on the eleven sector funds (plan amendment A22, Part 1): report/fig/s_forest.pdf
and a png copy results/s_final/fig/s_forest.png (6.5 in wide, 8 pt, no title), in the style of experiments/r4_figs.py.

    python3 -m experiments.s_figs

Reads results/s_final/HEADLINE.csv (experiments/s_test.py; set "primary, all roots", Stein loss) and
results/s_final/corr/HEADLINE_CORR.csv (experiments/s_corr.py; squared error of the Fisher transform of the average
correlation of the sectors). Every plotted value (point and 95% interval of a relative difference in percent) and
every period label (column `years`) comes from those two files; nothing is typed in. Three panels share the rows:
the filter bank against the classical HAR in Stein loss, against the first geometric design in Stein loss, and
against the classical HAR in the error of the average correlation. Rows: the four periods, latest first (each is
one series, scored once), then the four pooled. A filled marker has an interval that excludes zero.

The script stops when the two files disagree on the periods, their years or the number of test blocks.

Options for a dry run on other files: --head, --corr, --pdf, --png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HEAD = ROOT / "results" / "s_final" / "HEADLINE.csv"
CORR = ROOT / "results" / "s_final" / "corr" / "HEADLINE_CORR.csv"
PDF, PNG = ROOT / "report" / "fig" / "s_forest.pdf", ROOT / "results" / "s_final" / "fig" / "s_forest.png"

SET = "primary, all roots"   # the set read from HEADLINE.csv; HEADLINE_CORR.csv must hold one set only
BANK, HAR, FIRST = "r3_rob_slot", "har_matrix", "fin_riem_ar_xs"
# panels: file (head or corr), statistic, model, model it is compared with, panel label
PANELS = (("head", "stein", BANK, HAR, "(a) Stein loss, against\nthe classical HAR"),
          ("head", "stein", BANK, FIRST, "(b) Stein loss, against\nthe design of Section 3"),
          ("corr", "avgcorr|fisher_se", BANK, HAR, "(c) correlation error,\nagainst the classical HAR"))
DARK, ACCENT = "0.2", "#b2182b"
WIDTH, ROW_IN, MARGIN_IN = 6.5, 0.19, 0.83   # inches: width, one row, panel labels + x axis
WORDS = "zero one two three four five six seven eight nine ten".split()
DASH = "\u2013"


def years(text: str) -> tuple[str, str]:
    """('2018', '2020') of '2018-11 to 2020-10'."""
    a, b = text.split(" to ")
    return a.split("-")[0], b.split("-")[0]


def span(a: str, b: str) -> str:
    """'2018-20' of ('2018', '2020'), with an en dash."""
    return f"{a}{DASH}{b[len(b) // 2:]}"


class Head:
    """One csv in the layout of HEADLINE.csv, one set of it."""

    def __init__(self, path: Path, which: str | None = None):
        d = pd.read_csv(path, dtype={"years": str}, keep_default_na=False)
        sets = list(dict.fromkeys(d.set))
        if which is None:
            assert len(sets) == 1, f"{path}: {len(sets)} sets, expected one: {sets}"
        else:
            assert which in sets, f"{path}: no set '{which}' (has {sets})"
            d = d[d.set == which]
        self.d, self.path = d, path

    def panel(self, statistic: str, a: str, b: str) -> dict:
        """Periods (code -> years), the figure of each period and of the pool, for model a against model b."""
        d = self.d
        r = d[(d.statistic == statistic) & (d.a == a) & (d.b == b) & (d.relative_to == b)]
        what = f"{self.path}: {statistic} | {a} vs {b}"
        per, pool = r[r.scope_kind == "period"], r[r.scope_kind == "pooled"]
        assert len(per) and not per.scope.duplicated().any(), f"{what}: period rows {list(per.scope)}"
        assert len(pool) == 1, f"{what}: {len(pool)} pooled rows"
        val = lambda row: tuple(float(row[c]) for c in ("point_pct", "lo_pct", "hi_pct"))
        out = {"periods": {x.scope: years(x.years) for x in per.itertuples()},
               "blocks": {x.scope: int(x.n_blocks) for x in per.itertuples()},
               "values": {row["scope"]: val(row) for _, row in per.iterrows()},
               "n_series": int(pool.iloc[0].n_series), "n_blocks": int(pool.iloc[0].n_blocks), "what": what}
        out["values"]["pooled"] = val(pool.iloc[0])
        for pt, lo, hi in out["values"].values():
            assert lo <= pt <= hi, f"{what}: point outside its interval ({pt}, {lo}, {hi})"
        return out


def same(panels: list) -> None:
    """The panels must describe the same periods, years and test blocks, one series per period."""
    first = panels[0]
    for p in panels:
        for key in ("periods", "blocks", "n_series", "n_blocks"):
            assert p[key] == first[key], f"{p['what']}: {key} {p[key]} differs from {first['what']}: {first[key]}"
        assert p["n_series"] == len(p["periods"]), f"{p['what']}: {p['n_series']} series, {len(p['periods'])} periods"
        assert p["n_blocks"] == sum(p["blocks"].values()), f"{p['what']}: pooled blocks {p['n_blocks']}"


def figure(panels: list, titles: list):
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "pdf.fonttype": 42})
    periods = panels[0]["periods"]
    order = sorted(periods, key=lambda p: periods[p], reverse=True)   # latest period first
    k = len(order)
    rs = [{"kind": "period", "label": span(*periods[p]), "key": p} for p in order]
    rs.append({"kind": "pooled", "label": f"All {WORDS[k] if k < len(WORDS) else k} periods pooled", "key": "pooled"})
    n = len(rs)
    ys = [i + 0.5 for i in range(n)]
    height = MARGIN_IN + ROW_IN * n
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, height), sharex=True, sharey=True)
    seen = []
    for ax, p, title in zip(axes, panels, titles):
        ax.axvline(0, color="0.5", lw=0.6, zorder=1)
        ax.axhline(n - 1, color="0.85", lw=0.5, zorder=0)   # light separator above the pooled row
        for y, r in zip(ys, rs):
            pt, lo, hi = p["values"][r["key"]]
            pooled, solid = r["kind"] == "pooled", not lo <= 0 <= hi
            col = ACCENT if pooled else DARK
            ax.plot([lo, hi], [y, y], color=col, lw=1.4 if pooled else 0.9, solid_capstyle="butt", zorder=2)
            ax.plot([pt], [y], "D" if pooled else "o", ms=4.6 if pooled else 3.4, mfc=col if solid else "white", mec=col,
                    mew=1.0 if pooled else 0.8, zorder=3)
            seen.append((title.split()[0], r["label"], pt, lo, hi, "filled" if solid else "hollow"))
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
    # left-aligned labels: the pad of the ticks is the widest label
    fig.canvas.draw()
    w = max(t.get_window_extent().width for t in ax.get_yticklabels())
    ax.tick_params(axis="y", pad=w * 72 / fig.dpi + 3)
    lab = fig.supxlabel("Difference (%); negative = filter bank lower", fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=0.9)
    lab.set_x((axes[0].get_position().x0 + axes[-1].get_position().x1) / 2)
    return fig, seen, height


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", type=Path, default=HEAD)
    ap.add_argument("--corr", type=Path, default=CORR)
    ap.add_argument("--pdf", type=Path, default=PDF)
    ap.add_argument("--png", type=Path, default=PNG)
    args = ap.parse_args()
    files = {"head": Head(args.head, SET), "corr": Head(args.corr)}
    panels = [files[f].panel(stat, a, b) for f, stat, a, b, _ in PANELS]
    same(panels)
    fig, seen, height = figure(panels, [t for *_, t in PANELS])
    for p, kw in ((args.pdf, {}), (args.png, {"dpi": 200})):
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, **kw)
    plt.close(fig)
    print("read:", ", ".join(str(h.path) for h in files.values()))
    print("periods:", {p: " to ".join(y) for p, y in panels[0]["periods"].items()}, "| test blocks:", panels[0]["blocks"],
          "| pooled:", panels[0]["n_series"], "series,", panels[0]["n_blocks"], "blocks")
    print(pd.DataFrame(seen, columns=["panel", "row", "point", "lo", "hi", "marker"]).to_string(index=False))
    print(f"written ({WIDTH} x {height:.2f} in):", args.pdf, args.png)


if __name__ == "__main__":
    main()
