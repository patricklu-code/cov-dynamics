"""r3_eig_report: tables of a set of variants against the references, with intervals.

    py -m experiments.r3_eig_report --set dev  --variants <names> [--out report_dev.md]
    py -m experiments.r3_eig_report --set hold --variants <names> [--out report_hold.md]

Reads only stored per-window losses (results/r3_eigframe/<dev|validation>/..., results/r3_eigframe/refs/,
results/r3_eigframe/refs17/); it runs no model. Tables:

  1. Stein loss per series against each of base_har_arith, base_har_geocorr, base_har_wins99, fin_riem_ar_xs:
     relative loss, 95% block-bootstrap interval of the ratio of means, Diebold-Mariano p, folds won;
  2. pooled over series and folds (fold-level, bootstrap over folds), and the number of series where the variant is
     better than the reference, and than both primary references (18 assets: base_har_arith and fin_riem_ar_xs; six
     assets: base_har_wins99 and fin_riem_ar_xs);
  3. the same pooled table for the Frobenius loss, and for the intraday series only;
  4. copper removed: the 17-asset submatrix of the 18-asset forecasts, and (development only) variants and
     references both re-run on the 17-asset series;
  5. variant against variant (what the frame adds over the asset-frame control).
"""
from __future__ import annotations

import argparse

import numpy as np

from experiments import r3_eig_common as rc

PRIMARY = {18: ("base_har_arith", "fin_riem_ar_xs"), 6: ("base_har_wins99", "fin_riem_ar_xs")}


def primary_refs(n: int) -> tuple[str, str]:
    return PRIMARY[6] if n <= 6 else PRIMARY[18]


def gather(stage: str, configs: list[str], variants: list[str], loss: str, tag: str = "", ref17: bool = False) -> dict:
    """{config: {"data": Data, "v": {variant: losses}, "r": {ref: losses}}} on identical test points."""
    out = {}
    for c in configs:
        data = rc.Data(c, allow_hold=c.startswith("hold_"))
        if loss.endswith("_xhg") and "HG" not in data.roots:
            continue
        v = {}
        for name in variants:
            d = rc.load_variant(stage, c, name, tag)
            key = loss if not tag else loss.replace("_xhg", "")
            if d is not None and key in d:
                v[name] = d[key]
        if not v:
            continue
        if ref17:
            from experiments import r3_eig_refs17
            r17 = r3_eig_refs17.load(c)
            if r17 is None:
                continue
            r = {m: r17[m][loss.replace("_xhg", "")] for m in r17}
        else:
            rl = rc.ref_losses(data)
            r = {m: rl[m][loss] for m in rl if loss in rl[m]}
        out[c] = {"data": data, "v": v, "r": r}
    return out


def per_series_table(g: dict, variants: list[str], refs: list[str]) -> str:
    L = ["| series | variant | loss | " + " | ".join(f"vs {r}" for r in refs) + " |", "|---|---|---|" + "---|" * len(refs)]
    for c, x in g.items():
        d = x["data"]
        bi = rc.boot_index(len(d.idx), d.block)
        for v in variants:
            if v not in x["v"]:
                continue
            cells = []
            for r in refs:
                if r not in x["r"]:
                    cells.append("")
                    continue
                k = rc.compare(x["v"][v], x["r"][r], d.block, d.fold_pos, bi)
                cells.append(f"{rc.pct(k['rel'])} [{rc.pct(k['lo'])}, {rc.pct(k['hi'])}] (p {k['p']:.3f}; {k['wins']}/{k['folds']})")
            L.append(f"| {c} | {v} | {x['v'][v].mean():.4f} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def pooled_table(g: dict, variants: list[str], refs: list[str], configs: list[str] | None = None) -> str:
    refs = list(refs) + ["primary classical"]
    L = ["| variant | " + " | ".join(f"vs {r}: pooled [95%] (series better)" for r in refs) + " | better than both primary references |",
         "|---|" + "---|" * (len(refs) + 1)]
    use = [c for c in g if configs is None or c in configs]
    for v in variants:
        cells = []
        for r0 in refs:
            rel, better, n = [], 0, 0
            for c in use:
                x = g[c]
                r = primary_refs(x["data"].cov.shape[-1])[0] if r0 == "primary classical" else r0
                if v in x["v"] and r in x["r"]:
                    rel.append(rc.fold_rel(x["v"][v], x["r"][r], x["data"].fold_pos))
                    better += int(x["v"][v].mean() < x["r"][r].mean())
                    n += 1
            if not rel:
                cells.append("")
                continue
            p = rc.pooled(rel)
            cells.append(f"{rc.pct(p['mean'])} [{rc.pct(p['lo'])}, {rc.pct(p['hi'])}] ({better}/{n})")
        both, n = 0, 0
        for c in use:
            x = g[c]
            pr = [r for r in primary_refs(x["data"].cov.shape[-1]) if r in x["r"]]
            if v in x["v"] and pr:
                both += int(all(x["v"][v].mean() < x["r"][r].mean() for r in pr))
                n += 1
        L.append(f"| {v} | " + " | ".join(cells) + f" | {both}/{n} |")
    return "\n".join(L)


def ratio_table(g: dict, variants: list[str], refs: list[str]) -> str:
    """Per series: ratio of mean losses - 1 against each reference, and the share of the loss of the variant that
    comes from its three largest windows."""
    L = ["| series | variant | " + " | ".join(f"vs {r}" for r in refs) + " | share of the loss in its 3 largest windows |",
         "|---|---|" + "---|" * (len(refs) + 1)]
    for c, x in g.items():
        for v in variants:
            if v in x["v"]:
                a = x["v"][v]
                L.append(f"| {c} | {v} | " + " | ".join(rc.pct(a.mean() / x["r"][r].mean() - 1.0) if r in x["r"] else "" for r in refs)
                         + f" | {np.sort(a)[-3:].sum() / a.sum():.0%} |")
    return "\n".join(L)


def versus_table(g: dict, pairs: list[tuple[str, str]]) -> str:
    L = ["| A against B | pooled [95%] (series with A better) | per series |", "|---|---|---|"]
    for a, b in pairs:
        rel, per = [], []
        for c, x in g.items():
            if a in x["v"] and b in x["v"]:
                rel.append(rc.fold_rel(x["v"][a], x["v"][b], x["data"].fold_pos))
                per.append(x["v"][a].mean() / x["v"][b].mean() - 1.0)
        if rel:
            p = rc.pooled(rel)
            L.append(f"| {a} against {b} | {rc.pct(p['mean'])} [{rc.pct(p['lo'])}, {rc.pct(p['hi'])}] ({sum(x < 0 for x in per)}/{len(per)}) | "
                     + ", ".join(f"{100 * x:+.1f}" for x in per) + " |")
    return "\n".join(L)


def build(which: str, variants: list[str], pairs: list[tuple[str, str]]) -> str:
    stage, configs = ("dev", rc.DEV) if which == "dev" else ("validation", rc.HOLD)
    refs = rc.MAIN_REFS
    intraday = [c for c in configs if not c.endswith(("daily", "half"))]
    g = gather(stage, configs, variants, "qlike")
    L = [f"# Frame models against the references: {'development' if which == 'dev' else 'validation'} series", "",
         "Relative loss = mean loss of the variant / mean loss of the reference - 1 (negative: the variant is better). Per series: 95% "
         "circular block-bootstrap interval of the ratio of means (blocks of max(10, 5 x windows per day), 2000 resamples, seed 0), "
         "Diebold-Mariano p with the small-sample correction, folds won. Pooled: mean over series and folds of the fold-level relative "
         "difference, 95% interval from 5000 bootstrap resamples of the folds (seed 0).", "",
         "## 1. Stein loss, per series", "", per_series_table(g, variants, refs), "",
         "## 2. Stein loss, pooled over the series", "", pooled_table(g, variants, refs), "",
         "Intraday series only:", "", pooled_table(g, variants, refs, intraday), ""]
    gf = gather(stage, configs, variants, "frobenius")
    L += ["## 3. Frobenius loss, pooled over the series", "", pooled_table(gf, variants, refs), "",
          "Intraday series only:", "", pooled_table(gf, variants, refs, intraday), "",
          "Per series (ratio of mean losses - 1; no interval: a few windows carry the mean):", "", ratio_table(gf, variants, refs), ""]
    ctx = [r for r in rc.REFS if r not in refs]
    L += ["## 3b. Stein loss against the context models", "", pooled_table(g, variants, ctx).replace("vs primary classical: pooled [95%] (series better)", "(repeat) vs primary classical"), ""]
    gx = gather(stage, configs, variants, "qlike_xhg")
    L += ["## 4. Copper removed", "", "Stein loss of the 17-asset submatrix of the 18-asset forecasts (variants and references):", "",
          per_series_table(gx, variants, refs), "", pooled_table(gx, variants, refs), ""]
    g17 = gather(stage, configs, variants, "qlike_xhg", tag="__xHG", ref17=True)
    if g17:
        L += ["Variants and references both re-run on the 17-asset series (references by experiments/r3_eig_refs17.py):", "",
              per_series_table(g17, variants, refs), "", pooled_table(g17, variants, refs), ""]
    L += ["## 5. Variant against variant (Stein loss)", "", versus_table(g, pairs), ""]
    if gx:
        L += ["Copper removed (submatrix):", "", versus_table(gx, pairs), ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "hold"], default="dev")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B pairs for the variant-against-variant table")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    pairs = [tuple(p.split(":")) for p in args.pairs]
    text = build(args.set, args.variants, pairs)
    out = rc.OUT / (args.out or f"report_{args.set}.md")
    out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
