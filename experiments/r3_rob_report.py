"""r3_rob_report: tables of a development round of r3_rob_dev.

    py -m experiments.r3_rob_report --round <r> [--against <model or variant> ...] [--loss qlike|frobenius]
                                    [--pairs a:b ...] [--configs ...] [--tag x] [--hold]

Reads results/r3_robust/dev/<round>/<config>.npz (per-window losses of the variants) and the reference forecasts
(results/forecasts/<config>/ for the standard names, results/r3_robust/nohg/forecasts/ for the copper-removed
series) on the same test windows. Writes TABLE_<loss>.md in the round's folder and prints it.

    table 1   mean loss by variant and configuration
    table 2   for each `--against` model: loss of the variant / loss of that model - 1 by configuration, and the
              pooled value over configurations and folds with a 95% interval (bootstrap over folds; the folds are
              the same calendar blocks in all configurations)
    pairs     a against b with the block-bootstrap interval, Diebold-Mariano and folds won, per configuration
"""
from __future__ import annotations

import argparse

import numpy as np

from experiments import r3_rob_common as C


def load_round(rnd: str, configs=None, hold: bool = False) -> dict:
    out = {}
    folder = C.OUT / "hold" if hold else C.OUT / "dev" / rnd
    names = configs or [c for c in (C.HOLD if hold else C.DEV + C.NOHG) if (folder / (c.replace("@", "_") + ".npz")).exists()]
    for config in names:
        p = folder / (config.replace("@", "_") + ".npz")
        if not p.exists():
            continue
        z = np.load(p)
        series, folds, idx = C.setup(config, allow_hold=hold)
        if not np.array_equal(idx, z["idx"]):
            folds = [f for f in folds if np.isin(f.test, z["idx"]).all()]
            idx = z["idx"]
        per = {k[3:]: {"qlike": z[k], "frobenius": z["f__" + k[3:]]} for k in z.files if k.startswith("q__")}
        refs = C.ref_losses(config, series, idx)
        out[config] = {"variants": per, "refs": refs, "fold_pos": C.fold_positions(folds, idx), "assets": series.cov.shape[1],
                       "block": max(10, 5 * series.per_day), "n": len(idx)}
    return out


def tables(data: dict, against: list[str], loss: str, pairs: list[tuple[str, str]], criterion=()) -> str:
    configs = list(data)
    variants = list(dict.fromkeys(v for c in configs for v in data[c]["variants"]))
    refs = [r for r in C.REFS if any(r in data[c]["refs"] for c in configs)]

    def get(c, name):
        d = data[c]
        return d["variants"].get(name, d["refs"].get(name, {})).get(loss)

    short = [c.replace("nohg@", "x:") for c in configs]
    L = [f"## Mean {loss} loss", "", "| model | " + " | ".join(short) + " |", "|---|" + "---|" * len(configs)]
    for name in refs + variants:
        cells = []
        for c in configs:
            x = get(c, name)
            cells.append("" if x is None else (f"{x.mean():.4f}" if loss == "qlike" else f"{x.mean():.4g}"))
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L.append("")
    for ref in against:
        L += [f"## {loss}: relative to `{ref}` (percent; negative = better); pooled over configurations and folds [95%]", "",
              "| model | " + " | ".join(short) + " | pooled |", "|---|" + "---|" * (len(configs) + 1)]
        for name in refs + variants:
            if name == ref:
                continue
            cells, fr = [], []
            for c in configs:
                a, b = get(c, name), get(c, ref)
                if a is None or b is None:
                    cells.append("")
                    continue
                cells.append(f"{100 * (a.mean() / b.mean() - 1):+.1f}")
                fr.append(C.fold_rel(a, b, data[c]["fold_pos"]))
            if not fr:
                continue
            nf = max(len(x) for x in fr)
            m = np.full((len(fr), nf), np.nan)
            for i, x in enumerate(fr):
                m[i, :len(x)] = x
            p = C.pooled(m)
            L.append(f"| {name} | " + " | ".join(cells) + f" | {100 * p['mean']:+.2f} [{100 * p['lo']:+.2f}, {100 * p['hi']:+.2f}] |")
        L.append("")
    if criterion:
        # the plan's criterion: lower loss than both references (18 assets: base_har_arith and fin_riem_ar_xs; six
        # assets: base_har_wins99 and fin_riem_ar_xs) on at least 8 of 11 series, pooled fold-level interval excludes 0
        L += [f"## Criterion ({loss}): series with the model below both references (classical = base_har_arith for the series with more "
              "than six assets, base_har_wins99 for six assets); pooled relative difference over series and folds [95%]", "",
              "| model | below both | vs fin_riem_ar_xs | vs classical | vs base_har_wins99 | vs base_har_geocorr |", "|---|---|---|---|---|---|"]
        classical = {c: ("base_har_wins99" if data[c]["assets"] <= 6 else "base_har_arith") for c in configs}
        for name in criterion:
            both, cols = 0, []
            for c in configs:
                a, b1, b2 = get(c, name), get(c, "fin_riem_ar_xs"), get(c, classical[c])
                both += int(a is not None and b1 is not None and b2 is not None and a.mean() < min(b1.mean(), b2.mean()))
            for ref in ("fin_riem_ar_xs", None, "base_har_wins99", "base_har_geocorr"):
                fr = []
                for c in configs:
                    a, b = get(c, name), get(c, ref or classical[c])
                    if a is not None and b is not None:
                        fr.append(C.fold_rel(a, b, data[c]["fold_pos"]))
                nf = max(len(x) for x in fr)
                m = np.full((len(fr), nf), np.nan)
                for i, x in enumerate(fr):
                    m[i, :len(x)] = x
                p = C.pooled(m)
                cols.append(f"{100 * p['mean']:+.2f} [{100 * p['lo']:+.2f}, {100 * p['hi']:+.2f}]")
            L.append(f"| {name} | {both}/{len(configs)} | " + " | ".join(cols) + " |")
        L.append("")
    if pairs:
        L += [f"## Pairs ({loss}): rel [95% block bootstrap], DM t (p), folds won", "", "| A | B | " + " | ".join(short) + " |",
              "|---|---|" + "---|" * len(configs)]
        for a_name, b_name in pairs:
            cells = []
            for c in configs:
                a, b = get(c, a_name), get(c, b_name)
                if a is None or b is None:
                    cells.append("")
                    continue
                bi = C.boot_index(data[c]["n"], data[c]["block"])
                r = C.compare(a, b, bi, data[c]["fold_pos"])
                cells.append(f"{100 * r['rel']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] t={r['dm']:+.1f} (p={r['p']:.2f}) {r['wins']}/{r['folds']}")
            L.append(f"| {a_name} | {b_name} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="lad")
    ap.add_argument("--hold", action="store_true", help="the stored losses of the single validation run (r3_rob_hold); no model is run")
    ap.add_argument("--against", nargs="*", default=["fin_riem_ar_xs", "base_har_wins99"])
    ap.add_argument("--loss", default="qlike")
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--criterion", nargs="*", default=[], help="variants for the plan's success criterion table")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    data = load_round(args.round, args.configs, args.hold)
    text = tables(data, args.against, args.loss, [tuple(p.split(":")) for p in args.pairs], args.criterion)
    folder = C.OUT / "hold" if args.hold else C.OUT / "dev" / args.round
    (folder / f"TABLE_{args.loss}{args.tag}.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
