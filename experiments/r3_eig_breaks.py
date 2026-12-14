"""r3_eig_breaks: behaviour around the three known breaks (2025-04-03, 2025-10-02, 2026-03-06), development names.

    py -m experiments.r3_eig_breaks --variants <names> [--configs <dev names>] [--stage validation]

From the stored per-window Stein losses (results/r3_eigframe/dev/<config>/<variant>.npz) and those of the
references: for each break and each of the spans

    d0        the break day
    d1-4      the next four trading days
    d5-19     trading days 5 to 19 after the break
    before    the 20 trading days before the break

the mean loss of each model over the windows of the span (sum over the series' windows / count), and the loss of
each variant relative to each reference, per series and averaged over the series. Output:
results/r3_eigframe/breaks/{breaks.json, TABLE.md}.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r3_eig_common as rc

OUT = rc.OUT / "breaks"
SPANS = {"before": (-20, 0), "d0": (0, 1), "d1-4": (1, 5), "d5-19": (5, 20)}


def one(config: str, variants: list[str], stage: str = "dev") -> dict:
    data = rc.Data(config, allow_hold=stage == "validation")
    rl = rc.ref_losses(data)
    day_dates = np.asarray(data.series.dates).astype("datetime64[D]")
    day_of_row = data.day[data.idx]
    models = {m: rl[m]["qlike"] for m in rc.MAIN_REFS if m in rl}
    for v in variants:
        d = rc.load_variant(stage, config, v)
        if d is not None:
            models[v] = d["qlike"]
    out = {"test period": [str(day_dates[day_of_row.min()]), str(day_dates[day_of_row.max()])]}
    for b in rc.BREAKS:
        if not day_dates[0] <= np.datetime64(b) <= day_dates[-1]:
            continue                                  # the break is outside the series
        d0 = int(np.searchsorted(day_dates, np.datetime64(b)))
        for span, (lo, hi) in SPANS.items():
            sel = (day_of_row >= d0 + lo) & (day_of_row < d0 + hi)
            if sel.sum() == 0:
                continue
            out[f"{b}|{span}"] = {"n": int(sel.sum()), **{m: float(x[sel].mean()) for m, x in models.items()}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--stage", choices=["dev", "validation"], default="dev",
                    help="validation: from the stored losses of the single validation run (no model is run)")
    args = ap.parse_args()
    configs = args.configs or (rc.DEV if args.stage == "dev" else rc.HOLD)
    for c in configs:
        rc.check_name(c, allow_hold=args.stage == "validation")
    res = {c: one(c, args.variants, args.stage) for c in configs}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.stage == "dev" else "_validation"
    (OUT / f"breaks{tag}.json").write_text(json.dumps(res, indent=1))
    periods = sorted({tuple(res[c]["test period"]) for c in res})
    L = [f"# Stein loss around the breaks: variant relative to reference, mean over the {'development' if args.stage == 'dev' else 'validation'} "
         "series (number of series with the variant better / series with data in the span)", "",
         "Test periods of the series: " + "; ".join(f"{a} to {b}" for a, b in periods) + ".", ""]
    for v in args.variants:
        L += [f"## {v}", "", "| break | span | " + " | ".join(f"vs {r}" for r in rc.MAIN_REFS) + " | mean loss (variant) |", "|---|---|" + "---|" * (len(rc.MAIN_REFS) + 1)]
        for b in rc.BREAKS:
            for span in SPANS:
                key = f"{b}|{span}"
                cells = []
                for r in rc.MAIN_REFS:
                    rel = [res[c][key][v] / res[c][key][r] - 1.0 for c in res if key in res[c] and v in res[c][key] and r in res[c][key]]
                    cells.append(f"{100 * np.mean(rel):+.1f}% ({sum(x < 0 for x in rel)}/{len(rel)})" if rel else "")
                own = [res[c][key][v] for c in res if key in res[c] and v in res[c][key]]
                L.append(f"| {b} | {span} | " + " | ".join(cells) + f" | {np.mean(own):.2f} |" if own else f"| {b} | {span} | no test windows |")
        L.append("")
    (OUT / f"TABLE{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
