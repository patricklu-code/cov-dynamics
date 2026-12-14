"""A follow-up check, development names only: the average of the stored forecasts of r3_eig_aj and fin_riem_ar_xs.

    py -m experiments.r3_eig_combo

The fold-level differences between the frame models and fin_riem_ar_xs have both signs (results/r3_eigframe/
SUMMARY.md), so their average is the obvious combination. This is one more development variant (counted); it is not
a candidate and was not run on the validation names. Reads results/forecasts/<config>/{r3_eig_aj, fin_riem_ar_xs,
base_har_arith, base_har_wins99}.npz, writes results/r3_eigframe/combo.md.
"""
from __future__ import annotations

import numpy as np

from experiments import r3_eig_common as rc
from spdcov import eigframe as ef


def main() -> None:
    L = ["# Average of r3_eig_aj and fin_riem_ar_xs (arithmetic mean of the two forecasts), development series, Stein loss", "",
         "| series | loss | vs r3_eig_aj | vs fin_riem_ar_xs | vs primary classical |", "|---|---|---|---|---|"]
    rel = {"r3_eig_aj": [], "fin_riem_ar_xs": [], "classical": []}
    better = {k: 0 for k in rel}
    for c in rc.DEV:
        d = rc.Data(c)
        f = {}
        for m in ["r3_eig_aj", "fin_riem_ar_xs", "base_har_arith", "base_har_wins99"]:
            with np.load(rc.FORECASTS / c / f"{m}.npz") as z:
                f[m] = z["F"][d.idx]
        s = d.series.cov[d.idx]
        loss = {m: ef.stein(x, s) for m, x in f.items()}
        loss["combo"] = ef.stein(0.5 * (f["r3_eig_aj"] + f["fin_riem_ar_xs"]), s)
        loss["classical"] = loss["base_har_wins99" if s.shape[-1] <= 6 else "base_har_arith"]
        bi = rc.boot_index(len(d.idx), d.block)
        cells = []
        for k in rel:
            r = rc.compare(loss["combo"], loss[k], d.block, d.fold_pos, bi)
            cells.append(f"{rc.pct(r['rel'])} [{rc.pct(r['lo'])}, {rc.pct(r['hi'])}] ({r['wins']}/{r['folds']})")
            rel[k].append(rc.fold_rel(loss["combo"], loss[k], d.fold_pos))
            better[k] += int(loss["combo"].mean() < loss[k].mean())
        L.append(f"| {c} | {loss['combo'].mean():.4f} | " + " | ".join(cells) + " |")
    cells = []
    for k in rel:
        p = rc.pooled(rel[k])
        cells.append(f"{rc.pct(p['mean'])} [{rc.pct(p['lo'])}, {rc.pct(p['hi'])}] ({better[k]}/{len(rel[k])} series)")
    L.append("| pooled (fold level) | | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    (rc.OUT / "combo.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
