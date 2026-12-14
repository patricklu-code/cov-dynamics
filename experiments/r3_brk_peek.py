"""r3_brk_peek: facts about the development series and the stored files that the break experiments read
(shapes, dates, keys). Prints only; writes nothing. Development names only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spdcov import evaluate as ev
from spdcov.data import ROOT, standard_folds, standard_series

DEV = ["v2_daily", "v2_half", "v2_w70", "v2_six35", "tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35", "tick_six15"]


def main() -> None:
    for c in DEV:
        s = standard_series(c)
        folds = standard_folds(s)
        idx = ev.test_index(folds)
        d = np.asarray(s.dates).astype("datetime64[D]")
        print(c, "T", len(s), "n", s.cov.shape[1], "per_day", s.per_day, "window", s.window, "step", s.step, "shrink", s.shrink, "days", len(d),
              "first", d[0], "last", d[-1], "test from", d[s.day[idx[0]]], "to", d[s.day[idx[-1]]], "folds", len(folds), "n_test", len(idx),
              "contiguous", bool((np.diff(idx) == 1).all()), flush=True)
    c = "tick_w35"
    for sub in ("results/forecasts", "results/r3_stein/forecasts"):
        for p in sorted((ROOT / sub / c).glob("*.npz"))[:3]:
            with np.load(p) as z:
                print(sub, p.name, {k: z[k].shape for k in z.files})
    for p in sorted((ROOT / "results/r3_eigframe/dev" / c).glob("H_*.npz"))[:2]:
        with np.load(p) as z:
            print("eig", p.name, {k: z[k].shape for k in z.files})
    for r in sorted((ROOT / "results/r3_robust/dev").iterdir()):
        p = r / f"{c}.npz"
        if p.exists():
            with np.load(p) as z:
                print("rob", r.name, [k for k in z.files if k.startswith("q__")], z["idx"].shape)
        t = r / "TABLE_qlike.md"
        print("rob", r.name, "table", t.exists(), "configs", sorted(q.stem for q in r.glob("*.npz")))
    print("stein variants", sorted(p.stem for p in (ROOT / "results/r3_stein/forecasts" / c).glob("*.npz")))
    j = json.loads((ROOT / "results/r3_stein/forecasts" / c / "st_anchor.json").read_text())
    print("stein meta keys", list(j)[:20])
    from experiments.a1_common import halves
    from spdcov import robust as rb
    for c in DEV:
        s = standard_series(c)
        a, b, ok = halves(c, s)
        n = s.cov.shape[1]
        first = s.day < 200
        d2 = (rb.whitened_logeig(a, b) ** 2).sum(-1)
        print(c, "halves ok share", float(ok.mean()), "d2 median/mean (first 200 days)", float(np.median(d2[first])), float(d2[first].mean()),
              "m_eff(median)", float(rb.effective_m(np.median(d2[first]), n)), "m_eff(mean)", float(rb.effective_m(d2[first].mean(), n)), flush=True)


if __name__ == "__main__":
    main()
