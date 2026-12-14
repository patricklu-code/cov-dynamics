"""r6_fx_check: the currency diagnostic of experiments/r5_fx_check.py (same definition, both thresholds) on the
repaired panels h1, h2, h3 next to the faulty ones g1, g2, g3 (amendment A19).

    py -m experiments.r6_fx_check              -> results/r6_final/fx_days.md, fx_days.json   (BEFORE scoring: panels only)
    py -m experiments.r6_fx_check --losses     -> results/r6_final/fx_days_losses.md          (AFTER scoring: per-window losses)

Definition (experiments.r5_fx_check.bounce, imported, not re-implemented): a day is a "bounce day" of a root when the
day's sum of squared one-minute returns is more than 20 times the root's median over the period AND the lag-1
autocorrelation of the day's one-minute returns is below -0.3. The broader count uses 3 times the median. The
median is that of the panel itself, so the threshold of h is not the threshold of g (the repair lowers the median
a little); the days are counted per panel as the definition says.

Default mode reads `data/panel/bars_1m_<period>.npz` only: no series is built, nothing is fitted or scored. It also
counts the same definition on the roots that are not currencies (the repair did not touch them; A19 note: "not
checked before the rerun: whether other products carry leg prints of the same kind").

`--losses` (after the h runs): for every run of results/r5_final (g) and results/r6_final (h), the test windows on
the days that were bounce days in g (the dates of results/r5_final/fx_days.json, 20 times rule), their share of the
har_matrix loss, and the main comparisons on those windows and on the others (ratio of mean window losses minus
one, percent; a window-level split, no interval).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r5_fx_check as F
from spdcov.data import ROOT

OUT = ROOT / "results" / "r6_final"
PAIRS = F.PAIRS
G_OF = {"h1": "g1", "h2": "g2", "h3": "g3"}


def other_roots(period: str) -> list:
    """The definition on the roots that are not currencies: (root, days x20, days x3, days above x20 without bounce)."""
    z = np.load(ROOT / "data" / "panel" / f"bars_1m_{period}.npz", allow_pickle=True)
    ret, roots = z["ret"], [str(r) for r in z["roots"]]
    ss = (ret ** 2).sum(1)
    ratio = ss / np.median(ss, axis=0)
    x, y = ret[:, :-1], ret[:, 1:]
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    ac = (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
    return [(a, int(((ratio[:, j] > 20) & (ac[:, j] < -0.3)).sum()), int(((ratio[:, j] > 3) & (ac[:, j] < -0.3)).sum()),
             int(((ratio[:, j] > 20) & (ac[:, j] >= -0.3)).sum())) for j, a in enumerate(roots) if a not in F.FX]


def counts() -> None:
    res = {p: F.bounce(p) for p in ("g1", "g2", "g3", "h1", "h2", "h3", "f1", "f2")}
    lines = ["# Currency futures: bounce days by the definition of experiments/r5_fx_check.py, repaired panels (h) next to the faulty ones (g)",
             "", "Written before any h name was scored; panels only. Definition: a day is a bounce day of a root when the day's sum of squared "
             "one-minute returns is more than 20 times (broader count: 3 times) the root's median over the period and the lag-1 autocorrelation of "
             "the day's one-minute returns is below -0.3.", "",
             "| period | days | days with a currency root on a bounce day, x20: g | h | x3: g | h |", "|---|---|---|---|---|---|"]
    for h, g in G_OF.items():
        lines.append(f"| {h} (dates of {g}) | {res[h][3]} | {len(res[g][1])} | **{len(res[h][1])}** | {len(res[g][2])} | **{len(res[h][2])}** |")
    lines += [f"| f1 (for comparison) | {res['f1'][3]} | | {len(res['f1'][1])} | | {len(res['f1'][2])} |",
              f"| f2 (for comparison) | {res['f2'][3]} | | {len(res['f2'][1])} | | {len(res['f2'][2])} |", "",
              "Days left in h: " + "; ".join(f"{h}: x20 [{', '.join(res[h][1]) or 'none'}], x3 [{', '.join(res[h][2]) or 'none'}]" for h in G_OF) + ".", "",
              "## Per root", "",
              "| period | root | bounce days x20: g | h | bounce days x3: g | h | other days above x20 (no bounce): g | h | largest ratio to the median: g | h |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for h, g in G_OF.items():
        for rg, rh in zip(res[g][0], res[h][0]):
            assert rg[1] == rh[1]
            lines.append(f"| {h} | {rh[1]} | {rg[2]} | **{rh[2]}** | {rg[3]} | **{rh[3]}** | {rg[4]} | {rh[4]} | {rg[6]} | {rh[6]} |")
    lines += ["", "## The same definition on the roots that are not currencies (not repaired; identical bars in g and h)", "",
              "| period | root | bounce days x20 | bounce days x3 | other days above x20 (no bounce) |", "|---|---|---|---|---|"]
    for h in G_OF:
        for a, b20, b3, real in other_roots(h):
            lines.append(f"| {h} | {a} | {b20} | {b3} | {real} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fx_days.json").write_text(json.dumps({"rule_x20": {p: res[p][1] for p in res}, "rule_x3": {p: res[p][2] for p in res}}, indent=1))
    (OUT / "fx_days.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def losses() -> None:
    gdays = json.loads((ROOT / "results" / "r5_final" / "fx_days.json").read_text())["rule_x20"]
    lines = ["# Test windows on the days that were bounce days in g (20 times rule), runs on faulty bars (g) and on repaired bars (h)", "",
             "Written after the h runs. Ratio of mean window losses minus one, percent, on those windows / on the other windows. A window-level "
             "split without interval; the training windows contain the same dates in both cases.", "",
             "| run | test windows | on those days | share of the har_matrix Stein loss on them | "
             + " | ".join(f"{a} vs {b}: those days / other days" for a, b in PAIRS) + " |", "|---|---|---|---|" + "---|" * len(PAIRS)]
    for h, g in G_OF.items():
        for s in ("half", "w70", "daily"):
            for p, folder in ((g, "r5_final"), (h, "r6_final")):
                f = ROOT / "results" / folder / f"{p}_bars{'_daily' if s == 'daily' else ''}" / f"{p}_{s}" / "windows.npz"
                if not f.exists():
                    continue
                z = np.load(f, allow_pickle=True)
                names = [str(x) for x in z["names"]]
                on = np.isin(np.array([str(d)[:10] for d in z["date"]]), gdays[g])
                L = {m: z["stein"][names.index(m)] for m in names}
                cells = [" / ".join(f"{100 * (L[a][k].mean() / L[b][k].mean() - 1):+.1f}" if k.any() else "-" for k in (on, ~on))
                         if a in L and b in L else "" for a, b in PAIRS]
                share = L["har_matrix"][on].sum() / L["har_matrix"].sum()
                lines.append(f"| {p}_{s} | {len(on)} | {int(on.sum())} ({100 * on.mean():.0f}%) | {100 * share:.0f}% | " + " | ".join(cells) + " |")
    (OUT / "fx_days_losses.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--losses", action="store_true")
    losses() if ap.parse_args().losses else counts()
