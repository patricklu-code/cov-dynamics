"""r3_hor_peek: the half-lives, reversion weights and scale factors chosen per fold, from the forecast records.

    py -m experiments.r3_hor_peek <forecast root> <out.md> [--models ...]

Reads only the .json records written next to the forecasts (no losses of the test origins are in them).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()
    L = ["# Fitted quantities per fold (half-life in days; w = reversion weight, 1 = none; k = scale factor)", ""]
    for cdir in sorted(p for p in args.root.iterdir() if p.is_dir()):
        for hdir in sorted(cdir.glob("h*"), key=lambda p: int(p.name[1:])):
            L += [f"## {cdir.name}, {hdir.name}", "", "| model | half-lives by fold | median | w by fold | mean w | k by fold | mean k |", "|---|---|---|---|---|---|---|"]
            for p in sorted(hdir.glob("*.json")):
                if args.models and p.stem not in args.models:
                    continue
                j = json.loads(p.read_text())
                pf = j.get("per_fold") or j.get("meta", {}).get("per_fold")
                if not pf:
                    continue
                hl = [x["half_life"] for x in pf if "half_life" in x]
                w = [x["w"] for x in pf if "w" in x]
                k = [x["kappa"] for x in pf if "kappa" in x]
                L.append(f"| {p.stem} | {' '.join(str(x) for x in hl)} | {np.median(hl) if hl else ''} | {' '.join(f'{x:.2f}' for x in w)} | "
                         f"{np.mean(w):.2f} | " if w else f"| {p.stem} | {' '.join(str(x) for x in hl)} | {np.median(hl) if hl else ''} | | | ")
                L[-1] += f"{' '.join(f'{x:.2f}' for x in k)} | {np.mean(k):.2f} |" if k else " | |"
            L.append("")
    args.out.write_text("\n".join(L))
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
