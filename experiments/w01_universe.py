"""w01: apply the universe rule of results/w_wide/SUMMARY.md (section 1) to the 2024-26 one-minute bars.

    py -m experiments.w01_universe [--jobs 8]

Reads the bars of the 18 original roots (data/raw, read-only) and of the candidates (data/raw_wide) for
2024-11-01 to 2026-11-01 only. Writes data/wide/universe.json and, in results/w_wide/: universe.json,
universe_rule.csv (one row per candidate) and universe_check.json (the 18 original roots under this module's copy
of the panel rules against data/panel/bars_1m_v2.npz).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import wide

OUT = wide.RESULTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    wide.WIDE.mkdir(parents=True, exist_ok=True)
    cands = [r for r in wide.ALL_CANDIDATES if wide.bar_files(r, 0, "dev") and wide.bar_files(r, 1, "dev")]
    missing = [r for r in wide.ALL_CANDIDATES if r not in cands]
    roots = wide.ORIGINAL + cands
    tables = wide.load_tables(roots, "dev", args.jobs)
    print(f"read the bars of {len(roots)} roots in {time.time() - t0:.0f} s; candidates without files: {missing}", flush=True)

    ref = np.load(wide.REFERENCE_PANEL)
    ref_days = pd.DatetimeIndex(ref["dates"])
    weekdays = wide.weekdays_of(tables)
    chosen = wide.choose(tables, roots, weekdays)
    rules = wide.day_rules(chosen, roots)

    # the copy of the panel rules against the existing panel, for the 18 original roots
    ok18 = rules["ok"][wide.ORIGINAL].all(axis=1)
    days18 = weekdays[ok18.to_numpy()]
    arr = wide.panel_arrays(chosen, wide.ORIGINAL, ref_days) if set(ref_days) <= set(weekdays) else None
    check = {"weekdays": int(len(weekdays)), "days_kept_by_the_18_original_roots_here": int(len(days18)), "reference_days": int(len(ref_days)),
             "same_days": bool(len(days18) == len(ref_days) and (days18 == ref_days).all()),
             "reference_days_failing_here": [str(d.date()) for d in ref_days if d not in set(days18)],
             "kept_here_not_in_reference": [str(d.date()) for d in days18 if d not in set(ref_days)]}
    if arr is not None:
        check.update({"returns_equal_on_reference_days": bool(np.array_equal(arr["ret"], ref["ret"])),
                      "max_abs_return_difference": float(np.abs(arr["ret"] - ref["ret"]).max()),
                      "contracts_equal": bool(np.array_equal(arr["contract"], ref["contract"])),
                      "ranks_equal": bool(np.array_equal(arr["rank"], ref["rank"]))})
    (OUT / "universe_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1), flush=True)

    # the rule, on the reference days
    ok = rules["ok"].reindex(ref_days).fillna(False).astype(bool)
    traded = {r: chosen[r]["traded"].reindex(ref_days).fillna(False).to_numpy().astype(bool) for r in cands}
    edge = pd.Series({r: float((traded[r][:, :10].any(1) & traded[r][:, -10:].any(1)).mean()) for r in cands})
    activity = pd.Series({r: float(traded[r].mean()) for r in cands})
    res = wide.select_universe(ok, edge, activity, {g: [r for r in m if r in cands] for g, m in wide.CANDIDATES.items()})
    table = res["table"]
    # descriptive columns (not used by the rule)
    for r in cands:
        px = chosen[r]["px"].reindex(ref_days).to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = np.diff(np.log(px), axis=1)
        table.loc[r, "zero_return_share"] = float((ret == 0).mean())
        table.loc[r, "vol_annual"] = float(np.sqrt(np.nanmean(np.nansum(ret ** 2, axis=1)) * 252))
        table.loc[r, "days_on_v1"] = int((chosen[r]["info"]["rank"].reindex(ref_days) == 1).sum())
        f = ~ok[r].to_numpy()
        table.loc[r, "fail_activity"] = int((rules["activity"][r].reindex(ref_days).to_numpy() < wide.MIN_ACTIVE)[f].sum())
        table.loc[r, "fail_gap"] = int((rules["gap"][r].reindex(ref_days).to_numpy() >= wide.MAX_GAP)[f].sum())
    table.to_csv(OUT / "universe_rule.csv", index_label="root")
    order = wide.ORIGINAL + res["order"]
    sizes = wide.nested_sizes(len(order))
    joint = ok[order].all(axis=1)
    universe = {"written": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "order": order, "added": res["order"], "sizes": sizes,
                "nested": {str(n): order[:n] for n in sizes}, "removed_by_R3": res["removed_r3"], "over_the_cap": res["over_cap"],
                "candidates_without_files": missing, "reference_days": int(len(ref_days)),
                "reference_days_kept_by_the_largest_universe": int(joint.sum()),
                "reference_days_kept_by_size": {str(n): int(ok[order[:n]].all(axis=1).sum()) for n in sizes},
                "groups": {**{r: g for g, m in wide.CANDIDATES.items() for r in m},
                           **{r: g for g, m in {"crypto": ["BTC", "ETH"], "fx": ["6E", "6J", "6B", "6A", "6C"], "energy": ["CL", "NG"],
                                                "metals": ["GC", "SI", "HG"], "agriculture": ["ZC", "ZS", "ZW"], "equity": ["ES", "NQ", "RTY"]}.items() for r in m}},
                "rule": {"R1_min_share": wide.R1_MIN_SHARE, "R2_max_fail": wide.R2_MAX_FAIL, "R3_min_days": wide.R3_MIN_DAYS, "max_added": wide.MAX_ADDED}}
    for path in (wide.universe_path(), OUT / "universe.json"):
        path.write_text(json.dumps(universe, indent=1))
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(table.to_string())
    print(f"universe: {len(order)} roots, sizes {sizes}; reference days kept {int(joint.sum())} of {len(ref_days)}")
    print("additions in order:", " ".join(res["order"]))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
