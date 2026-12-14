"""r3_rob_tables: every comparison table of the robust-filter line from the stored per-window losses.

    py -m experiments.r3_rob_tables [--hold]

No model is run. Reads results/r3_robust/dev/<round>/ (and, with --hold, results/r3_robust/hold/) and the reference
forecasts; writes results/r3_robust/tables/<name>.md with the functions of r3_rob_report:

    lad_dev_*, lad_nohg_*     the ingredient ladder on the eleven development series and on the eight series with
                              copper removed: losses, relative to each reference and to the previous step, pooled
    cand_dev_*, cand_nohg_*   the four candidates: the same, the plan's criterion, pairs with block-bootstrap
                              intervals, Diebold-Mariano and folds won
    <round>_stein             the exploratory rounds (on the series they were run on)
    hold_*                    the validation run (--hold only)
"""
from __future__ import annotations

import argparse

from experiments import r3_rob_common as C
from experiments import r3_rob_report as R

OUT = C.OUT / "tables"
CANDS = ["bank", "slot", "slot_rob", "lead_rob"]
BASE = {"r1": "ls", "r2": "ls", "r3": "ls", "r4": "ls", "r5": "mem", "r6": "b7_ls", "r7": "b7_ls", "r8": "b7_ls", "r9": "b7_ls",
        "r10": "b7_ls", "r11": "s_c6_120", "r12": "s_c6_120", "r13": "slot"}


def emit(name: str, data: dict, against, pairs=(), criterion=(), loss="qlike") -> None:
    if not data:
        return
    text = R.tables(data, list(against), loss, list(pairs), list(criterion))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text(f"# {name} ({len(data)} series: {', '.join(data)})\n\n" + text + "\n")
    print(f"wrote {name}.md", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    want = lambda k: args.only is None or k in args.only
    pairs = [(c, r) for c in CANDS for r in C.MAIN_REFS]
    if args.hold:
        data = R.load_round("", None, hold=True)
        emit("hold_stein", data, C.MAIN_REFS + ["bank", "slot"], pairs, CANDS)
        emit("hold_frobenius", data, ["fin_riem_ar_xs", "base_har_wins99", "base_har_arith"], pairs, CANDS, loss="frobenius")
        return
    if want("lad"):
        for tag, configs in (("dev", C.DEV), ("nohg", C.NOHG)):
            data = R.load_round("lad", configs)
            emit(f"lad_{tag}_stein", data, C.MAIN_REFS + ["ls", "bank", "p05_slot"])
            emit(f"lad_{tag}_frobenius", data, ["fin_riem_ar_xs", "base_har_wins99", "bank"], loss="frobenius")
    if want("cand"):
        for tag, configs in (("dev", C.DEV), ("nohg", C.NOHG)):
            data = R.load_round("cand", configs)
            emit(f"cand_{tag}_stein", data, C.MAIN_REFS + ["bank", "slot"], pairs, CANDS)
            emit(f"cand_{tag}_frobenius", data, ["fin_riem_ar_xs", "base_har_wins99", "base_har_arith"], pairs, CANDS, loss="frobenius")
    for rnd, base in BASE.items():
        if want(rnd):
            emit(f"{rnd}_stein", R.load_round(rnd), ["fin_riem_ar_xs", "base_har_wins99", base])


if __name__ == "__main__":
    main()
