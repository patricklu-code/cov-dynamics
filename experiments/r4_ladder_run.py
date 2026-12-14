"""r4_ladder_run: every rung of the ladder (spdcov.r4_ladder) on development series, per fold (exploratory, A16).

    py -m experiments.r4_ladder_run --configs tick_half tick_w70 tick_w35 v2_w70 [--jobs 12] [--folds N]

Development names only (`tick_*`, `v2_*`); any other name is refused. Standard folds, the frozen model objects of
experiments.r3_rob_models.final and spdcov.base_models.HarCore (imported, not changed). One worker per series and
fold. Writes results/r4_ladder/raw/<name>.npz (per-window Stein and Frobenius losses of every rung and of the two
frozen reference files, directional losses of part 2, sizes of the factor) and <name>.json (checks against the
frozen forecast files, choices of the scalar step). Deterministic.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments import r3_rob_models as M
from spdcov import evaluate as ev
from spdcov import r4_ladder as L
from spdcov.data import ROOT, forecast_path, standard_folds, standard_series
from spdcov.riem_round2 import sanitize

OUT = ROOT / "results" / "r4_ladder"
REFS = ("base_har_arith", "r3_rob_slot")
Q_MODELS = tuple(f"{b}:{k}" for b in ("H", "B") for k in L.PART2) + ("Hn:full", "H:full+k")


DROP = "HG"


def reldiff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


def task(name: str, i: int) -> dict:
    L.check_name(name)
    t0 = time.time()
    series = standard_series(name)
    fold = standard_folds(series)[i]
    cov, test = series.cov, np.asarray(fold.test)
    model = M.final(series.per_day)["r3_rob_slot"]
    res = L.run_fold(cov, series.slot, fold, model, roots=list(series.roots))
    c = cov[test]
    final = res["final"]
    replaced = {}
    for k in list(final):                                   # the frozen scripts' last step, on every rung
        tmp = {k: np.full(cov.shape, np.nan)}
        tmp[k][test] = final[k]
        replaced[k] = sanitize(tmp, cov, test)[k]
        final[k] = tmp[k][test]
    refs = {}
    for m in REFS:
        with np.load(forecast_path(name, m)) as z:
            refs[m] = L.sym(np.asarray(z["F"][test], float))
    checks = {"B:full_vs_frozen_file_rel": reldiff(final["B:full"], refs["r3_rob_slot"]),
              "B:full_vs_frozen_file_airm": float(np.max(L.airm.dist(final["B:full"], refs["r3_rob_slot"]))),
              "B:full_vs_frozen_predict_rel": reldiff(final["B:full"], res["frozen"]),
              "H:none_vs_frozen_file_rel": reldiff(final["H:none"], refs["base_har_arith"]),
              "H:none_vs_frozen_file_airm": float(np.max(L.airm.dist(final["H:none"], refs["base_har_arith"])))}
    final.update({f"ref:{m}": f for m, f in refs.items()})
    names = list(final)
    stein = np.stack([ev.loss_qlike(final[k], c) for k in names])
    frob = np.stack([ev.loss_frobenius(final[k], c) for k in names])
    keep = np.array([j for j, r in enumerate(series.roots) if r != DROP])   # same forecasts scored on the block without copper
    sub = lambda a: a[:, keep][:, :, keep]
    stein_x = np.stack([ev.loss_qlike(sub(final[k]), sub(c)) for k in names])
    u, labels, info = res["dirs"]
    qn = [f"ref:{m}" for m in REFS] + [k for k in Q_MODELS if k in final]
    q = np.stack([L.q_dir(final[k], c, u) for k in qn]).astype(np.float32)
    return {"fold": i, "names": names, "stein": stein, "frob": frob, "stein_x": stein_x, "q_names": qn, "q": q, "labels": labels, "ksize": res["ksize"],
            "kappa": res["kappa"], "checks": checks, "replaced": {k: v for k, v in replaced.items() if v}, "test": test,
            "eigenvalues": info["eigenvalues"], "bank_hl": res["bank_hl"], "har_coef": res["har_coef"], "sec": round(time.time() - t0, 1)}


def assemble(name: str, parts: list[dict]) -> None:
    series = standard_series(name)
    parts = sorted(parts, key=lambda p: p["fold"])
    names, qn, labels = parts[0]["names"], parts[0]["q_names"], parts[0]["labels"]
    assert all(p["names"] == names and p["q_names"] == qn and p["labels"] == labels for p in parts)
    test = np.concatenate([p["test"] for p in parts])
    fold_id = np.concatenate([np.full(len(p["test"]), p["fold"]) for p in parts])
    dates = np.asarray(series.dates)[series.day[test]].astype("datetime64[D]").astype(str)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "raw" / f"{name}.npz", names=np.array(names), stein=np.concatenate([p["stein"] for p in parts], 1),
                        frob=np.concatenate([p["frob"] for p in parts], 1), stein_x=np.concatenate([p["stein_x"] for p in parts], 1), q_names=np.array(qn), q=np.concatenate([p["q"] for p in parts], 1),
                        labels=np.array(labels), test=test, fold=fold_id, slot=series.slot[test], date=dates, roots=np.array(series.roots),
                        ksize_B=np.concatenate([p["ksize"]["B"] for p in parts]), ksize_H=np.concatenate([p["ksize"]["H"] for p in parts]),
                        eigenvalues=np.stack([p["eigenvalues"] for p in parts]))
    checks = {k: max(p["checks"][k] for p in parts) for k in parts[0]["checks"]}
    meta = {"config": name, "T": len(series.cov), "n": int(series.cov.shape[1]), "per_day": int(series.per_day), "folds": len(parts),
            "n_test": int(len(test)), "roots": list(series.roots), "checks_max_over_folds": checks,
            "checks_per_fold": [p["checks"] for p in parts], "replaced_by_last_matrix": [p["replaced"] for p in parts],
            "kappa_half_life_per_fold": {k: [p["kappa"][k]["hl"] for p in parts] for k in parts[0]["kappa"]},
            "frozen_bank_half_life_per_fold": [p["bank_hl"] for p in parts], "har_coef_per_fold": [p["har_coef"] for p in parts],
            "seconds_per_fold": [p["sec"] for p in parts]}
    (OUT / "raw" / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"{name}: {len(parts)} folds, {len(test)} test windows, {len(names)} rungs; " + "  ".join(f"{k} {v:.2e}" for k, v in checks.items())
          + f"; replaced {sum(sum(p['replaced'].values()) for p in parts)}", flush=True)


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--folds", type=int, default=None)
    args = ap.parse_args()
    for name in args.configs:
        L.check_name(name)
    tasks = []
    for name in args.configs:
        n = len(standard_folds(standard_series(name)))
        tasks += [(name, i) for i in range(n if args.folds is None else min(n, args.folds))]
    tasks.sort(key=lambda t: -t[1])                         # the late folds are the long ones
    res = Parallel(n_jobs=min(args.jobs, 12, len(tasks)))(delayed(task)(name, i) for name, i in tasks)
    for name in args.configs:
        assemble(name, [r for (c, _), r in zip(tasks, res) if c == name])


if __name__ == "__main__":
    main()
