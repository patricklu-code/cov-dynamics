"""s_check_scorer: does the frozen scorer run on series with the names, the roots and the layout of s1..s4?

    py -m experiments.s_check_scorer [--days 260] [--keep]

SYNTHETIC matrices only. No market data and no file of data/cov is read here: `standard_series` as the scorer sees
it is replaced, in this process, by a function that returns simulated series (one factor plus idiosyncratic
variances, slowly moving log volatilities, a pattern over the four windows of the day; 140 Gaussian returns per
window; shrunk 0.05 like the real series) under the names `s1_tick_w70` and `s2_tick_w70`, eleven roots named as the
sector funds, four windows per day, dates in 2001. The numbers it prints mean nothing; what is checked is that every
call of the scorer goes through with eleven roots of which none is HG and none is in the scorer's list of pairs:

  1. experiments.s_periods.register() and the period table of the scorer (`experiments.r4_final.PREFIX`) extended with
     s_periods.scorer_prefixes(), as experiments/r5_final.py does for g1..g3;
  2. the hashes of the two frozen files against results/r4_ladder/FROZEN.md (`frozen_ok`);
  3. `task` for every fold of both series (all models and rungs of the scorer), `assemble`, `Run`, `report` under the
     joint period `s`, written to <staging folder>/scorer_check (removed at the end unless --keep).
Not exercised: the three writers behind `r3_avg` (they take any name that standard_series knows and ran on the root
sets of g1..g3; here they would write into results/forecasts).
"""
from __future__ import annotations

import argparse
import shutil
import time

import numpy as np

from experiments import s_periods as sp


def synthetic(name: str, days: int, seed: int):
    from spdcov.data import CovSeries
    from spdcov.rcov import shrink_to_diagonal
    rng = np.random.default_rng(seed)
    n, k, m = len(sp.SECTORS), 4, 140
    load = 0.6 + 0.4 * rng.random(n)
    slot = np.array([1.6, 0.9, 0.7, 0.8])
    t_all = days * k
    lv, lvi = np.zeros(t_all), np.zeros((t_all, n))
    for t in range(1, t_all):
        lv[t] = 0.97 * lv[t - 1] + 0.15 * rng.standard_normal()
        lvi[t] = 0.95 * lvi[t - 1] + 0.10 * rng.standard_normal(n)
    cov = np.empty((t_all, n, n))
    for t in range(t_all):
        sig = 1e-5 * slot[t % k] * (np.exp(lv[t]) * np.outer(load, load) + np.diag(0.5 * np.exp(lvi[t])))
        r = rng.multivariate_normal(np.zeros(n), sig / m, size=m)
        cov[t] = r.T @ r
    dates = np.busday_offset("2001-01-02", np.arange(days) + 300 * seed, roll="forward")
    return CovSeries(shrink_to_diagonal(cov, 0.05), np.repeat(np.arange(days), k), np.tile(np.arange(k), days), dates, list(sp.SECTORS), 70, 0.5, 0.05, label=name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=260)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    sp.register()
    import experiments.r4_final as R
    from experiments.s_download import STAGE
    from spdcov.data import standard_folds
    R.PREFIX.update(sp.scorer_prefixes())
    tmp = STAGE / "scorer_check"
    if tmp.exists():
        shutil.rmtree(tmp)
    R.OUT, R.FC = tmp / "out", tmp / "forecasts"
    series = {"s1_tick_w70": synthetic("s1_tick_w70", args.days, 1), "s2_tick_w70": synthetic("s2_tick_w70", args.days, 2)}

    def fake(name: str):
        return series[name]                                   # KeyError for anything else: no file is read

    R.standard_series = fake
    names = list(series)
    print("frozen hashes equal to FROZEN.md:", R.frozen_ok(), flush=True)
    for name in names:
        R.check("s", name)
        R.check(name[:2], name)
        s = R.load("s", name)
        assert list(s.roots) == sp.SECTORS and R.DROP not in s.roots
        folds = standard_folds(s)
        parts = [R.task("s", name, (), i) for i in range(len(folds))]
        R.assemble("s", name, (), parts)
        print(f"{name}: {len(folds)} folds, models {len(parts[0]['names'])}, pairs {parts[0]['pairs']}, {time.time() - t0:.0f} s", flush=True)
    runs = [R.Run("s", n) for n in names]
    num = R.report("s", runs, "all")
    summary = R.OUT / "s" / "summary_all.md"
    text = summary.read_text().splitlines()
    print("\n".join(text[:14]))
    print(f"... {len(text)} lines; comparisons {len(num)}; files: {sorted(p.name for p in (R.OUT / 's').iterdir())}")
    assert summary.exists() and (R.OUT / "s" / "comparisons_all.csv").exists() and all((R.OUT / "s" / n / "windows.npz").exists() for n in names)
    print(f"scorer check passed on synthetic series in {time.time() - t0:.0f} s", flush=True)
    if not args.keep:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
