"""r4_ladder_hg_diag: copper (HG) in the windows of each slot on two development series: how far the largest realised
variances are from the median, and the sign and size of the forecast error of base_har_arith and r3_rob_slot on the
copper variance in the last and in the second window of the session (test windows of the standard folds).

    py -m experiments.r4_ladder_hg_diag > results/r4_ladder/hg_diag.txt
"""
import numpy as np
from spdcov import evaluate as ev
from spdcov import r4_ladder as L
from spdcov.data import forecast_path, standard_folds, standard_series
for name in ("tick_w70", "tick_w35"):
    L.check_name(name)
    s = standard_series(name)
    idx = ev.test_index(standard_folds(s))
    j = list(s.roots).index("HG")
    v = s.cov[:, j, j]
    last = s.slot == s.per_day - 1
    dates = np.asarray(s.dates).astype("datetime64[D]").astype(str)
    print(name, "per_day", s.per_day, "window", s.window)
    for k in range(s.per_day):
        m = s.slot == k
        x = v[m]
        top = np.argsort(x)[-3:][::-1]
        print(f"  slot {k}: HG variance mean/median {x.mean() / np.median(x):8.1f}  max/median {x.max() / np.median(x):9.1f}  top days",
              [(str(dates[s.day[np.flatnonzero(m)[t]]]), round(float(x[t] / np.median(x)), 1)) for t in top],
              " | same for ES:", round(float(s.cov[m, list(s.roots).index('ES'), list(s.roots).index('ES')].mean() / np.median(s.cov[m, list(s.roots).index('ES'), list(s.roots).index('ES')])), 1))
    for model in ("base_har_arith", "r3_rob_slot"):
        with np.load(forecast_path(name, model)) as z:
            f = np.asarray(z["F"][idx], float)[:, j, j]
        r = np.log(f / v[idx])
        for k in (s.per_day - 1, 1):
            m = s.slot[idx] == k
            print(f"  {model} slot {k}: median log(F_HG / S_HG) {np.median(r[m]):+.2f}, mean {r[m].mean():+.2f}, share F > S {np.mean(r[m] > 0):.2f}, mean S/F {np.mean(np.exp(-r[m])):.2f}")
