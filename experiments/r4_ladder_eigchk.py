"""r4_ladder_eigchk: which assets the eigenvectors 7, 8 and 18 of the training mean (correlation scale) load on, in
three folds of two development series. Prints only.

    py -m experiments.r4_ladder_eigchk
"""
import numpy as np
from spdcov import r4_ladder as L
from spdcov.data import standard_folds, standard_series
for name in ("tick_w70", "tick_half"):
    L.check_name(name)
    s = standard_series(name)
    for i in (0, 7, 14):
        f = standard_folds(s)[i]
        u, labels, info = L.directions(s.cov[np.asarray(f.train)], list(s.roots))
        d = np.sqrt(np.diag(s.cov[np.asarray(f.train)].mean(0)))
        for k in (7, 8, 18):
            v = u[:, labels.index(f"eig{k}")] * d        # loadings in correlation scale
            v = v / np.linalg.norm(v)
            top = np.argsort(-np.abs(v))[:4]
            print(name, "fold", i, f"eig{k}", " ".join(f"{s.roots[t]}:{v[t]:+.2f}" for t in top))
