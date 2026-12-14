"""Where does the in-sample gain of the Stein fit over least squares come from? (development names only)

    py -m experiments.r3_stein_diag <config ...>

For the last fold of each configuration, with 64 lags and ridge 0.01: the lag coefficients are fitted by least
squares (with the training scale factor) and by Stein loss (with the intercept) on the training rows. The script
reports the mean loss of both on the training rows and on the fold's test rows and how the difference is
distributed over the windows: the share of the total training gain carried by the 1% and 5% of windows with the
largest gain, the share of the total training loss carried by the 1% of windows with the largest loss, and the
dates of the ten windows with the largest gain. Output: results/r3_stein/diag_concentration.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from experiments import r3_stein_common as c
from spdcov import steinfit as sf
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import loss_qlike
from spdcov.riem_models import Ctx


def one(config: str) -> dict:
    c.guard(config)
    series = standard_series(config)
    fold = standard_folds(series)[-1]
    ctx = Ctx(series.cov, series.slot)
    kw = dict(lags=(64,), ridges=(0.01,))
    ls, st = sf.SteinAR(fit="ls", **kw), sf.SteinAR(**kw)
    pl, ps = ls.fit(ctx, fold.train), st.fit(ctx, fold.train)
    rows = fold.train[fold.train >= ls.warm(ctx)]
    out = {"config": config, "n_train": int(len(rows)), "n_test": int(len(fold.test))}
    for tag, idx in (("train", rows), ("test", fold.test)):
        a = loss_qlike(ls.predict(ctx, pl, idx), series.cov[idx])
        b = loss_qlike(st.predict(ctx, ps, idx), series.cov[idx])
        g = a - b
        order = np.argsort(-g)
        k1, k5 = max(1, len(g) // 100), max(1, len(g) // 20)
        out[tag] = {"loss_ls": float(a.mean()), "loss_stein": float(b.mean()), "gain": float(g.mean()),
                    "gain_share_top1pct": float(g[order[:k1]].sum() / g.sum()), "gain_share_top5pct": float(g[order[:k5]].sum() / g.sum()),
                    "gain_without_top1pct": float(g[order[k1:]].mean()), "gain_median": float(np.median(g)),
                    "share_windows_better": float((g > 0).mean()),
                    "loss_share_top1pct_ls": float(np.sort(a)[-k1:].sum() / a.sum())}
        if tag == "train":
            out["top_windows"] = [{"date": str(series.dates[series.day[idx[j]]]), "slot": int(series.slot[idx[j]]), "loss_ls": float(a[j]),
                                   "loss_stein": float(b[j])} for j in order[:10]]
    wl, ws = sf.implied_weights(pl["theta"]["a"]), sf.implied_weights(ps["theta"]["a"])
    out["weights_ls"], out["weights_stein"] = wl[:6].tolist(), ws[:6].tolist()
    out["b_ls"], out["b_stein"] = float(pl["theta"]["b"][0]), float(ps["theta"]["b"][0])
    return out


def main() -> None:
    res = []
    for config in sys.argv[1:]:
        r = one(config)
        res.append(r)
        tr, te = r["train"], r["test"]
        print(f"{config}: train loss ls {tr['loss_ls']:.3f} stein {tr['loss_stein']:.3f} (gain {tr['gain']:.3f}; top 1% of windows carry "
              f"{100 * tr['gain_share_top1pct']:.0f}%, top 5% {100 * tr['gain_share_top5pct']:.0f}%; without the top 1% {tr['gain_without_top1pct']:+.3f}; "
              f"median {tr['gain_median']:+.4f}; better in {100 * tr['share_windows_better']:.0f}% of windows; top 1% of windows carry "
              f"{100 * tr['loss_share_top1pct_ls']:.0f}% of the loss) | test ls {te['loss_ls']:.3f} stein {te['loss_stein']:.3f}", flush=True)
        print("   weights ls", np.round(r["weights_ls"], 3), "stein", np.round(r["weights_stein"], 3), "b", round(r["b_ls"], 3), round(r["b_stein"], 3))
        print("   top windows:", ", ".join(f"{w['date']}#{w['slot']} {w['loss_ls']:.0f}->{w['loss_stein']:.0f}" for w in r["top_windows"]))
    c.OUT.mkdir(parents=True, exist_ok=True)
    path = c.OUT / "diag_concentration.json"
    old = json.loads(path.read_text()) if path.exists() else []
    keep = [o for o in old if o["config"] not in {r["config"] for r in res}]
    path.write_text(json.dumps(keep + res, indent=1))


if __name__ == "__main__":
    main()
