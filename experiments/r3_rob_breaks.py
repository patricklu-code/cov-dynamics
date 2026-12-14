"""r3_rob_breaks: behaviour around the three known breaks (2025-04-03, 2025-10-02, 2026-03-06), development names.

    py -m experiments.r3_rob_breaks [--round lad] [--configs ...] [--describe tick_w35 tick_half v2_half tick_six35]

Part A (out of sample; the two breaks inside the test blocks): from the per-window Stein losses of a round of
r3_rob_dev and of the references, for the spans `before` (20 trading days before the break), `d0` (the break day),
`d1-4`, `d5-19`: the loss of every variant relative to the fixed-gain filter `ls`, to fin_riem_ar_xs and to
base_har_wins99, averaged over the series (and the number of series in which the variant is better).

Part B (a description, all three breaks; 2025-04-03 lies in the first training block of every fold, so nothing
about it is out of sample): the time of day is aligned once with the maps of the first fold; in the aligned
coordinates four forecasters are run over the whole series from the identity, each times its online scalar Stein
factor (half-life 10 days):

    fixed      one state, level and shape gains fixed (the medians of the gains the `ls` variant chose per fold)
    adaptive   the same with the gain raised when consecutive whitened innovations agree (eta 0.3, leak 0.9)
    two_rate   the same with the memory term (b, beta: the medians chosen by `mem`)
    bank       the bank of seven rates with tangent-space weights fitted on the first fold's training rows

Response time: with P the Frechet mean of the aligned measurements of trading days 1 to 10 after the break,
D_t = affine-invariant distance from the forecast F_t to P. D_pre = mean of D over the 10 days before the break,
D_post = mean over days 5 to 10 after it. The response time is the number of windows, counted from the first
window of the break day, until the mean of D over one day of windows is below (D_pre + D_post) / 2. Reported with
D_pre and D_post (a break that moves the covariance little has D_pre close to D_post and no meaningful time), and
the Stein loss by span. P uses the future of the break: this is a description, not a forecast evaluation.

Outputs: results/r3_robust/breaks/{TABLE.md, breaks.json, response_<config>.png}.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r3_rob_common as C
from experiments import r3_rob_models as M
from spdcov import robust as rb
from spdcov.riem_models import Ctx
from spdcov.riem_round2 import Aligned, make_labels_slot

OUT = C.OUT / "breaks"
BREAKS = ["2025-04-03", "2025-10-02", "2026-03-06"]
SPANS = {"before": (-20, 0), "d0": (0, 1), "d1-4": (1, 5), "d5-19": (5, 20)}
AGAINST = ["ls", "fin_riem_ar_xs", "base_har_wins99"]


def part_a(rnd: str, configs: list[str]) -> tuple[dict, str]:
    res = {}
    for config in configs:
        p = C.OUT / "dev" / rnd / (config.replace("@", "_") + ".npz")
        if not p.exists():
            continue
        z = np.load(p)
        series, folds, idx = C.setup(config)
        if not np.array_equal(idx, z["idx"]):
            continue
        models = {k[3:]: z[k] for k in z.files if k.startswith("q__")}
        models.update({m: v["qlike"] for m, v in C.ref_losses(config, series, idx, C.MAIN_REFS).items()})
        day_dates = np.asarray(series.dates).astype("datetime64[D]")
        day_of_row = series.day[idx]
        out = {}
        for b in BREAKS:
            d0 = int(np.searchsorted(day_dates, np.datetime64(b)))
            for span, (lo, hi) in SPANS.items():
                sel = (day_of_row >= d0 + lo) & (day_of_row < d0 + hi)
                if sel.sum() >= max(1, (hi - lo) * series.per_day // 2):
                    out[f"{b}|{span}"] = {"n": int(sel.sum()), **{m: float(x[sel].mean()) for m, x in models.items()}}
        res[config] = out
    names = list(dict.fromkeys(m for r in res.values() for cell in r.values() for m in cell if m != "n"))
    L = ["## Part A: Stein loss around the breaks inside the test blocks, relative to a reference", "",
         f"Round `{rnd}`, {len(res)} series. Mean over the series of loss(model) / loss(reference) - 1 in the span "
         "(series with the model better / series with data).", ""]
    for b in BREAKS:
        for span in SPANS:
            key = f"{b}|{span}"
            have = [c for c in res if key in res[c]]
            if not have:
                continue
            L += [f"### {b}, {span} ({len(have)} series)", "", "| model | mean loss | " + " | ".join("vs " + a for a in AGAINST) + " |",
                  "|---|---|" + "---|" * len(AGAINST)]
            for m in names:
                cs = [c for c in have if m in res[c][key]]
                if not cs:
                    continue
                cells = []
                for a in AGAINST:
                    r = np.array([res[c][key][m] / res[c][key][a] - 1 for c in cs if a in res[c][key]])
                    cells.append("" if m == a or not len(r) else f"{100 * r.mean():+.1f}% ({int((r < 0).sum())}/{len(r)})")
                L.append(f"| {m} | {np.mean([res[c][key][m] for c in cs]):.3f} | " + " | ".join(cells) + " |")
            L.append("")
    return res, "\n".join(L)


def _median_member(rnd: str, config: str, name: str, default: dict) -> dict:
    p = C.OUT / "dev" / rnd / (config + ".json")
    try:
        info = json.loads(p.read_text())["info"][name]
        return {k: float(np.median([d["member"][k] for d in info])) for k in default}
    except Exception:
        return dict(default)


def _dist(f: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.sqrt((rb.whitened_logeig(np.broadcast_to(p, f.shape), f) ** 2).sum(-1))


def describe(config: str, rnd: str) -> dict:
    series, folds, idx = C.setup(config)
    cov, per_day = series.cov, series.per_day
    T, n = cov.shape[:2]
    ctx = Ctx(cov, series.slot)
    tf = Aligned(None, make_labels_slot(20), "frtw", stretch=True, tag="slot_min")._tf(ctx, folds[0].train)
    z = tf.z
    eye = np.eye(n)
    g = _median_member(rnd, config, "ls", {"aL": 0.45, "aS": 0.12})
    gm = _median_member(rnd, config, "mem", {"aL": 0.45, "aS": 0.12, "b": -0.3, "beta": 0.1})
    arr = lambda d: {k: [v] for k, v in d.items()}
    kw = dict(p=0.0, psi="clip", init=eye, scale_hl=10.0 * per_day, states=True)
    F = {
        "fixed": rb.spectral_filter(z, arr(g), **kw)["sigma"],
        "adaptive": rb.spectral_filter(z, arr({**g, "eta": 0.3, "leak": 0.9, "beta": 0.3}), adapt="cos", **kw)["sigma"],
        "two_rate": rb.spectral_filter(z, arr(gm), **kw)["sigma"],
    }
    fe = rb.bank_features(z, M.RATES, init=eye, scale_hl=10.0 * per_day)
    tr = np.asarray(folds[0].train)
    rows = tr[tr >= 22 * per_day]
    w = rb.fit_combo_ls(fe["X"][:, rows], fe["tau"][:, rows], fe["W"][rows], None, True)["w"]
    F["bank"] = rb.combine(w, fe["X"], fe["tau"], fe["R"], True)
    loss = {}
    for m in F:
        ell = rb.whitened_logeig(F[m], z)
        k = rb.online_mean(np.exp(ell).mean(-1), 10.0 * per_day)
        F[m] = F[m] * k[:, None, None]
        loss[m] = rb.stein_from_ell(ell, k)
    day_dates = np.asarray(series.dates).astype("datetime64[D]")
    out = {"config": config, "per_day": per_day, "gains_fixed": g, "gains_two_rate": gm, "breaks": {}}
    curves = {}
    for b in BREAKS:
        if not day_dates[0] <= np.datetime64(b) <= day_dates[-1]:
            continue
        d0 = int(np.searchsorted(day_dates, np.datetime64(b)))
        if d0 < 12 or d0 + 21 > len(day_dates):
            continue
        post = np.flatnonzero((series.day >= d0 + 1) & (series.day <= d0 + 10))
        P = rb.spectral_mean(z[post])
        t0 = int(np.flatnonzero(series.day == d0)[0])
        pre = (series.day >= d0 - 10) & (series.day < d0)
        late = (series.day >= d0 + 5) & (series.day <= d0 + 10)
        cell = {"first_window": t0, "in_test": bool(np.isin(t0, idx))}
        curves[b] = {}
        for m in F:
            win = np.arange(t0 - 10 * per_day, min(T, t0 + 20 * per_day))
            D = _dist(F[m][win], P)
            full = _dist(F[m][pre | late], P)
            d_pre, d_post = float(_dist(F[m][pre], P).mean()), float(_dist(F[m][late], P).mean())
            mid = 0.5 * (d_pre + d_post)
            after = D[10 * per_day:]
            run = np.convolve(after, np.ones(per_day) / per_day, mode="valid")
            hit = np.flatnonzero(run <= mid)
            cell[m] = {"D_pre": d_pre, "D_post": d_post, "response_windows": int(hit[0]) if len(hit) and d_pre > d_post else None,
                       **{f"loss_{s}": float(loss[m][(series.day >= d0 + lo) & (series.day < d0 + hi)].mean()) for s, (lo, hi) in SPANS.items()}}
            curves[b][m] = D.reshape(-1, per_day).mean(1) if len(D) % per_day == 0 else D
        out["breaks"][b] = cell
    _figure(config, curves, per_day)
    return out


def _figure(config: str, curves: dict, per_day: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not curves:
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(4.6 * len(curves), 3.4), squeeze=False)
    colors = {"fixed": "0.35", "adaptive": "tab:red", "two_rate": "tab:green", "bank": "tab:blue"}
    for ax, (b, cs) in zip(axes[0], curves.items()):
        for m, d in cs.items():
            ax.plot(np.arange(len(d)) - 10, d, label=m, color=colors[m], lw=1.3)
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.set_title(f"{b}", fontsize=10)
        ax.set_xlabel("trading days from the break")
    axes[0][0].set_ylabel("distance of the forecast to the post-break mean")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Response to the known breaks, {config} (daily means; description, see r3_rob_breaks)", fontsize=10)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"response_{config}.png", dpi=150)
    plt.close(fig)


def table_b(res: list[dict]) -> str:
    L = ["## Part B: response time to the three breaks (description; aligned coordinates, maps of the first fold)", "",
         "Windows from the first window of the break day until the forecast is halfway (in affine-invariant distance to the mean of the "
         "ten days after the break) between its position before the break and its position 5 to 10 days after; in brackets D_pre -> D_post. "
         "Then the Stein loss on the break day and on days 1 to 4.", ""]
    for r in res:
        L += [f"### {r['config']} ({r['per_day']} windows per day; fixed gains {r['gains_fixed']}, two-rate {r['gains_two_rate']})", "",
              "| break | model | response (windows) | D_pre -> D_post | loss before | d0 | d1-4 | d5-19 |", "|---|---|---|---|---|---|---|---|"]
        for b, cell in r["breaks"].items():
            for m in ("fixed", "adaptive", "two_rate", "bank"):
                x = cell[m]
                rt = "-" if x["response_windows"] is None else str(x["response_windows"])
                L.append(f"| {b}{'' if cell['in_test'] else ' (training rows)'} | {m} | {rt} | {x['D_pre']:.2f} -> {x['D_post']:.2f} | "
                         f"{x['loss_before']:.3f} | {x['loss_d0']:.3f} | {x['loss_d1-4']:.3f} | {x['loss_d5-19']:.3f} |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="lad")
    ap.add_argument("--configs", nargs="*", default=C.DEV)
    ap.add_argument("--describe", nargs="*", default=["tick_w35", "tick_half", "v2_half", "tick_six35"])
    ap.add_argument("--tag", default="", help="suffix of the output files (Part A of another round next to the main table)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    a, text_a = part_a(args.round, args.configs)
    b = [describe(c, args.round) for c in args.describe]
    text = "# Behaviour around the known breaks\n\n" + text_a + "\n" + (table_b(b) + "\n" if b else "")
    sfx = "_" + args.tag if args.tag else ""
    (OUT / f"TABLE{sfx}.md").write_text(text)
    C.write_json(OUT / f"breaks{sfx}.json", {"part_a": a, "part_b": b})
    print(f"wrote {OUT / f'TABLE{sfx}.md'} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
