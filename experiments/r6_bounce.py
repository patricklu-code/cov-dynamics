"""r6_bounce: the bounce rule of amendment A19 (results/CONFIRMATION_PLAN_2.md), as a count on one-minute panels.

A19: "a one-minute return r_t of a root is a bounce if |r_t| is above 30 basis points and above 10 times the root's
median absolute one-minute return of that day, and the next non-zero return within three minutes has the opposite
sign and at least 80% of its size; a day is dropped for all roots if any root has a bounce in the session".

Exactly as implemented (`bounce_mask`), on the panel's array `ret` (days, minutes, roots) of one-minute log returns
of the session (08:35 to 13:15 Chicago, 280 returns):
  1. m = median over the 280 returns of the day of |r| for that root, zeros included (the returns of a minute
     without a trade are zero and count);
  2. r_t is a candidate if |r_t| > 0.0030 and |r_t| > 10 m;
  3. among r_{t+1}, r_{t+2}, r_{t+3} (fewer at the end of the session) take the first that is not exactly zero; if
     there is none, r_t is not a bounce; r_t is a bounce if that return has the opposite sign and its absolute
     value is at least 0.8 |r_t|;
  4. a day is a bounce day of a root if the root has at least one bounce on it; a day is a bounce day of the panel
     if any root of the panel has one.
No price is edited and nothing is fitted. A jump that does not come back within three minutes is not a bounce
(counted separately here as `candidates_not_bounce`, for information only).

    py -m experiments.r6_bounce count --panels g1 g2 g3            # names bars_1m_<name>.npz in data/panel, or paths
    py -m experiments.r6_bounce count --all --out results/r5_data/bounce_counts.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BP, MULT, WITHIN, SHARE = 30e-4, 10.0, 3, 0.8          # the thresholds of A19


def candidate_mask(ret: np.ndarray) -> np.ndarray:
    a = np.abs(ret)
    med = np.median(a, axis=1, keepdims=True)
    return (a > BP) & (a > MULT * med)


def bounce_mask(ret: np.ndarray) -> np.ndarray:
    """(days, minutes, roots) bool: True where the one-minute return is a bounce under A19."""
    cand = candidate_mask(ret)
    out = np.zeros(ret.shape, bool)
    n = ret.shape[1]
    for d, t, j in zip(*np.nonzero(cand)):
        nxt = ret[d, t + 1:min(n, t + 1 + WITHIN), j]
        nz = nxt[nxt != 0]
        if len(nz) and np.sign(nz[0]) == -np.sign(ret[d, t, j]) and abs(nz[0]) >= SHARE * abs(ret[d, t, j]):
            out[d, t, j] = True
    return out


def panel_file(name: str) -> Path:
    p = Path(name)
    if p.suffix == ".npz":
        return p if p.is_absolute() else ROOT / p
    return ROOT / "data" / "panel" / (f"bars_1m_{name}.npz" if name else "bars_1m.npz")


def summary(path: Path) -> dict:
    z = np.load(path)
    ret, dates, roots = z["ret"], [str(d) for d in z["dates"]], [str(r) for r in z["roots"]]
    if len(dates) == 0:
        return {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "days": 0, "roots": roots,
                "bounces": 0, "bounce_days": 0, "bounces_by_root": {r: 0 for r in roots}, "bounce_days_by_root": {r: 0 for r in roots},
                "candidates_not_bounce": 0, "candidates_not_bounce_by_root": {r: 0 for r in roots}, "first": None, "last": None,
                "days_by_number_of_roots": {}, "bounce_dates": []}
    b = bounce_mask(ret)
    c = candidate_mask(ret) & ~b
    day_root = b.any(1)                       # (days, roots)
    day = day_root.any(1)
    size = np.abs(ret[b])
    return {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "days": len(dates), "first_day": dates[0],
            "last_day": dates[-1], "roots": roots,
            "bounces": int(b.sum()), "bounce_days": int(day.sum()),
            "bounces_by_root": {r: int(b[:, :, j].sum()) for j, r in enumerate(roots)},
            "bounce_days_by_root": {r: int(day_root[:, j].sum()) for j, r in enumerate(roots)},
            "bounce_days_one_root_only": {r: int((day_root[:, j] & (day_root.sum(1) == 1)).sum()) for j, r in enumerate(roots)},
            "days_by_number_of_roots": {str(k): int(n) for k, n in zip(*np.unique(day_root.sum(1)[day], return_counts=True))},
            "bounce_size_bp_median": float(np.median(size) * 1e4) if len(size) else None,
            "bounce_size_bp_max": float(size.max() * 1e4) if len(size) else None,
            "first": dates[int(np.flatnonzero(day)[0])] if day.any() else None, "last": dates[int(np.flatnonzero(day)[-1])] if day.any() else None,
            "bounce_days_by_year": {y: int(sum(1 for k in np.flatnonzero(day) if dates[k][:4] == y)) for y in sorted({d[:4] for d in dates})},
            "candidates_not_bounce": int(c.sum()), "candidates_not_bounce_days": int(c.any((1, 2)).sum()),
            "candidates_not_bounce_by_root": {r: int(c[:, :, j].sum()) for j, r in enumerate(roots)},
            "bounce_dates": [dates[k] for k in np.flatnonzero(day)]}


def existing_panels() -> dict[str, Path]:
    """Every panel of spdcov.data.PANELS as the frozen module defines it, plus f1, f2 (registered by r4_data_build)."""
    import experiments.r4_data_build  # noqa: F401  (registers f1, f2; nothing is run)
    from spdcov import data as sd
    label = {"": "dev (bars_1m)", "v2_": "v2", "hold_": "hold", "all_": "all", "pre_": "pre", "pre17_": "pre17", "f1_": "f1", "f2_": "f2"}
    return {label.get(k, k.rstrip("_")): v for k, v in sd.PANELS.items() if k in label}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["count"])
    ap.add_argument("--panels", nargs="+", default=[])
    ap.add_argument("--all", action="store_true", help="the panels of spdcov.data.PANELS and f1, f2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    todo = {n: panel_file(n) for n in args.panels}
    if args.all:
        todo.update(existing_panels())
    res = {}
    for name, path in todo.items():
        s = summary(path)
        res[name] = s
        print(f"{name}: {s['days']} days ({s.get('first_day')} .. {s.get('last_day')}), {len(s['roots'])} roots: {s['bounces']} bounces on {s['bounce_days']} days; "
              f"bounce days by root {({r: n for r, n in s['bounce_days_by_root'].items() if n})}; "
              f"first {s['first']}, last {s['last']}; jumps that do not come back (not bounces) {s['candidates_not_bounce']}", flush=True)
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"rule": {"bp": BP * 1e4, "times_median": MULT, "within_minutes": WITHIN, "share": SHARE}, "panels": res}, indent=1))


if __name__ == "__main__":
    main()
