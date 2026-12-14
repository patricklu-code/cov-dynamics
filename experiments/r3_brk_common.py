"""Shared pieces of the break experiments (amendment A5, round three): development series, stored forecasts and
per-window losses of the other ideas (read-only), the event definition, the stored events.

Development names only (`v2_*`, `tick_*`); every other name is refused.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spdcov import evaluate as ev
from spdcov.data import ROOT, standard_folds, standard_series

OUT = ROOT / "results" / "r3_breaks"
FORECASTS = ROOT / "results" / "forecasts"
DEV = ["v2_daily", "v2_half", "v2_w70", "v2_six35", "tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35", "tick_six15"]
KNOWN_BREAKS = ["2025-04-03", "2025-10-02", "2026-03-06"]
EVENT_REFS = ("fin_riem_ar_xs", "base_ewma")
SEED = 0
SESSION_MINUTES = 280

# The event definition (fixed on 2026-11-29 before any loss after an event was computed; results/r3_breaks/EVENT_DEFINITION.md).
# k: allowance of the CUSUM; arl_days: trading days between false alarms of one stream under exchangeable noise (sets the
# threshold per series: ARL = arl_days * windows per day); merge_days: onsets closer than this are one event;
# win_days / min_days: the trailing distribution of the running calibration; pivotal_zcap: cap of the pivotal z.
EVENT = {"k": 0.5, "arl_days": 1000, "merge_days": 5, "win_days": 60, "min_days": 20, "pivotal_zcap": 2.5}
PRIMARY_REF, PRIMARY_CALIB = "fin_riem_ar_xs", "R"
POST_DAYS = 5          # "post-event windows": the first 5 trading days (in windows: 5 * windows per day) from the onset
STUDY_DAYS = 20        # the event study runs from 20 days before to 20 days after


def check_name(name: str) -> None:
    if not name.startswith(("v2_", "tick_")):
        raise SystemExit(f"{name}: not a development name; the break experiments load `v2_*` and `tick_*` only")


class Data:
    """A development series with its folds and the calendar of its rows."""

    def __init__(self, name: str):
        check_name(name)
        s = standard_series(name)
        self.name, self.series = name, s
        self.cov, self.slot, self.day = s.cov, s.slot, s.day
        self.T, self.n = s.cov.shape[:2]
        self.per_day = s.per_day
        self.window = float(s.window)                       # minutes per window
        self.shrink = float(s.shrink)
        self.folds = standard_folds(s)
        self.idx = ev.test_index(self.folds)
        assert (np.diff(self.idx) == 1).all(), "the test rows are expected to be contiguous"
        self.fold_pos = [np.flatnonzero(np.isin(self.idx, f.test)) for f in self.folds]
        self.block = max(10, 5 * self.per_day)
        self.day_dates = np.asarray(s.dates).astype("datetime64[D]")
        self.dates = self.day_dates[s.day]                  # date of every row

    def day_index(self, date: str) -> int:
        """Index of the first trading day on or after `date`."""
        return int(np.searchsorted(self.day_dates, np.datetime64(date)))


def event_h(per_day: int) -> float:
    """CUSUM threshold of a series with `per_day` windows a day."""
    from spdcov.breaks import cusum_h
    return cusum_h(EVENT["arl_days"] * per_day, EVENT["k"])


def group_of(name: str) -> str:
    """Sampling class of a series, for tables by clock time."""
    b = name.split("_", 1)[1]
    return {"daily": "daily (280 min)", "half": "140 min", "w70": "70 min", "w35": "35 min", "six35": "35 min", "w15": "15 min",
            "six15": "15 min"}[b]


GROUPS = ["daily (280 min)", "140 min", "70 min", "35 min", "15 min"]


# ---------------------------------------------------------------------------------------------- stored forecasts and losses

def old_models(config: str) -> list[str]:
    """Models of the old lists with a stored forecast (results/forecasts/<config>/: base_*, fin_*, ae_final_*)."""
    d = FORECASTS / config
    return sorted(p.stem for p in d.glob("*.npz") if p.stem.startswith(("base_", "fin_", "ae_final_")))


def load_forecast(config: str, model: str, idx: np.ndarray, folder: Path | None = None) -> np.ndarray | None:
    p = (FORECASTS if folder is None else folder) / config / f"{model}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        f = z["F"][idx]
    if not np.isfinite(f).all() or np.linalg.eigvalsh(f)[:, 0].min() <= 0:
        return None
    return f


R3_EIG = ROOT / "results" / "r3_eigframe" / "dev"
R3_ROB = ROOT / "results" / "r3_robust" / "dev"
R3_STEIN = ROOT / "results" / "r3_stein" / "forecasts"
ROB_ROUND = "r3"       # the round of the robust idea that covers all eleven series


def r3_losses(data: Data) -> dict:
    """Per-window Stein loss on the test rows of every stored round-three development variant:
    `eig:<variant>` (results/r3_eigframe/dev), `rob:<variant>` (results/r3_robust/dev/r3), `stein:<variant>`
    (computed here from results/r3_stein/forecasts). Files that do not cover the test rows are skipped."""
    out = {}
    d = R3_EIG / data.name
    if d.exists():
        for p in sorted(d.glob("*.npz")):
            try:
                with np.load(p) as z:
                    q = z["qlike"]
            except Exception:  # noqa: BLE001  (a file being written by its owner)
                continue
            if len(q) == len(data.idx) and np.isfinite(q).all():
                out["eig:" + p.stem] = q
    p = R3_ROB / ROB_ROUND / f"{data.name}.npz"
    if p.exists():
        with np.load(p) as z:
            if np.array_equal(z["idx"], data.idx):
                for k in z.files:
                    if k.startswith("q__") and np.isfinite(z[k]).all():
                        out["rob:" + k[3:]] = z[k]
    d = R3_STEIN / data.name
    if d.exists():
        c = data.cov[data.idx]
        for p in sorted(d.glob("*.npz")):
            try:
                f = load_forecast(data.name, p.stem, data.idx, R3_STEIN)
            except Exception:  # noqa: BLE001
                f = None
            if f is not None:
                out["stein:" + p.stem] = ev.loss_qlike(f, c)
    return out


def all_losses(data: Data, refresh: bool = False) -> dict:
    """Per-window Stein loss of every stored model on the test rows: the old lists by name, the round-three
    variants with their idea as a prefix. Cached in results/r3_breaks/losses/<config>.npz."""
    path = OUT / "losses" / f"{data.name}.npz"
    if path.exists() and not refresh:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    out = {}
    c = data.cov[data.idx]
    for m in old_models(data.name):
        f = load_forecast(data.name, m, data.idx)
        if f is not None:
            out[m] = ev.loss_qlike(f, c)
    out.update(r3_losses(data))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


# ---------------------------------------------------------------------------------------------- events on disk

def events_path(config: str) -> Path:
    return OUT / "events" / f"{config}.json"


def load_events(config: str, ref: str, calib: str) -> list[dict]:
    """The events of one series: dicts with type, onset and alarm as positions in the test rows."""
    j = json.loads(events_path(config).read_text())
    return j["events"][ref][calib]


def episodes(events: list[dict], gap: int) -> list[dict]:
    """Events of all types merged: an event whose onset is fewer than `gap` rows after the onset of the episode
    before belongs to it. Each episode: onset (the first), alarm (the first alarm of its events), types."""
    out = []
    for e in sorted(events, key=lambda e: e["onset"]):
        if out and e["onset"] - out[-1]["onset"] < gap:
            out[-1]["types"] = sorted(set(out[-1]["types"]) | {e["type"]})
            out[-1]["alarm"] = min(out[-1]["alarm"], e["alarm"])
            continue
        out.append({"onset": e["onset"], "alarm": e["alarm"], "types": [e["type"]], "onset_date": e["onset_date"], "onset_slot": e["onset_slot"]})
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return str(o)
    path.write_text(json.dumps(obj, indent=1, default=default))


def pct(x: float, digits: int = 1) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"
