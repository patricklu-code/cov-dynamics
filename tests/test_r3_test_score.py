"""Tests of experiments/r3_test_score.py on synthetic forecasts with known losses.

Every forecast is a scalar multiple of the realised matrix, F[t] = c[t] C[t], so that
    Stein loss      = n (1 / c + log c - 1)
    Frobenius loss  = (c - 1)^2 ||C||_F^2
are known in closed form (both increase with c for c > 1). No market data and no stored forecast is read: the
series and the folds are injected and the forecast files are written to a temporary folder."""
import numpy as np
import pandas as pd
import pytest

from experiments import r3_test_score as ts
from experiments.r3_rob_common import pooled as pooled_published
from spdcov import evaluate as ev
from spdcov.data import CovSeries

DAYS, TRAIN, BLOCK_DAYS = 40, 10, 5          # six folds of five days
N_FOLDS = (DAYS - TRAIN) // BLOCK_DAYS


def stein(c, n):
    c = np.asarray(c, float)
    return n * (1.0 / c + np.log(c) - 1.0)


def make_series(name: str, per_day: int, n: int, seed: int, days: int = DAYS, start: str = "2021-01-04") -> CovSeries:
    rng = np.random.default_rng(seed)
    t = days * per_day
    x = rng.standard_normal((t, n, 3 * n))
    cov = x @ x.transpose(0, 2, 1) / (3 * n)
    dates = np.datetime64(start) + np.arange(days)
    return CovSeries(cov, np.repeat(np.arange(days), per_day), np.tile(np.arange(per_day), days), dates, [f"A{i}" for i in range(n)],
                     280 // per_day, 1, 0.0, label=name)


def folds_fn(series):
    return ev.walk_forward(series, first_train_days=TRAIN, test_days=BLOCK_DAYS)


def write(root, name: str, model: str, series: CovSeries, c) -> None:
    """results/forecasts/<name>/<model>.npz with F = c * C on the test rows and NaN before them."""
    c = np.broadcast_to(np.asarray(c, float), (len(series.cov),))
    f = c[:, None, None] * series.cov
    f[: TRAIN * series.per_day] = np.nan
    (root / name).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / name / f"{model}.npz", F=f)


def fold_c(series: CovSeries, by_fold) -> np.ndarray:
    """c per row: by_fold[j] on the rows of test fold j, 1.5 on the training rows."""
    c = np.full(len(series.cov), 1.5)
    for j, f in enumerate(folds_fn(series)):
        c[f.test] = by_fold[j]
    return c


class World:
    """Synthetic names, their series and a forecast folder."""

    def __init__(self, root, specs):
        self.root, self.series = root, {}
        for i, (name, per_day, n) in enumerate(specs):
            self.series[name] = make_series(name, per_day, n, seed=100 + i)

    def put(self, name, model, c):
        write(self.root, name, model, self.series[name], c)

    def run(self, out, names=None, **kw):
        kw.setdefault("n_boot", 200)
        kw.setdefault("pool_boot", 500)
        return ts.run(list(self.series) if names is None else names, out, root=self.root, series_fn=self.series.__getitem__,
                      folds_fn=folds_fn, log=lambda s: None, **kw)


BASE_C = {"base_ewma": 2.0, "fin_riem_ar_xs": 1.5, "base_har_arith": 1.6, "base_har_wins99": 1.7, "base_har_geocorr": 1.8, "fin_riem_ar": 1.9}


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path / "forecasts", [("syn_daily", 1, 8), ("syn_half", 2, 8), ("tick_w70", 4, 8), ("tick_six35", 4, 6)])
    for name in w.series:
        for m, c in BASE_C.items():
            w.put(name, m, c)
    return w


# ---------------------------------------------------------------- known losses, files

def test_known_losses_ratio_rank_and_files(world, tmp_path):
    s = world.series["tick_w70"]
    world.put("tick_w70", "r3_rob_slot", 1.3)
    bad = 1.3 * s.cov.copy()
    bad[-1] = -bad[-1]                                            # not positive definite on a test row
    np.savez_compressed(world.root / "tick_w70" / "r3_rob_lead.npz", F=bad)
    hole = 1.3 * s.cov.copy()
    hole[-3] = np.nan                                             # a test forecast missing
    np.savez_compressed(world.root / "tick_w70" / "r3_eig_aj.npz", F=hole)
    out = tmp_path / "out"
    world.run(out)
    m = pd.read_csv(out / "models.csv")
    d = m[m.config == "tick_w70"].set_index("model")
    idx = ev.test_index(folds_fn(s))
    norm2 = (s.cov[idx] ** 2).sum((1, 2)).mean()
    for model, c in {**BASE_C, "r3_rob_slot": 1.3}.items():
        assert d.loc[model, "status"] == "ok"
        assert d.loc[model, "qlike"] == pytest.approx(stein(c, 8), rel=1e-9)
        assert d.loc[model, "frobenius"] == pytest.approx((c - 1) ** 2 * norm2, rel=1e-9)
        assert d.loc[model, "qlike_vs_ewma"] == pytest.approx(stein(c, 8) / stein(2.0, 8), rel=1e-9)
        assert d.loc[model, "n_test"] == len(idx) == 4 * (DAYS - TRAIN)
        assert d.loc[model, "n_folds"] == N_FOLDS
    order = sorted({**BASE_C, "r3_rob_slot": 1.3}, key=lambda k: {**BASE_C, "r3_rob_slot": 1.3}[k])
    assert [int(d.loc[k, "qlike_rank"]) for k in order] == list(range(1, 8))
    assert [int(d.loc[k, "frobenius_rank"]) for k in order] == list(range(1, 8))
    # a missing model and a file that fails the check are reported, not errors
    assert d.loc["r3_rob_lead", "status"] == "skipped" and "positive definite" in d.loc["r3_rob_lead", "reason"]
    assert d.loc["r3_eig_aj", "status"] == "skipped" and "missing or not finite" in d.loc["r3_eig_aj", "reason"]
    assert d.loc["r3_avg", "status"] == "missing" and np.isnan(d.loc["r3_avg", "qlike"])
    f = pd.read_csv(out / "files.csv")
    assert set(f.status) == {"ok", "missing", "skipped"}
    md = (out / "SCORES.md").read_text()
    assert "| tick_w70 | r3_rob_lead | skipped |" in md and "| syn_daily | r3_rob_slot | missing | no file |" in md
    # the classical reference by the number of assets
    ser = pd.read_csv(out / "series.csv").set_index("config")
    assert ser.loc["tick_six35", "classical"] == "base_har_wins99" and ser.loc["tick_w70", "classical"] == "base_har_arith"
    assert set(ser.calendar) == {0}


def test_pair_figures(world, tmp_path):
    s = world.series["syn_half"]
    rng = np.random.default_rng(5)
    ca, cb = rng.uniform(1.1, 2.0, len(s.cov)), rng.uniform(1.1, 2.0, len(s.cov))
    world.put("syn_half", "r3_rob_slot", ca)
    world.put("syn_half", "fin_riem_ar_xs", cb)
    out = tmp_path / "out"
    world.run(out, n_boot=300)
    folds = folds_fn(s)
    idx = ev.test_index(folds)
    a, b = stein(ca[idx], 8), stein(cb[idx], 8)
    p = pd.read_csv(out / "pairs.csv")
    r = p[(p.config == "syn_half") & (p.A == "r3_rob_slot") & (p.B_label == "fin_riem_ar_xs") & (p.loss == "Stein")].iloc[0]
    assert r.rel == pytest.approx(a.mean() / b.mean() - 1.0, rel=1e-9)
    dm = ev.diebold_mariano(a, b)
    assert r.dm_stat == pytest.approx(dm["stat"], rel=1e-7) and r.dm_p == pytest.approx(dm["p"], rel=1e-6)
    pos = [np.flatnonzero(np.isin(idx, f.test)) for f in folds]
    assert r.folds_A_better == sum(a[q].mean() < b[q].mean() for q in pos) and r.n_folds == N_FOLDS and r.n == len(idx)
    # the circular block bootstrap written out: blocks of max(10, 5 x windows per day), seed 0
    block, t = max(10, 5 * 2), len(idx)
    starts = np.random.default_rng(0).integers(0, t, (300, int(np.ceil(t / block))))
    ratios = []
    for st in starts:
        ix = np.concatenate([(q + np.arange(block)) % t for q in st])[:t]
        ratios.append(a[ix].mean() / b[ix].mean() - 1.0)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    assert (r.ci95_lo, r.ci95_hi) == pytest.approx((lo, hi), rel=1e-8)
    # the classical label resolves by series; fold-level figures as defined
    q = p[(p.A == "r3_rob_slot") & (p.B_label == "classical")]
    assert set(q.B) == {"base_har_arith"}
    assert set(p[(p.config == "tick_six35") & (p.B_label == "classical")].B) == {"base_har_wins99"}
    fr = pd.read_csv(out / "fold_rel.csv")
    g = fr[(fr.config == "syn_half") & (fr.A == "r3_rob_slot") & (fr.B_label == "fin_riem_ar_xs") & (fr.loss == "Stein")].sort_values("fold")
    assert g.fold_rel.to_numpy() == pytest.approx([(a[q].mean() - b[q].mean()) / b.mean() for q in pos], rel=1e-9)


# ---------------------------------------------------------------- pooled figure

def test_pooled_is_the_published_definition():
    rng = np.random.default_rng(1)
    x = rng.normal(-0.02, 0.05, (11, 15))
    mine = ts.pooled_by_calendar(list(x), [0] * 11)
    ref = pooled_published(x)
    assert (mine["mean"], mine["lo"], mine["hi"]) == pytest.approx((ref["mean"], ref["lo"], ref["hi"]), rel=1e-12, abs=1e-15)
    assert mine["mean"] == pytest.approx(x.mean(), rel=1e-12)
    # cells left out are ignored as in the published function
    y = x.copy()
    y[3, 4] = y[7, 0] = y[7, 1] = np.nan
    mine, ref = ts.pooled_by_calendar(list(y), [0] * 11), pooled_published(y)
    assert (mine["mean"], mine["lo"], mine["hi"]) == pytest.approx((ref["mean"], ref["lo"], ref["hi"]), rel=1e-12, abs=1e-15)
    assert mine["mean"] == pytest.approx(np.mean([np.nanmean(r) for r in y]), rel=1e-12)


def test_pooled_resamples_folds_jointly_within_a_calendar_only():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.05, 15)
    # two series with opposite fold-level figures: resampled together they cancel in every resample
    joint = ts.pooled_by_calendar([x, -x], [0, 0])
    assert abs(joint["mean"]) < 1e-15 and abs(joint["lo"]) < 1e-15 and abs(joint["hi"]) < 1e-15
    apart = ts.pooled_by_calendar([x, -x], [0, 1])
    assert abs(apart["mean"]) < 1e-15 and apart["lo"] < -0.005 and apart["hi"] > 0.005
    # calendars with different numbers of folds: the mean is the mean of the series means
    y = rng.normal(0.01, 0.05, 9)
    both = ts.pooled_by_calendar([x, y], [0, 1])
    assert both["mean"] == pytest.approx((x.mean() + y.mean()) / 2, rel=1e-12)
    assert both["lo"] < both["mean"] < both["hi"]


def test_two_calendars_are_found(tmp_path):
    w = World(tmp_path / "forecasts", [("syn_a", 1, 8), ("syn_b", 1, 8)])
    w.series["syn_b"] = make_series("syn_b", 1, 8, seed=9, start="2022-03-01")
    for name in w.series:
        for m, c in {**BASE_C, "r3_rob_slot": 1.3}.items():
            w.put(name, m, c)
    res = w.run(tmp_path / "out")
    assert {sd.calendar for sd in res["data"].values()} == {0, 1}
    p = pd.read_csv(tmp_path / "out" / "pooled.csv")
    assert set(p.calendars) == {2}
    assert "Fold calendars: 2." in (tmp_path / "out" / "SCORES.md").read_text()


# ---------------------------------------------------------------- the rule

def test_verdict_function():
    assert ts.verdict(8, 8, -0.01, -0.02) == "established"
    assert ts.verdict(10, 8, -1e-9, -1e-9) == "established"
    assert ts.verdict(7, 8, -0.01, -0.02) == "not established"          # too few series
    assert ts.verdict(10, 8, 0.0, -0.02) == "not established"           # an interval that touches zero
    assert ts.verdict(10, 8, -0.01, 0.003) == "not established"         # the other interval
    assert ts.verdict(10, 8, None, -0.02) == "not established"          # no pooled figure
    assert ts.verdict(8, 9, -0.01, -0.02) == "not established" and ts.verdict(8, 7, -0.01, -0.02) == "established"


def ten(tmp_path):
    specs = [(f"syn_s{i}", 1, 8) for i in range(6)] + [(f"tick_s{i}", 2, 8) for i in range(6, 8)] + [(f"tick_six{i}", 2, 6) for i in range(8, 10)]
    w = World(tmp_path / "forecasts", specs)
    for name in w.series:
        for m, c in BASE_C.items():
            w.put(name, m, c)
    return w


def test_verdict_table(tmp_path):
    w = ten(tmp_path)
    names = list(w.series)
    swing = [1.1, 1.75] * (N_FOLDS // 2)       # far better in one fold, worse in the next; the mean is below both references
    for i, name in enumerate(names):
        w.put(name, "r3_rob_slot", 1.3 if i < 8 else 1.55)       # below both on 8; on the last two above fin_riem_ar_xs (c 1.5)
        w.put(name, "r3_rob_lead", 1.3 if i < 7 else 1.55)       # below both on 7
        w.put(name, "r3_eig_aj", fold_c(w.series[name], swing))  # below both on 10, pooled interval wide
        if i != 4:
            w.put(name, "r3_eig_jd", 1.2)                         # below both on 9 of the 10 passed; missing on one
        w.put(name, "r3_stein_plain", 1.45)                       # found by its prefix
    out = tmp_path / "out"
    res = w.run(out, pool_boot=2000)
    assert "r3_stein_plain" in res["models"]
    v = pd.read_csv(out / "verdict.csv").set_index("model")
    assert list(v.index) == ["r3_rob_slot", "r3_rob_lead", "r3_eig_aj", "r3_eig_jd", "r3_avg", "r3_stein_plain"]
    assert v.loc["r3_avg", "series_scored"] == 0 and v.loc["r3_avg", "verdict"] == "not established"    # no file: a row that says so
    assert (v.series_passed == 10).all() and (v.need == 8).all()
    assert v.loc["r3_rob_slot", "series_below_both"] == 8 and v.loc["r3_rob_slot", "verdict"] == "established"
    assert v.loc["r3_rob_lead", "series_below_both"] == 7 and v.loc["r3_rob_lead", "verdict"] == "not established"
    assert v.loc["r3_rob_lead", "pooled_xs_below_zero"] and v.loc["r3_rob_lead", "pooled_classical_below_zero"]
    assert v.loc["r3_eig_aj", "series_below_both"] == 10 and v.loc["r3_eig_aj", "verdict"] == "not established"
    assert v.loc["r3_eig_aj", "pooled_xs"] < 0 < v.loc["r3_eig_aj", "pooled_xs_hi"]
    assert v.loc["r3_eig_jd", "series_scored"] == 9 and v.loc["r3_eig_jd", "series_below_both"] == 9
    assert v.loc["r3_eig_jd", "pooled_xs_series"] == 9 and v.loc["r3_eig_jd", "verdict"] == "established"
    assert v.loc["r3_stein_plain", "idea"] == "4" and v.loc["r3_stein_plain", "series_below_both"] == 10

    # the pooled figures by hand. Constant c: every fold has the same relative difference, the interval is a point
    f = lambda c, n: float(stein(c, n))  # noqa: E731
    exp_xs = (8 * (f(1.3, 8) / f(1.5, 8) - 1) + 2 * (f(1.55, 8) / f(1.5, 8) - 1)) / 10     # Stein ratios do not depend on n
    assert v.loc["r3_rob_slot", "pooled_xs"] == pytest.approx(exp_xs, rel=1e-9)
    assert v.loc["r3_rob_slot", "pooled_xs_lo"] == pytest.approx(exp_xs, rel=1e-9) and v.loc["r3_rob_slot", "pooled_xs_hi"] == pytest.approx(exp_xs, rel=1e-9)
    exp_cl = (6 * (f(1.3, 8) / f(1.6, 8) - 1) + 2 * (f(1.3, 8) / f(1.6, 8) - 1) + 2 * (f(1.55, 6) / f(1.7, 6) - 1)) / 10
    assert v.loc["r3_rob_slot", "pooled_classical"] == pytest.approx(exp_cl, rel=1e-9)   # classical: arith for 8 assets, wins99 for 6
    # the swinging model: fold-level figures -/+, the same in every series, bootstrap over the six folds written out
    rel = np.array([(f(c, 8) - f(1.5, 8)) / f(1.5, 8) for c in swing])
    pick = np.random.default_rng(0).integers(0, N_FOLDS, (2000, N_FOLDS))
    lo, hi = np.quantile(rel[pick].mean(1), [0.025, 0.975])
    got = v.loc["r3_eig_aj"]
    assert (got.pooled_xs, got.pooled_xs_lo, got.pooled_xs_hi) == pytest.approx((rel.mean(), lo, hi), rel=1e-9)
    assert np.mean([f(c, 8) for c in swing]) < f(1.5, 8) and lo < 0 < hi

    # the threshold is a parameter
    w.run(tmp_path / "out7", need=7, pool_boot=500)
    v7 = pd.read_csv(tmp_path / "out7" / "verdict.csv").set_index("model")
    assert v7.loc["r3_rob_lead", "verdict"] == "established" and v7.loc["r3_eig_aj", "verdict"] == "not established"
    # counts in the pooled table: series better than each reference and series below both
    p = pd.read_csv(out / "pooled.csv")
    r = p[(p.A == "r3_rob_slot") & (p.reference == "fin_riem_ar_xs") & (p.loss == "Stein")].iloc[0]
    assert r.series_A_better == 8 and r.n_series == 10 and r.series_below_both == 8 and r.fold_cells == 10 * N_FOLDS
    r = p[(p.A == "r3_rob_slot") & (p.reference == "classical") & (p.loss == "Stein")].iloc[0]
    assert r.series_A_better == 10
    b = pd.read_csv(out / "below_both.csv")
    assert int(b[(b.model == "r3_eig_jd") & (b.loss == "Stein")].below_both.sum()) == 9
    # r3_avg, when present, is in the table and marked as apart from the ideas
    for name in names:
        w.put(name, "r3_avg", 1.25)
    w.run(tmp_path / "out_avg", pool_boot=500)
    va = pd.read_csv(tmp_path / "out_avg" / "verdict.csv").set_index("model")
    assert va.loc["r3_avg", "verdict"] == "established" and "A7" in va.loc["r3_avg", "idea"]
    md = (tmp_path / "out_avg" / "SCORES.md").read_text()
    assert md.index("## 1. Verdict table") < md.index("## 2. Pooled") < md.index("## 3. Predictions") < md.index("## 4. Per series")
    assert "| r3_rob_slot | 1 | 10/10 | 8/10 |" in md and "| established |" in md and "| not established |" in md


# ---------------------------------------------------------------- predictions

def test_predictions_table(world, tmp_path):
    for name, s in world.series.items():
        world.put(name, "r3_rob_slot", 1.48)
        world.put(name, "r3_eig_aj", 1.58)
        world.put(name, "r3_stein_a", 1.8)
        world.put(name, "r3_stein_b", 1.5)
    out = tmp_path / "out"
    world.run(out)                                    # without the two options: no rows of item 4
    d = pd.read_csv(out / "predictions.csv", dtype={"item": str})
    assert set(d.item) == {"1", "2"}
    md = (out / "SCORES.md").read_text()
    assert "Item 4: no rows" in md and "r3_stein_a, r3_stein_b" in md
    world.run(out, stein_plain="r3_stein_a", stein_aligned="r3_stein_b")
    d = pd.read_csv(out / "predictions.csv", dtype={"item": str})
    ser = d[d.row == "series"]
    # item 1: against fin_riem_ar_xs on the intraday tick series only; against the classical reference on all
    q = ser[(ser.item == "1") & (ser.A == "r3_rob_slot") & (ser.B_label == "fin_riem_ar_xs")]
    assert set(q.config) == {"tick_w70", "tick_six35"} and set(q.loss) == {"Stein"}
    rel = float(stein(1.48, 8) / stein(1.5, 8) - 1)
    assert q.rel.to_numpy() == pytest.approx([rel, rel], rel=1e-9) and (q.range_lo == -0.03).all() and (q.range_hi == -0.01).all()
    assert list(q.in_range) == [-0.03 <= rel <= -0.01] * 2
    q = ser[(ser.item == "1") & (ser.A == "r3_rob_slot") & (ser.B_label == "classical")].set_index("config")
    assert len(q) == 4 and q.loc["tick_six35", "B"] == "base_har_wins99" and q.loc["syn_daily", "B"] == "base_har_arith"
    rel6 = float(stein(1.48, 6) / stein(1.7, 6) - 1)
    assert q.loc["tick_six35", "rel"] == pytest.approx(rel6, rel=1e-9)
    assert bool(q.loc["tick_six35", "rel_below_minus_3pct"]) == (rel6 < -0.03) and not q.loc["tick_six35", "in_range"]
    # item 2: Stein against both on all series, Frobenius against the classical reference on intraday series
    q = ser[(ser.item == "2") & (ser.A == "r3_eig_aj")]
    assert set(q[q.loss == "Frobenius"].config) == {"syn_half", "tick_w70", "tick_six35"} and set(q[q.loss == "Frobenius"].B_label) == {"classical"}
    assert len(q[(q.loss == "Stein") & (q.B_label == "fin_riem_ar_xs")]) == 4 and len(q[(q.loss == "Stein") & (q.B_label == "classical")]) == 4
    fro = q[(q.loss == "Frobenius") & (q.config == "tick_w70")].iloc[0]
    assert fro.rel == pytest.approx(0.58 ** 2 / 0.6 ** 2 - 1, rel=1e-9) and fro.in_range == (-0.05 <= 0.58 ** 2 / 0.6 ** 2 - 1 <= -0.02)
    # item 4: plain against fin_riem_ar and base_har_arith, aligned against fin_riem_ar_xs
    q = ser[ser.item == "4"]
    assert set(zip(q.A, q.B_label)) == {("r3_stein_a", "fin_riem_ar"), ("r3_stein_a", "base_har_arith"), ("r3_stein_b", "fin_riem_ar_xs")}
    r = q[(q.B_label == "fin_riem_ar") & (q.config == "syn_daily")].iloc[0]
    rel = float(stein(1.8, 8) / stein(1.9, 8) - 1)
    assert r.rel == pytest.approx(rel, rel=1e-9) and r.in_range == (-0.10 <= rel <= -0.03)
    r = q[(q.B_label == "base_har_arith") & (q.config == "tick_six35")].iloc[0]     # base_har_arith as written, also for six assets
    assert r.B == "base_har_arith" and r.rel == pytest.approx(float(stein(1.8, 6) / stein(1.6, 6) - 1), rel=1e-9) and r.in_range
    r = q[(q.B_label == "fin_riem_ar_xs") & (q.config == "syn_half")].iloc[0]
    assert abs(r.rel) < 1e-12 and r.in_range                                         # identical: gain 0, below 1%
    # the pooled row of a prediction is over the series of that prediction
    pr = d[(d.row == "pooled") & (d.item == "1") & (d.A == "r3_rob_slot") & (d.B_label == "fin_riem_ar_xs")].iloc[0]
    assert pr.n_series == 2 and pr.config == "tick_w70 tick_six35"
    # a model that is not there: the rows say so
    q = ser[(ser.A == "r3_rob_lead")]
    assert len(q) and q.status.str.startswith("missing: r3_rob_lead").all()
    with pytest.raises(SystemExit):
        world.run(out, stein_plain="r3_stein_zzz")


# ---------------------------------------------------------------- windows left out

def test_drop_windows(world, tmp_path):
    s = world.series["tick_w70"]
    folds = folds_fn(s)
    for name in world.series:
        world.put(name, "r3_rob_slot", 1.3)
    world.put("tick_w70", "r3_rob_slot", fold_c(s, [1.3, 1.3, 3.0, 1.3, 1.3, 1.3]))     # one bad fold
    row = int(folds[2].test[5])
    train_row = 3                                                                        # a training row of tick_six35
    s6 = world.series["tick_six35"]
    csv = tmp_path / "drop.csv"
    csv.write_text("name,index,date,slot\n"
                   f"tick_w70,{row},,\n"
                   f"tick_w70,{int(folds[2].test[9])},,\n"                               # the same fold twice
                   f"tick_six35,,{str(s6.dates[s6.day[train_row]])},{int(s6.slot[train_row])}\n"
                   "pre_not_passed,7,,\n")
    out = tmp_path / "out"
    res = world.run(out, drop_windows=csv)
    full = pd.read_csv(out / "models.csv").set_index(["config", "model"])
    drop = pd.read_csv(out / "drop_models.csv").set_index(["config", "model"])
    n_fold = len(folds[2].test)
    n_all = sum(len(f.test) for f in folds)
    with_bad = (stein(1.3, 8) * (n_all - n_fold) + stein(3.0, 8) * n_fold) / n_all
    assert full.loc[("tick_w70", "r3_rob_slot"), "qlike"] == pytest.approx(with_bad, rel=1e-9)
    assert drop.loc[("tick_w70", "r3_rob_slot"), "qlike"] == pytest.approx(stein(1.3, 8), rel=1e-9)
    assert full.loc[("tick_w70", "r3_rob_slot"), "n_folds"] == N_FOLDS and drop.loc[("tick_w70", "r3_rob_slot"), "n_folds"] == N_FOLDS - 1
    assert drop.loc[("tick_w70", "r3_rob_slot"), "n_test"] == n_all - n_fold
    # the other series, and the first file, are untouched
    for name in ("syn_daily", "syn_half", "tick_six35"):
        pd.testing.assert_series_equal(full.loc[(name, "r3_rob_slot")], drop.loc[(name, "r3_rob_slot")])
    rep = pd.read_csv(out / "drop_windows.csv")
    assert list(rep.status.str.split(":").str[0]) == ["in a test fold", "in a test fold", "not in a test fold", "name not among --configs"]
    assert list(rep.fold.dropna()) == [2, 2] and int(rep.loc[2, "index"]) == train_row
    ser = pd.read_csv(out / "drop_series.csv").set_index("config")
    assert float(ser.loc["tick_w70", "folds_left_out"]) == 2 and pd.isna(ser.loc["tick_six35", "folds_left_out"])
    fr = pd.read_csv(out / "drop_fold_rel.csv")
    g = fr[(fr.config == "tick_w70") & (fr.A == "r3_rob_slot") & (fr.B_label == "fin_riem_ar_xs") & (fr.loss == "Stein")]
    assert sorted(g.fold) == [0, 1, 3, 4, 5]
    # pooled: the bad fold moves the full figure, not the second one
    rel = float(stein(1.3, 8) / stein(1.5, 8) - 1)
    key = lambda p: p[(p.A == "r3_rob_slot") & (p.reference == "fin_riem_ar_xs") & (p.loss == "Stein")].iloc[0]  # noqa: E731
    pf, pd_ = key(pd.read_csv(out / "pooled.csv")), key(pd.read_csv(out / "drop_pooled.csv"))
    assert pd_["mean"] == pytest.approx(rel, rel=1e-9) and pd_.fold_cells == 4 * N_FOLDS - 1 and pf.fold_cells == 4 * N_FOLDS
    bad_rel = (3 * rel + (with_bad / stein(1.5, 8) - 1)) / 4
    assert pf["mean"] == pytest.approx(bad_rel, rel=1e-9) and pf["mean"] > pd_["mean"]
    md = (out / "SCORES_DROP.md").read_text()
    assert "tick_w70: fold 2 (" in md and "tick_w70 (5)" in md and "syn_daily (6)" in md and "## 1. Verdict table" in md
    assert "tick_w70 (6)" in (out / "SCORES.md").read_text()
    assert res["drop"]["scored"]["tick_w70"]["sd"].dropped == [2]

    # scope calendar: the fold is left out of every series of the calendar
    out2 = tmp_path / "out2"
    world.run(out2, drop_windows=csv, drop_scope="calendar")
    ser = pd.read_csv(out2 / "drop_series.csv").set_index("config")
    assert (ser.n_folds == N_FOLDS - 1).all() and set(ser.folds_left_out.astype(float)) == {2.0}
    # a row that does not exist is an error, and so is a file without the columns
    csv.write_text("name,index\ntick_w70,999999\n")
    with pytest.raises(SystemExit):
        world.run(tmp_path / "out3", drop_windows=csv)
    csv.write_text("series,window\ntick_w70,3\n")
    with pytest.raises(SystemExit):
        world.run(tmp_path / "out3", drop_windows=csv)
    assert not (tmp_path / "out3").exists()                       # nothing is written by a run that fails


def test_restrict_keeps_order_and_positions(world):
    s = world.series["syn_half"]
    world.put("syn_half", "r3_rob_slot", np.linspace(1.1, 2.0, len(s.cov)))
    sd = ts.load_series("syn_half", ["r3_rob_slot"], world.root, world.series.__getitem__, folds_fn)
    r = ts.restrict(sd, {1, 4})
    idx = ev.test_index(folds_fn(s))
    keep = np.concatenate([np.flatnonzero(np.isin(idx, f.test)) for j, f in enumerate(folds_fn(s)) if j not in (1, 4)])
    assert r.fold_ids == [0, 2, 3, 5] and r.dropped == [1, 4] and r.n_test == len(keep)
    assert np.array_equal(r.per_obs["r3_rob_slot"]["qlike"], sd.per_obs["r3_rob_slot"]["qlike"][keep])
    assert np.array_equal(np.concatenate(r.fold_pos), np.arange(len(keep)))
    assert sd.n_folds == N_FOLDS and sd.dropped == []           # the original is not changed


# ---------------------------------------------------------------- options

def test_check_only_overwrite_and_model_list(world, tmp_path):
    world.put("syn_daily", "r3_stein_x", 1.4)
    assert ts.model_list(list(world.series), None, world.root) == list(ts.MODELS) + ["r3_stein_x"]
    assert ts.model_list(list(world.series), ["base_ewma", "fin_riem_ar_xs", "base_ewma"], world.root) == ["base_ewma", "fin_riem_ar_xs"]
    out = tmp_path / "out"
    res = world.run(out, check_only=True)
    assert sorted(p.name for p in out.iterdir()) == ["files.csv", "series.csv"]
    assert all(not sd.per_obs for sd in res["data"].values())    # no loss was computed
    world.run(out)
    assert (out / "SCORES.md").exists() and (out / "summary.json").exists()
    with pytest.raises(SystemExit):
        world.run(out, overwrite=False)
    # --models replaces the list
    world.run(tmp_path / "few", models=["base_ewma", "fin_riem_ar_xs", "base_har_arith", "base_har_wins99"])
    m = pd.read_csv(tmp_path / "few" / "models.csv")
    assert set(m.model) == {"base_ewma", "fin_riem_ar_xs", "base_har_arith", "base_har_wins99"}
    assert len(pd.read_csv(tmp_path / "few" / "verdict.csv")) == 0


def test_every_table_names_the_series_and_folds(world, tmp_path):
    for name in world.series:
        world.put(name, "r3_rob_slot", 1.3)
    out = tmp_path / "out"
    world.run(out, label="synthetic")
    md = (out / "SCORES.md").read_text()
    scope = "Names (4) with their number of folds: syn_daily (6), syn_half (6), tick_w70 (6), tick_six35 (6)."
    for head in ("## 1. Verdict table", "### 2.1 Stein loss", "### 2.2 Frobenius loss"):
        part = md[md.index(head):]
        assert scope in part[: part.index("\n|")]
    for part in md.split("\n### ")[1:]:
        if part.startswith(("Item", "syn_", "tick_")):
            assert "folds" in part[: part.index("\n|")] and "Name" in part[: part.index("\n|")]
    assert "Label: synthetic" in md
    for name in ("verdict", "pooled", "below_both", "predictions", "models", "pairs", "per_fold", "fold_rel", "files", "series"):
        assert (out / f"{name}.csv").exists()
