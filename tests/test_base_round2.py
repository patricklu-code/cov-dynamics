"""Tests of round two of the classical baselines: robust time-of-day centres, the Stein scale factor, series
that are not built from the one-minute bars (tick-like layouts), the frozen list (experiments/f0_final.py)
and the final scorer (experiments/f9_final.py). Synthetic data only."""
import json

import numpy as np
import pytest

from spdcov import base_models as bm
from spdcov import evaluate as ev
from spdcov.data import CovSeries, Panel, cov_series

from test_base_models import TEST_DAYS, TRAIN_DAYS, VAL_DAYS, WINDOW, make_ctx, make_panel, same_matrices

HALF_LIVES = (2, 5, 10)


def qmean(f, ctx):
    idx = ev.test_index(ctx.folds)
    return float(ev.loss_qlike(f[idx], ctx.cov[idx]).mean())


@pytest.fixture(scope="module")
def panel():
    return make_panel()


@pytest.fixture(scope="module")
def ctx(panel):
    return make_ctx(panel)


# ---------------------------------------------------------------- centres

def test_centres_by_hand():
    x = np.array([[1.0, 4.0], [2.0, 4.0], [4.0, 4.0], [8.0, 4.0], [1000.0, 4.0]])
    assert np.allclose(bm.centre(x, "arith"), [203.0, 4.0])
    assert np.allclose(bm.centre(x, "median"), [4.0, 4.0])
    assert np.allclose(bm.centre(x, "geo"), [np.exp(np.log(x[:, 0]).mean()), 4.0])
    q = np.quantile(x[:, 0], 0.95)
    assert np.allclose(bm.centre(x, "wins95"), [(1 + 2 + 4 + 8 + q) / 5, 4.0])
    assert bm.centre(x, "wins99")[0] > bm.centre(x, "wins95")[0]
    # a zero (an asset that did not move) does not send the geometric mean to zero
    z = np.array([[0.0], [2.0], [8.0]])
    assert np.isclose(bm.centre(z, "geo")[0], (2.0 * 2.0 * 8.0) ** (1 / 3))
    with pytest.raises(ValueError):
        bm.centre(x, "mode")


def test_robust_centres_ignore_one_extreme_window(ctx):
    """One window in which a single asset has 400 times its variance (the copper case): the arithmetic slot
    factor of that asset moves, the robust ones hardly do; other assets and slots are untouched."""
    cov, slot = ctx.cov.copy(), ctx.series.slot
    idx = ctx.folds[0].train
    t = int(idx[slot[idx] == 2][10])
    d = np.ones(4); d[1] = 20.0
    cov2 = cov.copy()
    cov2[t] = bm.scale(cov[t], d)
    move = {}
    for kind in bm.CENTRES:
        f0 = bm.slot_factors(cov, slot, idx, ctx.per_day, kind) ** 2
        f1 = bm.slot_factors(cov2, slot, idx, ctx.per_day, kind) ** 2
        assert f0.shape == (4, 4) and np.allclose(f0.mean(0), 1.0) and np.allclose(f1.mean(0), 1.0)
        assert np.allclose(np.delete(f1, 1, 1), np.delete(f0, 1, 1), rtol=1e-12)  # the other assets
        move[kind] = f1[2, 1] / f0[2, 1]
    assert move["arith"] > 2.0
    assert move["median"] < 1.05 and move["geo"] < 1.2 and move["wins95"] < 1.2
    assert move["wins95"] <= move["wins99"] <= move["arith"]
    # full-matrix centres: the arithmetic slot mean matrix moves, geometric volatilities x mean correlations hardly
    for kind, lo, hi in (("matrix", 5.0, np.inf), ("geocorr", 1.0, 1.2)):
        m0 = bm.slot_centres(cov, slot, idx, ctx.per_day, kind)
        m1 = bm.slot_centres(cov2, slot, idx, ctx.per_day, kind)
        assert lo <= m1[2, 1, 1] / m0[2, 1, 1] < hi, kind
        assert np.allclose(np.delete(m1, 2, 0), np.delete(m0, 2, 0), rtol=1e-12)  # the other slots
        assert np.isclose(m1[2, 0, 0], m0[2, 0, 0], rtol=1e-12)                    # another asset's variance


def test_geocorr_maps(ctx):
    cov, slot = ctx.cov, ctx.series.slot
    idx = ctx.folds[0].train
    a, b = bm.slot_matrices(cov, slot, idx, ctx.per_day, "geocorr")
    assert np.allclose(a @ b, np.eye(4), atol=1e-10)
    diag = np.einsum("tii->ti", cov)
    m = []
    for k in range(4):
        r = idx[slot[idx] == k]
        dk = np.exp(0.5 * np.log(diag[r]).mean(0))
        m.append(bm.to_corr(cov[r]).mean(0) * np.outer(dk, dk))
    m = np.stack(m)
    for k in range(4):  # every slot centre is mapped to the same matrix, the average of the centres
        assert np.allclose(a[k] @ m[k] @ a[k].T, m.mean(0), rtol=1e-9)
    remove, restore = bm.slot_transform(cov, slot, idx, ctx.per_day, "geocorr")
    c = remove(cov, slot)
    assert np.allclose(restore(c, slot), cov, rtol=1e-9) and np.linalg.eigvalsh(c)[:, 0].min() > 0
    for kind in bm.CENTRES:
        rm, rs = bm.slot_transform(cov, slot, idx, ctx.per_day, kind)
        d = bm.slot_factors(cov, slot, idx, ctx.per_day, kind)
        assert np.array_equal(rm(cov, slot), bm.scale(cov, 1.0 / d[slot])) and np.allclose(rs(rm(cov, slot), slot), cov, rtol=1e-12)
    assert np.array_equal(bm.slot_factors(cov, slot, idx, ctx.per_day, "arith"), bm.slot_factors(cov, slot, idx, ctx.per_day))


def test_slot_with_few_rows_borrows_its_neighbour(ctx):
    cov, slot = ctx.cov, ctx.series.slot
    idx = ctx.folds[0].train
    thin = np.concatenate([idx[slot[idx] != 3], idx[slot[idx] == 3][:5]])  # slot 3 has 5 rows
    rows = bm._slot_rows(slot, np.sort(thin), 4, bm.MIN_SLOT)
    assert np.array_equal(rows[3], rows[2]) and len(rows[0]) == TRAIN_DAYS
    d = bm.slot_factors(cov, slot, np.sort(thin), 4, "geo")
    assert np.array_equal(d[3], d[2])


def test_spd_map():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((2, 5, 5))
    src, dst = a[0] @ a[0].T + np.eye(5), a[1] @ a[1].T + np.eye(5)
    m = bm.spd_map(src, dst)
    assert np.allclose(m, m.T) and np.linalg.eigvalsh(m)[0] > 0 and np.allclose(m @ src @ m, dst, rtol=1e-10)
    assert np.allclose(bm.spd_map(src, 1.69 * src), 1.3 * np.eye(5), atol=1e-10)


# ---------------------------------------------------------------- the scale factor

def test_stein_ratio_and_online_kappa():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((30, 3, 3))
    c = a @ a.transpose(0, 2, 1) + np.eye(3)
    f = np.roll(c, 1, 0)
    rho = bm.stein_ratio(f, c)
    assert np.allclose(rho, [np.trace(np.linalg.inv(f[t]) @ c[t]) / 3 for t in range(30)])
    assert np.allclose(bm.stein_ratio(2.0 * c, c), 0.5)
    # the scalar that minimises the mean Stein loss of k F is the mean of rho
    grid = np.linspace(0.5, 3.0, 2501)
    best = grid[np.argmin([ev.loss_qlike(k * f, c).mean() for k in grid])]
    assert abs(best - rho.mean()) < 2e-3
    rows, idx, hl = np.arange(2, 20), np.arange(20, 30), 4.0
    kappa = bm.online_kappa(rho, rows, idx, hl)
    lam = 0.5 ** (1 / hl)
    for j, t in enumerate(idx):  # by hand: weights lam^age over every window from rows[0] to t - 1
        past = np.arange(2, t)
        w = lam ** (t - 1 - past)
        assert np.isclose(kappa[j], (w * rho[past]).sum() / w.sum())
    # causal: rho from t on does not change kappa up to t
    rho2 = rho.copy(); rho2[24:] = 99.0
    k2 = bm.online_kappa(rho2, rows, idx, hl)
    assert np.array_equal(k2[:5], kappa[:5]) and not np.isclose(k2[5], kappa[5])
    # a very long half-life is the plain mean of everything before the target
    assert np.isclose(bm.online_kappa(rho, rows, idx, 1e9)[0], rho[2:20].mean())
    assert np.isclose(bm.online_kappa(rho, rows, idx[3:5], hl)[0], kappa[3])  # any subset of targets


# ---------------------------------------------------------------- run_core: the round-one models are special cases

@pytest.fixture(scope="module")
def done(ctx):
    return bm.run(ctx, ["ewma", "ewma_slot", "har", "realized_bekk", "dcc_garch"])


SAME = [(bm.EwmaCore(None), "ewma"), (bm.EwmaCore("arith"), "ewma_slot"), (bm.EwmaCore("matrix"), "ewma_slotm"),
        (bm.HarCore(None, "ls"), "har"), (bm.HarCore(None, "qlike"), "har_q"), (bm.HarCore("arith", "ls"), "har_slot"),
        (bm.HarCore("arith", "qlike"), "har_slot_q"), (bm.HarCore("matrix", "qlike"), "har_slotm_q"),
        (bm.BekkCore(None), "realized_bekk"), (bm.BekkCore("arith"), "realized_bekk_slot"), (bm.DccCore(1, True, "arith"), "dcc_mc_1m")]


def test_run_core_reproduces_round_one(ctx, done):
    idx = ev.test_index(ctx.folds)
    for core, name in SAME:
        f, meta = bm.run_core(ctx, core, "none")
        assert same_matrices(f[idx], done[name][0][idx], 1e-10), name
        assert np.isnan(f[: idx[0]]).all() and "description" in meta and len(meta["per_fold"]) == len(ctx.folds)


def all_cores():
    cores = {f"ewma|{c}": bm.EwmaCore(c) for c in (None,) + bm.CENTRES + bm.MATRIX_CENTRES}
    cores.update({f"har_q|{c}": bm.HarCore(c, "qlike") for c in (None,) + bm.CENTRES + bm.MATRIX_CENTRES})
    cores.update({f"har_ls|{c}": bm.HarCore(c, "ls") for c in (None, "arith", "geo")})
    cores.update({f"bekk|{c}": bm.BekkCore(c) for c in (None, "arith", "geo", "geocorr")})
    cores.update({f"dcc|{p}": bm.DccCore(1, True, p) for p in ("arith", "geo", "median", "wins99")})
    cores["dcc5|geo"] = bm.DccCore(5, False, "geo")
    return cores


@pytest.fixture(scope="module")
def grid_runs(ctx):
    return {(name, sc): bm.run_core(ctx, core, sc, HALF_LIVES) for name, core in all_cores().items() for sc in bm.SCALES}


def test_every_variant_is_spd_and_described(ctx, grid_runs):
    idx = ev.test_index(ctx.folds)
    for (name, sc), (f, meta) in grid_runs.items():
        bm.check_spd(f, idx, name)
        assert meta["scale"] == sc and len(meta["per_fold"]) == len(ctx.folds), name
        if sc == "online":
            assert all(p["half_life_days"] in HALF_LIVES for p in meta["per_fold"]) and "half-life" in meta["description"]
        if sc != "none":
            assert all(0.3 < p["kappa_test_mean"] < 3.0 for p in meta["per_fold"]), name
    # with a time-of-day pattern in the data every centre beats no adjustment
    plain = qmean(grid_runs[("ewma|None", "none")][0], ctx)
    for c in bm.CENTRES + bm.MATRIX_CENTRES:
        assert qmean(grid_runs[(f"ewma|{c}", "none")][0], ctx) < plain, c


def test_static_factor_is_the_training_mean_and_one_for_stein_har(ctx, grid_runs):
    """The static factor multiplies each fold's forecasts by the mean of tr(F^-1 S)/n over its training rows.
    For a HAR fitted by Stein loss that mean is 1 by the first-order condition, so the factor changes nothing."""
    for name in ("ewma|geo", "bekk|arith", "dcc|arith"):
        f0, fs = grid_runs[(name, "none")][0], grid_runs[(name, "static")]
        for fold, p in zip(ctx.folds, fs[1]["per_fold"]):
            assert np.isclose(p["kappa_test_mean"], p["rho_train_mean"])
            if "ewma" not in name:  # (the EWMA may choose another decay when the factor is part of the validation)
                assert np.allclose(fs[0][fold.test], p["rho_train_mean"] * f0[fold.test], rtol=1e-12)
    for c in (None, "arith", "geo", "matrix", "geocorr"):
        _, meta = grid_runs[(f"har_q|{c}", "static")]
        assert np.allclose([p["rho_train_mean"] for p in meta["per_fold"]], 1.0, atol=2e-3), c
    # by hand for one fold of the EWMA: the factor from the training rows of the path with the chosen decay
    f, meta = grid_runs[("ewma|None", "static")]
    fold, p = ctx.folds[1], meta["per_fold"][1]
    path = bm.ewma_paths(ctx.cov, [p["hyper"]])[0]
    rows = fold.train[1:]
    k = bm.stein_ratio(path[rows], ctx.cov[rows]).mean()
    assert np.isclose(k, p["rho_train_mean"]) and np.allclose(f[fold.test], k * path[fold.test], rtol=1e-12)


def test_online_factor_by_hand(ctx, grid_runs):
    f, meta = grid_runs[("har_q|geo", "online")]
    f0 = grid_runs[("har_q|geo", "none")][0]
    fold, p = ctx.folds[1], meta["per_fold"][1]
    # rebuild the path with the fold's parameters: the same core, no scale factor
    core = bm.HarCore("geo", "qlike")
    path = core.paths(ctx, fold.train, int(fold.test.max()) + 1, core.grid)[0][0]
    assert np.allclose(path[fold.test], f0[fold.test], rtol=1e-12)
    ok = np.flatnonzero(np.isfinite(path).all((1, 2)))
    rho = np.full(len(path), np.nan)
    rho[ok] = bm.stein_ratio(path[ok], ctx.cov[ok])
    lam = 0.5 ** (1.0 / (p["half_life_days"] * ctx.per_day))
    for t in fold.test[[0, 1, 7, -1]]:
        past = ok[ok < t]
        w = lam ** (t - 1 - past)
        assert np.allclose(f[t], (w * rho[past]).sum() / w.sum() * path[t], rtol=1e-10)


def lookahead_pair(panel, build, t0_of):
    """ctx on the panel and on a copy in which every return from window t0 on is replaced."""
    c1 = build(panel)
    fold = c1.folds[0]
    t0 = t0_of(fold)
    s = c1.series
    rng = np.random.default_rng(99)
    ret = panel.ret.copy()
    d0, m0 = int(s.day[t0]), int(s.slot[t0]) * int(s.window)
    ret[d0, m0:] = 3e-4 * rng.standard_normal(ret[d0, m0:].shape)
    ret[d0 + 1:] = 3e-4 * rng.standard_normal(ret[d0 + 1:].shape)
    c2 = build(Panel(ret, panel.dates, panel.roots, panel.minutes))
    assert np.array_equal(c2.cov[:t0], c1.cov[:t0]) and not np.allclose(c2.cov[t0], c1.cov[t0])
    before, after = fold.test[fold.test <= t0], fold.test[fold.test > t0]
    assert len(before) > 5 and len(after) > 5
    return c1, c2, before, after


def test_no_lookahead_every_variant(panel, grid_runs):
    """Replace every return from window t0 on (so every realized matrix from t0 on): the forecasts of the test
    windows up to and including t0 must not change, later ones must. Every core, centre and scale factor."""
    c1, c2, before, after = lookahead_pair(panel, make_ctx, lambda fold: int(fold.test[len(fold.test) // 2]))
    for name, core in all_cores().items():
        for sc in bm.SCALES:
            f1 = grid_runs[(name, sc)][0]
            f2, _ = bm.run_core(c2, core, sc, HALF_LIVES)
            assert np.allclose(f1[before], f2[before], rtol=1e-10, atol=0), (name, sc)
            assert not np.allclose(f1[after], f2[after], rtol=1e-6, atol=0), (name, sc)


def test_dcc_profile_centres(panel):
    ret = panel.ret
    fits = {p: bm.dcc_fit(ret, 1, True, 40, method="composite", profile=p) for p in ("arith", "geo", "median", "wins99")}
    base = bm.dcc_fit(ret, 1, True, 40, method="composite")
    assert base["scale"] == fits["arith"]["scale"] and base["a"] == fits["arith"]["a"]
    for p, fit in fits.items():
        scl = np.asarray(fit["scale"])
        assert scl.shape == (140, 4) and (scl > 0).all() and fit["profile"] == p
        assert np.array_equal(scl[0], scl[4]) and not np.array_equal(scl[0], scl[5])  # constant on 5-minute blocks
        assert np.linalg.eigvalsh(bm.dcc_path(ret, fit, WINDOW))[:, 0].min() > 0
    r, level = bm._dcc_prepare(ret, 1, True)
    sq = (r[:40] / level[:40, None, :]) ** 2
    assert np.allclose(np.asarray(fits["median"]["scale"])[7] ** 2, np.median(sq[:, 5:10].mean(1), 0))
    assert np.allclose(np.asarray(fits["geo"]["scale"])[7] ** 2, np.exp(np.log(sq[:, 5:10].mean(1)).mean(0)))
    # the cache key separates the profiles and keeps the old key for the arithmetic one
    assert bm._dcc_key(ret, panel.roots, 1, True, 40, "full") == bm._dcc_key(ret, panel.roots, 1, True, 40, "full", "arith")
    assert bm._dcc_key(ret, panel.roots, 1, True, 40, "full") != bm._dcc_key(ret, panel.roots, 1, True, 40, "full", "geo")


# ---------------------------------------------------------------- series that are not built from the bars

T_WINDOW = 15  # 9 windows in a 140-minute session: the last 5 minutes belong to no window


def tick_like(panel, seed=7, noise=True, mult=None, shrink=0.0, drop_days=()):
    """A series with the layout of the tick-based ones: windows of T_WINDOW minutes from the session start
    that do not tile the session, and a target that is NOT the realized matrix of the one-minute bars:
    B C B' (a fixed distortion of scale and correlation) times independent noise."""
    rng = np.random.default_rng(seed)
    days, minutes, n = panel.ret.shape
    k = minutes // T_WINDOW
    keep = np.array([d for d in range(days) if d not in drop_days])
    day, slot = np.repeat(np.arange(len(keep)), k), np.tile(np.arange(k), len(keep))
    r = panel.ret[keep[day][:, None], slot[:, None] * T_WINDOW + np.arange(T_WINDOW)[None, :]]
    bar = np.einsum("tmi,tmj->tij", r, r)
    if mult is not None:
        cov = mult * bar
    else:
        b = np.eye(n) * np.array([1.3, 0.8, 1.0, 1.1][:n]) + 0.1
        cov = b @ bar @ b.T
        if noise:
            w = rng.standard_normal((len(bar), 40, n))
            low = np.linalg.cholesky(cov)
            x = np.einsum("tij,tmj->tmi", low, w)
            cov = np.einsum("tmi,tmj->tij", x, x) / 40
    if shrink:
        from spdcov.rcov import shrink_to_diagonal
        cov = shrink_to_diagonal(cov, shrink)
    return CovSeries(bm.sym(cov), day, slot, panel.dates[keep], list(panel.roots), T_WINDOW, 0.25, shrink, label="tick_test")


def tick_ctx(panel, **kw):
    series = tick_like(panel, **kw)
    folds = ev.walk_forward(series, first_train_days=TRAIN_DAYS, test_days=TEST_DAYS)
    return bm.Ctx(series, panel, folds, val_days=VAL_DAYS)


def test_window_returns_for_windows_that_do_not_tile(panel):
    c = tick_ctx(panel)
    s = c.series
    assert s.per_day == 9 and len(s) == 64 * 9 and not c.bar_based and c.bar_cov is not None
    r = bm.window_returns(c.panel, s)
    assert r.shape == (len(s), T_WINDOW, 4)
    for t in (0, 8, 9, 100, len(s) - 1):
        d, k = int(s.day[t]), int(s.slot[t])
        assert np.array_equal(r[t], panel.ret[d, k * T_WINDOW:(k + 1) * T_WINDOW])
        assert same_matrices(c.bar_cov[t], r[t].T @ r[t])
    # the DCC forecast path has one entry per whole window of every panel day; the series is found in it by position
    pos = bm.dcc_positions(c)
    assert np.array_equal(pos, np.arange(len(s)))
    bins = bm.dcc_window_bins(panel.ret, 1, T_WINDOW)
    assert np.array_equal(bins[pos], r)
    bins5 = bm.dcc_window_bins(panel.ret, 5, T_WINDOW)
    assert np.allclose(bins5[pos], r.reshape(len(s), 3, 5, 4).sum(2), rtol=1e-12, atol=1e-18)
    p = bm.dcc_fit(panel.ret, 1, True, 40, method="composite")
    assert bm.dcc_path(panel.ret, p, T_WINDOW).shape == (64 * 9, 4, 4)
    # a bar-based series is recognised as such, with or without shrinkage
    assert make_ctx(panel).bar_based and make_ctx(panel, shrink=0.05).bar_based and make_ctx(panel).bar_cov is None
    assert make_ctx(panel).inputs_note == "" and "bar returns" in c.inputs_note and "A_k F A_k" in c.inputs_note


def test_panel_is_aligned_to_the_days_of_the_series(panel):
    """The series lacks some panel days (and the panel has more assets, in another order)."""
    wide = Panel(np.concatenate([panel.ret[:, :, ::-1], panel.ret[:, :, :1]], 2), panel.dates,
                 list(panel.roots[::-1]) + ["EXTRA"], panel.minutes)
    series = tick_like(panel, drop_days=(3, 20, 21))
    folds = ev.walk_forward(series, first_train_days=TRAIN_DAYS, test_days=TEST_DAYS)
    c = bm.Ctx(series, wide, folds, val_days=VAL_DAYS)
    assert c.panel.roots == list(panel.roots) and np.array_equal(c.panel.dates, series.dates) and c.panel.ret.shape[0] == 61
    t = int(np.flatnonzero((series.day == 3) & (series.slot == 2))[0])  # day index 3 of the series is panel day 4
    assert np.array_equal(bm.window_returns(c.panel, series)[t], panel.ret[4, 30:45])
    missing = CovSeries(series.cov, series.day, series.slot, series.dates + 1000, series.roots, T_WINDOW, 0.25, 0.0, label="tick_x")
    with pytest.raises(ValueError):
        bm.Ctx(missing, panel, folds)
    long = CovSeries(series.cov, series.day, series.slot, series.dates, series.roots, 16, 0.25, 0.0, label="tick_x")
    with pytest.raises(ValueError):  # 9 windows of 16 minutes do not fit in 140
        bm.Ctx(long, panel, folds)


def test_scale_matching(panel):
    c = tick_ctx(panel)
    s = c.series
    rows = c.folds[0].train
    a = c.target_maps(rows)
    assert a.shape == (9, 4, 4)
    for k in range(9):  # per slot: the mapped training mean of the bar matrices is the training mean of the target
        r = rows[s.slot[rows] == k]
        assert np.linalg.eigvalsh(a[k])[0] > 0 and np.allclose(a[k], a[k].T)
        assert np.allclose(a[k] @ c.bar_cov[r].mean(0) @ a[k], s.cov[r].mean(0), rtol=1e-9)
    f = c.to_target(c.bar_cov, rows)
    assert np.allclose(f[100], a[s.slot[100]] @ c.bar_cov[100] @ a[s.slot[100]], rtol=1e-12)
    sub = np.array([5, 77, 300])
    assert np.allclose(c.to_target(c.bar_cov[sub], rows, sub), f[sub], rtol=1e-12)
    # training rows only: a change of the target after them does not move the maps
    s2 = tick_like(panel)
    s2.cov[rows[-1] + 1:] *= 5.0
    c2 = bm.Ctx(s2, panel, c.folds, val_days=VAL_DAYS)
    assert np.array_equal(c2.target_maps(rows), a)
    # a target that is exactly 1.69 x the bar matrix: the map is 1.3 x identity and the forecast 1.69 x the bar forecast
    cm = tick_ctx(panel, mult=1.69)
    assert not cm.bar_based and np.allclose(cm.target_maps(rows), 1.3 * np.eye(4), atol=1e-9)
    bar_series = CovSeries(cm.bar_cov, cm.series.day, cm.series.slot, cm.series.dates, cm.series.roots, T_WINDOW, 1, 0.0)
    bar_ctx = bm.Ctx(bar_series, panel, cm.folds, val_days=VAL_DAYS)
    assert bar_ctx.bar_based
    idx = ev.test_index(cm.folds)
    for core in (bm.DccCore(1, True, "arith"), bm.DccCore(5, False, "geo")):
        ft, meta = bm.run_core(cm, core, "none")
        fb, _ = bm.run_core(bar_ctx, core, "none")
        assert np.allclose(ft[idx], 1.69 * fb[idx], rtol=1e-8)
        assert "bar returns" in meta["description"]
    lt, lb = bm.ledoit_wolf(cm), bm.ledoit_wolf(bar_ctx)
    for name in ("ledoit_wolf", "ledoit_wolf_corr"):
        assert np.allclose(lt[name][0][idx], 1.69 * lb[name][0][idx], rtol=1e-8)
        assert lt[name][1]["K_per_fold"] == lb[name][1]["K_per_fold"] and "bar returns" in lt[name][1]["description"]
    # a slot with too few training rows uses the pooled map
    few = rows[(s.slot[rows] != 4) | (np.arange(len(rows)) < 60)]
    a_few = c.target_maps(few)
    pooled = bm.spd_map(c.bar_cov[few].mean(0), s.cov[few].mean(0))
    assert np.allclose(a_few[4], pooled) and not np.allclose(a_few[3], pooled)


def test_all_baselines_on_a_tick_like_series(panel):
    """Every round-one group runs on the tick-like layout, with and without shrinkage; the return-based models
    say what their inputs are; a model on returns is on the scale of the target."""
    for shrink in (0.0, 0.05):
        c = tick_ctx(panel, shrink=shrink)
        done = bm.run(c)
        idx = ev.test_index(c.folds)
        assert len(done) == 24
        for name in ("ledoit_wolf", "ledoit_wolf_corr", "dcc_mc_1m", "dcc_5m"):
            assert "bar returns" in done[name][1]["description"], name
        assert "bar returns" not in done["ewma"][1]["description"]
        for name in ("dcc_mc_1m", "ledoit_wolf"):
            rho = bm.stein_ratio(done[name][0][idx], c.cov[idx]).mean()
            assert 0.7 < rho < 1.8, (name, rho)
        # without the map the DCC forecast of the bar matrix is far from the target's scale
        raw, _ = bm.run_core(bm.Ctx(CovSeries(c.bar_cov, c.series.day, c.series.slot, c.series.dates, c.series.roots, T_WINDOW, 1, shrink),
                                    panel, c.folds, val_days=VAL_DAYS), bm.DccCore(1, True, "arith"), "none")
        assert ev.loss_qlike(done["dcc_mc_1m"][0][idx], c.cov[idx]).mean() < ev.loss_qlike(raw[idx], c.cov[idx]).mean()


def test_no_lookahead_on_a_tick_like_series(panel):
    """As test_no_lookahead_every_variant, for a target that is not built from the bars: the returns and the
    target change from window t0 on (the target is a function of the returns of its window and of noise that
    is the same in both runs)."""
    c1, c2, before, after = lookahead_pair(panel, tick_ctx, lambda fold: int(fold.test[len(fold.test) // 2]))
    d1, d2 = bm.run(c1), bm.run(c2)
    assert set(d1) == set(d2) and len(d1) == 24
    for name in d1:
        f1, f2 = d1[name][0], d2[name][0]
        assert np.allclose(f1[before], f2[before], rtol=1e-9, atol=0), name
        assert not np.allclose(f1[after], f2[after], rtol=1e-6, atol=0), name
    cores = {"ewma|geo": bm.EwmaCore("geo"), "har_q|geocorr": bm.HarCore("geocorr"), "bekk|median": bm.BekkCore("median"),
             "dcc|geo": bm.DccCore(1, True, "geo"), "dcc|arith": bm.DccCore(1, True, "arith")}
    for name, core in cores.items():
        for sc in bm.SCALES:
            f1, _ = bm.run_core(c1, core, sc, HALF_LIVES)
            f2, _ = bm.run_core(c2, core, sc, HALF_LIVES)
            assert np.allclose(f1[before], f2[before], rtol=1e-9, atol=0), (name, sc)
            assert not np.allclose(f1[after], f2[after], rtol=1e-6, atol=0), (name, sc)


# ---------------------------------------------------------------- the frozen list (experiments/f0_final.py)

from experiments import f0_final as fin  # noqa: E402


def test_final_list_is_fixed():
    assert fin.MODELS == ("base_persistence", "base_ewma", "base_har_arith", "base_har_geocorr", "base_har_wins99", "base_dcc",
                          "base_dcc_wins99", "base_bekk")
    assert len(fin.MODELS) <= 8 and all(m.startswith("base_") for m in fin.MODELS) and set(fin.TEXT) == set(fin.MODELS)
    assert fin.references(18, 1) == ("base_har_arith", "base_har_geocorr") and fin.references(6, 1) == fin.references(18, 1)
    assert fin.references(18, 4) == ("base_har_arith", "base_har_geocorr") and fin.references(18, 18) == fin.references(18, 2)
    assert fin.references(6, 8) == ("base_dcc", "base_dcc_wins99") and fin.references(6, 18) == fin.references(6, 8)
    for pair in fin.REFERENCES.values():
        assert set(pair) <= set(fin.MODELS)
    for name in fin.MODELS:
        assert name in fin.__doc__


@pytest.fixture(scope="module")
def final_runs(ctx):
    return {name: fin.run_model(ctx, name) for name in fin.MODELS}


def test_final_models_are_the_documented_ones(ctx, final_runs, grid_runs, done):
    idx = ev.test_index(ctx.folds)
    same = {"base_ewma": done["ewma"][0], "base_har_arith": done["har_slotm_q"][0], "base_dcc": done["dcc_mc_1m"][0],
            "base_har_geocorr": grid_runs[("har_q|geocorr", "none")][0], "base_har_wins99": grid_runs[("har_q|wins99", "none")][0],
            "base_dcc_wins99": grid_runs[("dcc|wins99", "none")][0]}
    for name, ref in same.items():
        assert same_matrices(final_runs[name][0][idx], ref[idx], 1e-10), name
    assert np.array_equal(final_runs["base_persistence"][0][1:], ctx.cov[:-1])
    bekk, _ = bm.run_core(ctx, bm.BekkCore("wins99"), "none")
    assert same_matrices(final_runs["base_bekk"][0][idx], bekk[idx], 1e-12)
    for name, (f, meta) in final_runs.items():
        assert np.array_equal(f[idx], f[idx].transpose(0, 2, 1)) and np.linalg.eigvalsh(f[idx])[:, 0].min() > 0, name
        assert meta["model"] == name and meta["description"] and meta["inputs"], name
        assert ("bar returns" in meta["inputs"]) == (name in fin.DCC_MODELS), name
    # one window per day: no time of day, the three HAR models coincide
    one = make_ctx(ctx.panel, window=140)
    i1 = ev.test_index(one.folds)
    h = [fin.run_model(one, m)[0][i1] for m in ("base_har_arith", "base_har_geocorr", "base_har_wins99")]
    assert same_matrices(h[0], h[1], 1e-9) and same_matrices(h[0], h[2], 1e-9)


def test_final_no_lookahead(panel, final_runs):
    c1, c2, before, after = lookahead_pair(panel, make_ctx, lambda fold: int(fold.test[len(fold.test) // 2]))
    for name in fin.MODELS:
        f1, f2 = final_runs[name][0], fin.run_model(c2, name)[0]
        assert np.allclose(f1[before], f2[before], rtol=1e-10, atol=0), name
        assert not np.allclose(f1[after], f2[after], rtol=1e-6, atol=0), name


def test_final_list_on_a_tick_like_series(panel):
    """The whole list on a target that is not built from the bars, with windows that do not tile the session:
    runs, positive definite, no lookahead, and the DCC models say that their inputs are bar returns."""
    c1, c2, before, after = lookahead_pair(panel, lambda p: tick_ctx(p, shrink=0.01), lambda fold: int(fold.test[len(fold.test) // 2]))
    idx = ev.test_index(c1.folds)
    for name in fin.MODELS:
        f1, meta = fin.run_model(c1, name)
        f2, _ = fin.run_model(c2, name)
        assert np.linalg.eigvalsh(f1[idx])[:, 0].min() > 0, name
        assert np.allclose(f1[before], f2[before], rtol=1e-9, atol=0), name
        assert not np.allclose(f1[after], f2[after], rtol=1e-6, atol=0), name
        if name in fin.DCC_MODELS:
            assert "not built from them" in meta["inputs"] and "A_k F A_k" in meta["description"], name
            assert 0.7 < bm.stein_ratio(f1[idx], c1.cov[idx]).mean() < 1.8, name
        else:
            assert meta["inputs"] == "the target series only", name


def test_final_run_config_unattended(panel, tmp_path, monkeypatch):
    """run_config on a name it has never seen: series and panel come from the name; outputs are written."""
    series = tick_like(panel, shrink=0.01)
    import spdcov.data as data
    monkeypatch.setattr(fin, "standard_series", lambda name: series)
    monkeypatch.setattr(fin, "panel_for", lambda name: panel)
    monkeypatch.setattr(fin, "standard_folds", lambda s: ev.walk_forward(s, first_train_days=TRAIN_DAYS, test_days=TEST_DAYS))
    monkeypatch.setattr(fin, "OUT", tmp_path / "final")
    monkeypatch.setattr(fin, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(data, "ROOT", tmp_path)
    saved = {}
    monkeypatch.setattr(fin, "save_forecast", lambda config, model, f, meta: saved.__setitem__(model, (config, f, meta)))
    monkeypatch.setattr(fin, "make_ctx", lambda config, n_folds=None, cache_dir=None, series=None, panel=None:
                        bm.Ctx(fin.standard_series(config), fin.panel_for(config),
                               fin.standard_folds(fin.standard_series(config))[:n_folds], val_days=VAL_DAYS, cache_dir=tmp_path / "cache"))
    out = fin.run_config("hold_tick_new", n_jobs=1, log=lambda s: None)
    assert set(saved) == set(fin.MODELS) and list(out["table"].index) == list(fin.MODELS)
    for model, (config, f, meta) in saved.items():
        assert config == "hold_tick_new" and f.shape == series.cov.shape
        assert meta["list_frozen"] == fin.FROZEN and meta["reference_a"] == "base_dcc" and meta["class"] == "intraday6"
        assert meta["target_built_from_panel_returns"] is False and meta["written_by"] == "experiments/f0_final.py"
    assert (tmp_path / "final" / "hold_tick_new" / "losses.csv").exists() and (tmp_path / "final" / "hold_tick_new" / "hyper.json").exists()
    json.loads((tmp_path / "final" / "hold_tick_new" / "hyper.json").read_text())
    # a smoke run saves nothing
    saved.clear()
    fin.run_config("hold_tick_new", n_jobs=1, n_folds=1, save=False, log=lambda s: None)
    assert not saved


# ---------------------------------------------------------------- the final scorer (experiments/f9_final.py)

from experiments import f9_final as fs  # noqa: E402


def noisy(cov, rng, sd, scale=1.0):
    """A forecast: the target times a factor and symmetric multiplicative noise (positive definite)."""
    n = cov.shape[-1]
    e = rng.standard_normal(cov.shape) * sd
    a = np.eye(n) + 0.5 * (e + e.transpose(0, 2, 1))
    return bm.sym(scale * a @ cov @ a.transpose(0, 2, 1))


@pytest.fixture(scope="module")
def scored(panel, tmp_path_factory):
    """A six-asset-class series (4 assets, 4 windows a day) with planted forecast files."""
    import pandas as pd
    root = tmp_path_factory.mktemp("final")
    folder = root / "forecasts"
    folder.mkdir()
    c = make_ctx(panel, shrink=0.05)
    series, folds = c.series, c.folds
    idx = ev.test_index(folds)
    rng = np.random.default_rng(5)
    sd = {"base_persistence": 0.15, "base_ewma": 0.12, "base_har_arith": 0.08, "base_har_geocorr": 0.08, "base_har_wins99": 0.08,
          "base_dcc": 0.07, "base_dcc_wins99": 0.06, "base_bekk": 0.09, "fin_riem_ar": 0.08, "fin_le_ar": 0.08, "fin_euc_ar": 0.15,
          "fin_riem_ar_xs": 0.05, "fin_riem_ard_xs": 0.06, "fin_le_kf_xs": 0.05, "ae_final_one": 0.1}
    fc = {m: noisy(series.cov, rng, v) for m, v in sd.items()}
    # the arithmetic-centre DCC reference is badly wrong for asset 2 in one test window (the copper case)
    t_bad = int(idx[17])
    d = np.ones(4); d[2] = 0.05
    fc["base_dcc"][t_bad] = bm.scale(fc["base_dcc"][t_bad], d)
    for m, f in fc.items():
        f = f.copy(); f[: idx[0]] = np.nan
        np.savez_compressed(folder / f"{m}.npz", F=f)
    np.savez_compressed(folder / "ewma.npz", F=fc["base_ewma"])               # not in the fixed lists: ignored
    np.savez_compressed(folder / "fin_extra.npz", F=fc["base_ewma"])          # not in the fixed lists: ignored
    out = root / "scores" / "six35"
    kw = dict(folder=folder, out=out, n_boot=300, mcs_reps=200, series=series, folds=folds, log=lambda s: None)
    summary = fs.score_config("six35", **kw)
    return {"root": root, "folder": folder, "out": out, "summary": summary, "series": series, "folds": folds, "idx": idx, "fc": fc,
            "t_bad": t_bad, "kw": kw, "read": lambda name: pd.read_csv(out / name)}


def test_final_scorer_models_and_families(scored):
    s = scored["summary"]
    assert s["class"] == "intraday6" and (s["reference_a"], s["reference_b"]) == ("base_dcc", "base_dcc_wins99")
    assert s["families"]["base"]["status"] == "complete" and s["families"]["fin"]["status"] == "complete"
    assert s["families"]["ae_final"]["present"] == ["ae_final_one"] and not s["skipped_files"]
    m = scored["read"]("models.csv").set_index("model")
    assert list(m.index) == list(fs.BASE) + list(fs.FIN) + ["ae_final_one"]  # nothing outside the fixed lists
    series, idx = scored["series"], scored["idx"]
    c = series.cov[idx]
    for name in ("base_ewma", "fin_riem_ar_xs"):
        ft = scored["fc"][name][idx]
        assert np.isclose(m.loc[name, "qlike"], ev.loss_qlike(ft, c).mean()) and np.isclose(m.loc[name, "frobenius"], ev.loss_frobenius(ft, c).mean())
        assert m.loc[name, "qlike_ci95_lo"] < m.loc[name, "qlike"] < m.loc[name, "qlike_ci95_hi"]
        assert np.isclose(m.loc[name, "airm"], ev.loss_airm(ft, c).mean())
        from experiments.f9_score import unshrunk
        gmv = ev.gmv_realized_variance(ft, unshrunk(series)[idx]).mean()
        assert np.isclose(m.loc[name, "gmv_vol_ann"], np.sqrt(gmv * 4 * 252))
    assert m.qlike_folds_lowest.sum() == len(scored["folds"]) and m.frobenius_folds_lowest.sum() == len(scored["folds"])
    assert bool(m.loc["fin_riem_ar_xs", "qlike_in_mcs10"]) and m.qlike_in_mcs10.dtype == bool and m.frobenius_in_mcs10.dtype == bool
    assert np.isclose(m.qlike_vs_best.min(), 1.0)
    pf = scored["read"]("per_fold.csv")
    assert len(pf) == len(m) * len(scored["folds"])
    w = pf[pf.model == "base_ewma"]
    assert np.isclose((w.qlike * w.n).sum() / w.n.sum(), m.loc["base_ewma", "qlike"])


def test_final_scorer_questions(scored):
    q = scored["read"]("questions.csv")
    assert set(q.question) == {"q1", "q2", "q3", "q4", "q5"} and (q.status == "ok").all()
    series, idx, fc = scored["series"], scored["idx"], scored["fc"]
    c = series.cov[idx]
    stein = lambda m: ev.loss_qlike(fc[m][idx], c)  # noqa: E731
    r = q[(q.question == "q1") & (q.loss == "Stein")].iloc[0]
    assert (r.A, r.B) == ("fin_riem_ar", "fin_le_ar") and np.isclose(r.rel, stein("fin_riem_ar").mean() / stein("fin_le_ar").mean() - 1)
    assert r.ci95_lo < r.rel < r.ci95_hi and r.result == ("inside" if abs(r.rel) <= 0.02 else "outside")
    dm = ev.diebold_mariano(stein("fin_riem_ar"), stein("fin_le_ar"))
    assert np.isclose(r.dm_stat, dm["stat"]) and np.isclose(r.dm_p, dm["p"]) and 0 <= r.folds_A_better <= r.n_folds
    r = q[(q.question == "q2") & (q.loss == "Stein")].iloc[0]
    assert r.rel > 0.10 and r.result == "inside" and r.dm_stat > 2 and r.folds_A_better == 0  # the Euclidean file is much noisier
    assert pd_isna(q[(q.question == "q2") & (q.loss == "Frobenius")].iloc[0].result)
    q3 = q[(q.question == "q3") & (q.loss == "Stein") & q.in_plan]
    assert not (q[q.question == "q3"].role == "(post hoc)").any()  # a reference has the lowest loss of base_*: no extra row
    assert list(q3.B) == ["base_dcc", "base_dcc_wins99"] and list(q3.A) == ["fin_riem_ar_xs"] * 2
    ra, rb = q3.iloc[0], q3.iloc[1]
    assert ra.rel < -0.03 and ra.result.startswith("outside (allowed") and "(a)" in ra.role and "(b)" in rb.role
    assert rb.result == ("inside" if -0.03 <= rb.rel <= 0 else "outside")
    q4 = q[q.question == "q4"]
    assert len(q4) == 2 and set(q4.A) == {"base_dcc", "base_dcc_wins99"} and (q4.B == "fin_riem_ar_xs").all()  # xs is the best fin_*
    assert list(q4.in_plan) == [True, False]
    assert (q4.result == ["inside" if x <= 0.03 else "outside" for x in q4.rel]).all()
    q5 = q[q.question == "q5"]
    assert list(q5.loss) == ["Stein", "Frobenius"] and q5.iloc[1].prediction == "filter worse"
    assert q5.iloc[1].result == ("inside" if q5.iloc[1].rel > 0 else "outside")


def pd_isna(x):
    import pandas as pd
    return bool(pd.isna(x))


def test_final_scorer_finds_the_asset_and_the_window(scored):
    """The planted error (one asset, one window, in reference (a)) is what the two diagnostics show."""
    loo = scored["read"]("leave_one_out.csv").set_index("left_out")
    assert list(loo.index) == ["(none)"] + list(scored["series"].roots)
    rel = loo["rel_vs_base_dcc"]
    assert rel["A2"] > rel["(none)"] + 0.05 and abs(rel.drop(["A2", "(none)"]) - rel["(none)"]).max() < 0.05
    series, idx, fc = scored["series"], scored["idx"], scored["fc"]
    keep = [0, 1, 3]
    sub = np.ix_(np.arange(len(idx)), keep, keep)
    assert np.isclose(loo.loc["A2", "fin_riem_ar_xs"], ev.loss_qlike(fc["fin_riem_ar_xs"][idx][sub], series.cov[idx][sub]).mean())
    top = scored["read"]("top_windows.csv")
    t = top[(top.question == "q3") & (top.B == "base_dcc") & (top.loss == "Stein")]
    assert len(t) == fs.TOP and t.iloc[0]["index"] == scored["t_bad"] and t.iloc[0]["diff"] < 0 and t.iloc[0]["rank"] == 1
    assert t.iloc[0]["date"] == str(series.dates[series.day[scored["t_bad"]]]) and t.iloc[0]["slot"] == series.slot[scored["t_bad"]]
    assert (np.abs(t["diff"].values[:-1]) >= np.abs(t["diff"].values[1:])).all()
    d = ev.loss_qlike(fc["fin_riem_ar_xs"][idx], series.cov[idx]) - ev.loss_qlike(fc["base_dcc"][idx], series.cov[idx])
    assert np.isclose(t.iloc[0]["share_of_total_diff"], d[17] / d.sum())


def test_final_scorer_is_idempotent_and_tolerates_missing_families(scored, tmp_path):
    import shutil
    before = {n: (scored["out"] / n).read_text() for n in ("models.csv", "questions.csv", "leave_one_out.csv", "top_windows.csv", "per_fold.csv")}
    fs.score_config("six35", **scored["kw"])
    for n, text in before.items():
        assert (scored["out"] / n).read_text() == text, n
    # only the classical family, one broken file
    folder = tmp_path / "forecasts"
    folder.mkdir()
    for m in fs.BASE:
        shutil.copy(scored["folder"] / f"{m}.npz", folder / f"{m}.npz")
    bad = scored["fc"]["base_bekk"].copy(); bad[scored["idx"][3]] *= -1
    np.savez_compressed(folder / "base_bekk.npz", F=bad)
    out = tmp_path / "scores" / "v2_six35"
    kw = dict(scored["kw"], folder=folder, out=out)
    s = fs.score_config("v2_six35", **kw)
    assert s["families"]["fin"]["status"] == "missing" and s["families"]["ae_final"]["status"] == "missing"
    assert s["families"]["base"]["status"] == "partial" and s["families"]["base"]["missing"] == ["base_bekk"]
    assert "positive definite" in s["skipped_files"]["base_bekk"]
    import pandas as pd
    q = pd.read_csv(out / "questions.csv")
    assert (q.status != "ok").all() and q.status.str.startswith("missing:").all() and len(q) >= 9
    assert len(pd.read_csv(out / "models.csv")) == len(fs.BASE) - 1
    # the family arrives: the same command now answers the questions
    for m in fs.FIN:
        shutil.copy(scored["folder"] / f"{m}.npz", folder / f"{m}.npz")
    s = fs.score_config("v2_six35", **kw)
    assert s["families"]["fin"]["status"] == "complete" and (pd.read_csv(out / "questions.csv").status == "ok").all()
    # an empty folder is not an error either
    empty = fs.score_config("v2_daily", **dict(kw, folder=tmp_path / "nothing", out=tmp_path / "scores" / "v2_daily"))
    assert empty["models"] == [] and empty["families"]["base"]["status"] == "missing"
    # group files from whatever has been scored
    path = fs.write_group("v2", tmp_path / "scores")
    text = path.read_text()
    assert path.name == "v2.md" and "Question 3" in text and "v2_six35" in text and "v2_daily" in text and "missing" in text
    for n in ("v2_q1.csv", "v2_q3.csv", "v2_q4.csv", "v2_models.csv", "v2_leave_one_out.csv"):
        assert (tmp_path / "scores" / n).exists(), n
    assert fs.write_group("hold", tmp_path / "scores") is None
    assert fs._order(["v2_six35", "v2_w70", "v2_daily", "v2_half"]) == ["v2_daily", "v2_half", "v2_w70", "v2_six35"]


def test_final_scorer_daily_class(panel, tmp_path):
    """One window per day: references (a) and (b) are the HAR models, no question 4, no Frobenius prediction in question 5."""
    c = make_ctx(panel, window=140)
    rng = np.random.default_rng(6)
    folder = tmp_path / "f"
    folder.mkdir()
    for m in ("base_har_arith", "base_har_geocorr", "fin_riem_ar_xs", "fin_le_kf_xs"):
        np.savez_compressed(folder / f"{m}.npz", F=noisy(c.cov, rng, 0.1))
    s = fs.score_config("daily", folder=folder, out=tmp_path / "o", n_boot=100, mcs_reps=100, series=c.series, folds=c.folds, log=lambda s: None)
    import pandas as pd
    q = pd.read_csv(tmp_path / "o" / "questions.csv")
    assert s["class"] == "daily" and "q4" not in set(q.question)
    assert set(q[(q.question == "q3")].B) == {"base_har_arith", "base_har_geocorr"} and (q[q.question == "q3"].status == "ok").all()
    # another classical model with a lower loss than both references: one extra row, marked as not part of the plan
    np.savez_compressed(folder / "base_bekk.npz", F=noisy(c.cov, rng, 0.03))
    fs.score_config("daily", folder=folder, out=tmp_path / "o", n_boot=100, mcs_reps=100, series=c.series, folds=c.folds, log=lambda s: None)
    q = pd.read_csv(tmp_path / "o" / "questions.csv")
    extra = q[(q.question == "q3") & (q.role == "(post hoc)")]
    assert len(extra) == 1 and extra.iloc[0].B == "base_bekk" and not extra.iloc[0].in_plan and pd.isna(extra.iloc[0].result)
    assert extra.iloc[0].rel > 0 and pd.isna(extra.iloc[0].dm_p) and pd.isna(extra.iloc[0].dm_stat) and list(q[(q.question == "q3") & q.in_plan].B.unique()) == ["base_har_arith", "base_har_geocorr"]
    r = q[(q.question == "q5") & (q.loss == "Frobenius")].iloc[0]
    assert r.status == "ok" and pd.isna(r.result) and "no prediction" in r.note
    assert (q[q.question == "q1"].status == "missing: fin_riem_ar fin_le_ar").all()
