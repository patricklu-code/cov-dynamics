"""Tests of the classical baselines (spdcov/base_models.py, spdcov/dcc.py) and of the scorer
(experiments/f9_score.py)."""
import numpy as np
import pytest

from spdcov import base_models as bm
from spdcov import dcc
from spdcov import evaluate as ev
from spdcov.data import PANEL, CONFIGS, Panel, cov_series, load_panel, standard_series

WINDOW, VAL_DAYS, TRAIN_DAYS, TEST_DAYS = 35, 12, 44, 10


def make_panel(days=64, minutes=140, n=4, seed=0):
    """One-minute returns with a slow volatility level, a time-of-day pattern and correlation."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    sigma = a @ a.T / n + np.eye(n)
    low = np.linalg.cholesky(sigma)
    level = np.exp(np.cumsum(0.15 * rng.standard_normal(days)))
    prof = 1.0 + 1.5 * np.exp(-np.arange(minutes) / 30.0)
    vol = 1e-4 * np.sqrt(level[:, None] * prof[None, :])
    ret = (rng.standard_normal((days, minutes, n)) @ low.T) * vol[:, :, None]
    return Panel(ret, np.arange(days).astype("datetime64[D]"), [f"A{i}" for i in range(n)], np.arange(minutes))


def make_ctx(panel, shrink=0.0, window=WINDOW):
    series = cov_series(panel, window, shrink=shrink)
    folds = ev.walk_forward(series, first_train_days=TRAIN_DAYS, test_days=TEST_DAYS)
    return bm.Ctx(series, panel, folds, val_days=VAL_DAYS)


@pytest.fixture(scope="module")
def panel():
    return make_panel()


@pytest.fixture(scope="module")
def ctx(panel):
    return make_ctx(panel)


@pytest.fixture(scope="module")
def done(ctx):
    return bm.run(ctx)


EXPECTED = {"persistence", "seasonal_persistence", "ewma", "ewma_fixed", "ewma_fro", "ewma_airm_scaled", "ewma_slot", "ewma_slotm",
            "har", "har_q", "har_slot", "har_slotm_q", "har_slot_q", "realized_bekk", "realized_bekk_slot", "ledoit_wolf", "ledoit_wolf_corr", "dcc_garch",
            "dcc_w", "dcc_5m", "dcc_1m", "dcc_mc_5m", "dcc_mc_1m", "combo_all"}


# ---------------------------------------------------------------- alignment of returns and windows

def same_matrices(a, b, tol=1e-13):
    """Equal up to rounding in the order of summation: every element within tol of the matrix's largest entry."""
    return bool((np.abs(a - b).max((-1, -2)) <= tol * np.abs(b).max((-1, -2))).all())


def test_window_returns_reproduce_the_series(panel):
    for shrink in (0.0, 0.05):
        for window in (35, 70, 140):
            s = cov_series(panel, window, shrink=shrink)
            r = bm.window_returns(panel, s)
            assert r.shape == (len(s), window, 4)
            for t in (0, 1, len(s) // 2, len(s) - 1):  # by hand, from the day and slot of the series
                x = panel.ret[s.day[t], s.slot[t] * window:(s.slot[t] + 1) * window]
                assert np.array_equal(r[t], x)
            rebuilt = bm.to_series_scale(bm.raw_cov(panel, s), s)
            assert same_matrices(rebuilt, s.cov)


def test_dcc_bins_reproduce_the_series(panel):
    s = cov_series(panel, WINDOW)
    b1 = bm.dcc_window_bins(panel.ret, 1, WINDOW)  # the one-minute bins the DCC model assigns to each window
    assert same_matrices(np.einsum("tmi,tmj->tij", b1, b1), s.cov)
    assert np.array_equal(b1, bm.window_returns(panel, s))
    r = bm.window_returns(panel, s)
    for k in (5, 7, 35):  # coarser bins: each is the sum of its one-minute returns, in order
        bk = bm.dcc_window_bins(panel.ret, k, WINDOW)
        assert bk.shape == (len(s), WINDOW // k, 4)
        assert np.allclose(bk, r.reshape(len(s), WINDOW // k, k, 4).sum(2), rtol=1e-12, atol=1e-18)


@pytest.mark.skipif(not PANEL.exists(), reason="the market panel is only on the compute instance")
def test_alignment_on_the_market_panel():
    full = load_panel()
    for name, cfg in CONFIGS.items():
        s = standard_series(name, full)
        p = full if cfg["roots"] is None else full.select(cfg["roots"])
        assert same_matrices(bm.to_series_scale(bm.raw_cov(p, s), s), s.cov), name
        b1 = bm.dcc_window_bins(p.ret, 1, s.window)
        assert np.array_equal(b1, bm.window_returns(p, s)), name
        assert same_matrices(bm.to_series_scale(np.einsum("tmi,tmj->tij", b1, b1), s), s.cov), name
        t = len(s) // 3  # one window by hand, from the day and slot recorded in the series
        x = p.ret[s.day[t], s.slot[t] * s.window:(s.slot[t] + 1) * s.window]
        assert same_matrices(bm.to_series_scale(x.T @ x, s), s.cov[t]), name


# ---------------------------------------------------------------- the models

def test_all_models_present_and_spd(ctx, done):
    assert set(done) == EXPECTED
    idx = ev.test_index(ctx.folds)
    for name, (f, meta) in done.items():
        ft = f[idx]
        assert f.shape == ctx.cov.shape, name
        assert np.isfinite(ft).all(), name
        assert np.array_equal(ft, ft.transpose(0, 2, 1)), name
        assert np.linalg.eigvalsh(ft)[:, 0].min() > 0, name
        assert "description" in meta and "variants_tried" in meta, name


def test_no_lookahead(panel, ctx, done):
    """Replace every return from window t0 on (so also every realized matrix from t0 on): forecasts of
    test windows up to and including t0 must not change; later ones must."""
    fold = ctx.folds[0]
    t0 = int(fold.test[len(fold.test) // 2])
    s = ctx.series
    rng = np.random.default_rng(99)
    ret = panel.ret.copy()
    d0, m0 = int(s.day[t0]), int(s.slot[t0]) * s.window
    ret[d0, m0:] = 3e-4 * rng.standard_normal(ret[d0, m0:].shape)
    ret[d0 + 1:] = 3e-4 * rng.standard_normal(ret[d0 + 1:].shape)
    panel2 = Panel(ret, panel.dates, panel.roots, panel.minutes)
    ctx2 = make_ctx(panel2)
    assert np.array_equal(ctx2.cov[:t0], s.cov[:t0]) and not np.allclose(ctx2.cov[t0], s.cov[t0])
    done2 = bm.run(ctx2)
    before = fold.test[fold.test <= t0]
    after = fold.test[fold.test > t0]
    assert len(before) > 5 and len(after) > 5
    for name in EXPECTED:
        f1, f2 = done[name][0], done2[name][0]
        assert np.allclose(f1[before], f2[before], rtol=1e-10, atol=0), name
        assert not np.allclose(f1[after], f2[after], rtol=1e-6, atol=0), name  # the change does reach later forecasts


def test_paths_are_causal(ctx):
    """The building blocks used with frozen parameters: changing inputs from t0 on leaves outputs up to t0."""
    cov = ctx.cov
    t0 = 150
    rng = np.random.default_rng(5)
    cov2 = cov.copy()
    cov2[t0:] = cov[t0:][::-1] * rng.uniform(0.5, 2.0, (len(cov) - t0, 1, 1))
    assert np.array_equal(bm.ewma_paths(cov, bm.EWMA_GRID)[:, : t0 + 1], bm.ewma_paths(cov2, bm.EWMA_GRID)[:, : t0 + 1], equal_nan=True)
    lags = bm.har_lags(ctx.per_day)
    assert np.array_equal(bm.har_features(cov, lags)[:, : t0 + 1], bm.har_features(cov2, lags)[:, : t0 + 1], equal_nan=True)
    ret = ctx.panel.ret
    ret2 = ret.copy()
    d0, m0 = int(ctx.series.day[t0]), int(ctx.series.slot[t0]) * WINDOW
    ret2[d0, m0:] *= -2.0
    ret2[d0 + 1:] = ret[d0 + 1:][::-1]
    for k, mc in ((1, False), (5, True), (35, False)):
        p = bm.dcc_fit(ret, k, mc, d_end=40, method="composite")
        assert np.allclose(bm.dcc_path(ret, p, WINDOW)[: t0 + 1], bm.dcc_path(ret2, p, WINDOW)[: t0 + 1], rtol=1e-12, atol=0)
        assert not np.allclose(bm.dcc_path(ret, p, WINDOW)[t0 + 1], bm.dcc_path(ret2, p, WINDOW)[t0 + 1], rtol=1e-6, atol=0)


def test_ewma_decay_zero_is_persistence(ctx, done):
    cov = ctx.cov
    e = bm.ewma_paths(cov, [0.0, 0.5])
    assert np.array_equal(e[0, 1:], cov[:-1])
    assert np.array_equal(e[0, 1:], done["persistence"][0][1:])
    assert np.allclose(e[1, 3], 0.5 * cov[2] + 0.25 * cov[1] + 0.25 * cov[0], rtol=1e-13)


def test_seasonal_persistence_and_fixed_ewma(ctx, done):
    p = ctx.per_day
    assert np.array_equal(done["seasonal_persistence"][0][p:], ctx.cov[:-p])
    one = make_ctx(ctx.panel, window=140)
    assert one.per_day == 1
    res = bm.seasonal_persistence(one)["seasonal_persistence"][0]
    assert np.array_equal(res[1:], bm.persistence(one)["persistence"][0][1:])
    assert np.isclose(done["ewma_fixed"][1]["decay"] ** p, 0.94)


def test_slot_factors(ctx):
    cov, slot = ctx.cov, ctx.series.slot
    idx = ctx.folds[0].train
    d = bm.slot_factors(cov, slot, idx, ctx.per_day)
    assert d.shape == (4, 4) and np.allclose((d ** 2).mean(0), 1.0)
    assert (d[0] > d[1]).all() and (d[1] > d[3]).all()  # the simulated pattern decays through the session
    c = bm.scale(cov, 1.0 / d[slot])
    diag = np.einsum("tii->ti", c[idx])
    per_slot = np.stack([diag[slot[idx] == k].mean(0) for k in range(4)])
    assert np.allclose(per_slot / per_slot.mean(0), 1.0)  # the deseasonalised training matrices have no pattern
    assert np.allclose(bm.scale(c, d[slot]), cov, rtol=1e-12)


def test_slot_matrices(ctx):
    cov, slot = ctx.cov, ctx.series.slot
    idx = ctx.folds[0].train
    a, b = bm.slot_matrices(cov, slot, idx, ctx.per_day)
    assert a.shape == (4, 4, 4) and np.allclose(a @ b, np.eye(4), atol=1e-10)
    remove, restore = bm.slot_transform(cov, slot, idx, ctx.per_day, "matrix")
    c = remove(cov, slot)
    means = np.stack([c[idx][slot[idx] == k].mean(0) for k in range(4)])
    target = np.stack([cov[idx][slot[idx] == k].mean(0) for k in range(4)]).mean(0)
    assert np.allclose(means, target, rtol=1e-9)  # every slot has the same mean matrix after the map
    assert np.allclose(restore(c, slot), cov, rtol=1e-9) and np.linalg.eigvalsh(c)[:, 0].min() > 0
    one_a, one_b = bm.slot_matrices(cov, np.zeros_like(slot), idx, 1)
    assert np.array_equal(one_a[0], np.eye(4)) and np.array_equal(one_b[0], np.eye(4))
    rd, sd = bm.slot_transform(cov, slot, idx, ctx.per_day, "diag")
    d = bm.slot_factors(cov, slot, idx, ctx.per_day)
    assert np.array_equal(rd(cov, slot), bm.scale(cov, 1.0 / d[slot])) and np.allclose(sd(rd(cov, slot), slot), cov, rtol=1e-12)


def test_ewma_slot_beats_ewma_when_there_is_a_pattern(ctx, done):
    idx = ev.test_index(ctx.folds)
    q = {m: ev.loss_qlike(done[m][0][idx], ctx.cov[idx]).mean() for m in ("ewma", "ewma_slot", "ewma_slotm", "persistence")}
    assert q["ewma_slot"] < q["ewma"] < q["persistence"] and q["ewma_slotm"] < q["ewma"]


def test_har_features_and_coefficients(ctx, done):
    cov = ctx.cov
    lags = bm.har_lags(ctx.per_day)
    assert lags == [1, 4, 20, 88] and bm.har_lags(1) == [1, 5, 22]
    x = bm.har_features(cov, lags)
    for k, lag in enumerate(lags):
        assert np.isnan(x[k, lag - 1]).all()
        for t in (lag, 120, len(cov) - 1):
            assert np.allclose(x[k, t], cov[t - lag:t].mean(0), rtol=1e-10)
    for name in ("har", "har_q", "har_slot", "har_slot_q", "har_slotm_q"):
        for fold_meta in done[name][1]["per_fold"]:
            coef = np.array(list(fold_meta["coef"].values()))
            assert (coef >= 0).all() and coef.sum() > 0.3, name
    # the regression recovers known coefficients
    rng = np.random.default_rng(0)
    z = np.stack([cov[100:200], cov[50:150], cov[0:100]])
    y = 0.5 * z[0] + 0.0 * z[1] + 0.3 * z[2] + 1e-3 * cov.mean() * bm.sym(rng.standard_normal((100, 4, 4)))
    nn, ols = bm._har_ls(z, y)
    assert np.allclose(nn, [0.5, 0.0, 0.3], atol=0.01) and (nn >= 0).all()
    assert np.allclose(bm._har_qlike(z, 0.5 * z[0] + 0.3 * z[2], np.array([0.2, 0.2, 0.2])), [0.5, 0.0, 0.3], atol=0.01)
    # a singular trial point (all weights zero) is not fatal, and the result is never worse than the start
    zero = np.zeros_like(z[:1])
    assert np.allclose(bm._har_qlike(np.concatenate([z[:1], zero]), z[0], np.array([0.0, 0.0])), [1.0, 0.0], atol=0.01)


def test_ledoit_wolf_matches_sklearn(ctx):
    from sklearn.covariance import ledoit_wolf
    rng = np.random.default_rng(1)
    x = rng.standard_normal((90, 6)) @ rng.standard_normal((6, 6)) * np.array([1, 2, 0.5, 5, 1, 0.1])
    s, q = bm.lw_stats(x[None])
    est, delta = bm.lw_shrink(s[0], q[0], 90)
    ref, ref_delta = ledoit_wolf(x, assume_centered=True)
    assert np.allclose(est, ref, rtol=1e-10) and np.isclose(delta, ref_delta, rtol=1e-10)
    sd = np.sqrt((x ** 2).mean(0))
    est_c, delta_c = bm.lw_shrink(s[0], q[0], 90, corr=True)
    ref_c, ref_delta_c = ledoit_wolf(x / sd, assume_centered=True)
    assert np.allclose(est_c, ref_c * np.outer(sd, sd), rtol=1e-10) and np.isclose(delta_c, ref_delta_c, rtol=1e-10)
    # the path: the forecast of window t with K windows is sklearn's estimate on the returns of windows t-K..t-1
    series = ctx.series
    r = bm.window_returns(ctx.panel, series)
    grid = [1, 3, 8]
    paths, _ = bm.lw_paths(ctx, grid, corr=False)
    for g, k in enumerate(grid):
        for t in (1, 2, 9, 200):
            lo = max(0, t - k)
            ref, _ = ledoit_wolf(r[lo:t].reshape(-1, 4), assume_centered=True)
            assert np.allclose(paths[g, t], series.window * ref, rtol=1e-8), (k, t)
    assert np.isnan(paths[:, 0]).all()
    # an asset that does not move: the correlation variant is undefined, the identity-target one is not
    x0 = x.copy(); x0[:, 2] = 0.0
    s0, q0 = bm.lw_stats(x0[None])
    assert np.isnan(bm.lw_shrink(s0[0], q0[0], 90, corr=True)[0]).all()
    assert np.linalg.eigvalsh(bm.lw_shrink(s0[0], q0[0], 90)[0])[0] > 0


def test_shrunk_series_gets_shrunk_forecasts(panel):
    c = make_ctx(panel, shrink=0.05)
    paths, _ = bm.lw_paths(c, [8], corr=True)
    raw, _ = bm.lw_paths(make_ctx(panel), [8], corr=True)
    i, j = np.triu_indices(4, 1)
    assert np.allclose(paths[0, 5:, i, j], 0.95 * raw[0, 5:, i, j]) and np.allclose(paths[0, 5:, 0, 0], raw[0, 5:, 0, 0])


def test_realized_bekk_nests_ewma(done):
    for name in ("realized_bekk", "realized_bekk_slot"):
        for fold_meta in done[name][1]["per_fold"]:
            assert 0.0 <= fold_meta["weight_long_run"] <= 1.0 and fold_meta["a"] >= 0


def test_combo_is_the_average(ctx, done):
    idx = ev.test_index(ctx.folds)
    avg = np.mean([done[m][0][idx] for m in bm.COMBO], 0)
    assert np.allclose(done["combo_all"][0][idx], avg, rtol=1e-12)


# ---------------------------------------------------------------- GARCH and DCC

def simulate_garch(t_n, omega, alpha, beta, seed):
    z, _ = dcc.simulate_dcc(t_n, np.eye(1), 0.0, 0.0, omega, alpha, beta, seed=seed)
    return z[:, 0]


def test_garch_filter_and_fit():
    z = simulate_garch(30000, 0.05, 0.08, 0.87, seed=3)
    h = dcc.garch_filter(z, 0.05, 0.08, 0.87, 1.0)
    assert len(h) == len(z) + 1 and h[0] == 1.0
    for t in (0, 7, 2000):
        assert np.isclose(h[t + 1], 0.05 + 0.08 * z[t] ** 2 + 0.87 * h[t])
    assert np.isclose(dcc.garch_nll(z, 0.05, 0.08, 0.87, 1.0), 0.5 * np.mean(np.log(h[:-1]) + z ** 2 / h[:-1]))
    own = dcc.fit_garch(z)
    assert abs(own["alpha"] - 0.08) < 0.015 and abs(own["beta"] - 0.87) < 0.03 and abs(own["omega"] - 0.05) < 0.02
    from arch import arch_model
    ref = arch_model(z, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off", show_warning=False).params
    assert abs(own["alpha"] - ref["alpha[1]"]) < 0.01 and abs(own["beta"] - ref["beta[1]"]) < 0.015
    both = dcc.fit_garch(z, use_arch=True)
    assert both["nll"] <= own["nll"] + 1e-12


def brute_dcc(eps, a, b, qbar):
    """Plain numpy version of the recursion: R[t] for t = 0..T and both likelihoods."""
    t_n, n = eps.shape
    q = qbar.copy()
    rs, full, comp = [], 0.0, 0.0
    for t in range(t_n + 1):
        d = 1 / np.sqrt(np.diag(q))
        r = q * np.outer(d, d)
        rs.append(r)
        if t == t_n:
            break
        e = eps[t]
        full += 0.5 * (np.linalg.slogdet(r)[1] + e @ np.linalg.solve(r, e) - e @ e)
        for i in range(n):
            for j in range(i + 1, n):
                r2 = r[np.ix_([i, j], [i, j])]
                e2 = e[[i, j]]
                comp += 0.5 * (np.linalg.slogdet(r2)[1] + e2 @ np.linalg.solve(r2, e2) - e2 @ e2)
        q = (1 - a - b) * qbar + a * np.outer(e, e) + b * q
    return np.array(rs), full / t_n, comp / (t_n * n * (n - 1) / 2)


def test_dcc_recursion_and_likelihoods_match_numpy():
    rng = np.random.default_rng(4)
    eps = rng.standard_normal((300, 5)) @ np.linalg.cholesky(0.4 * np.ones((5, 5)) + 0.6 * np.eye(5)).T
    qbar = dcc.corr_target(eps)
    assert np.allclose(np.diag(qbar), 1.0)
    rs, full, comp = brute_dcc(eps, 0.05, 0.9, qbar)
    assert np.isclose(dcc.dcc_nll(eps, 0.05, 0.9, qbar), full, rtol=1e-10)
    assert np.isclose(dcc.dcc_cl_nll(eps, 0.05, 0.9, qbar), comp, rtol=1e-10)
    idx = np.array([0, 1, 17, 299, 300])
    assert np.allclose(dcc.dcc_filter(eps, 0.05, 0.9, qbar, idx), rs[idx], rtol=1e-12)


def test_dcc_parameter_recovery():
    """Simulated DCC-GARCH: the estimates of (a, b) are centred on the truth within sampling error, for the
    full and the composite likelihood, from the true residuals and from the two-step procedure."""
    n, t_n, a, b, reps = 4, 12000, 0.04, 0.93, 6
    rng = np.random.default_rng(11)
    m = rng.standard_normal((n, n))
    qbar = m @ m.T + n * np.eye(n)
    d = 1 / np.sqrt(np.diag(qbar))
    qbar = qbar * np.outer(d, d)
    est = {("full", "true"): [], ("composite", "true"): [], ("full", "two-step"): []}
    garch_err = []
    for seed in range(reps):
        z, eps = dcc.simulate_dcc(t_n, qbar, a, b, 0.05, 0.07, 0.88, seed=seed)
        for method in ("full", "composite"):
            fit = dcc.fit_dcc(eps, method)
            assert fit["nll"] < fit["nll_ccc"]
            est[(method, "true")].append((fit["a"], fit["b"]))
        garch = [dcc.fit_garch(np.ascontiguousarray(z[:, i])) for i in range(n)]
        garch_err.append([g["alpha"] - 0.07 for g in garch])
        h = np.stack([dcc.garch_filter(np.ascontiguousarray(z[:, i]), g["omega"], g["alpha"], g["beta"], g["h0"])[:-1]
                      for i, g in enumerate(garch)], 1)
        fit = dcc.fit_dcc(z / np.sqrt(h), "full")
        est[("full", "two-step")].append((fit["a"], fit["b"]))
    assert np.abs(np.mean(garch_err)) < 0.005
    for key, v in est.items():
        v = np.array(v)
        mean, se = v.mean(0), v.std(0, ddof=1) / np.sqrt(reps)
        assert abs(mean[0] - a) < 3 * se[0] + 0.002, (key, mean, se)
        assert abs(mean[1] - b) < 3 * se[1] + 0.004, (key, mean, se)
        assert np.abs(v[:, 0] - a).max() < 0.012 and np.abs(v[:, 1] - b).max() < 0.03, (key, v)
    # the target is recovered too
    assert np.abs(dcc.corr_target(eps) - qbar).max() < 0.06


def test_dcc_forecast_scale_and_structure():
    """Constant covariance, no pattern: the forecast of a window is close to window * Sigma, for every
    return horizon; with the daily component as well."""
    rng = np.random.default_rng(8)
    n, days, minutes, window = 3, 80, 140, 70
    sigma = np.array([[1.0, 0.5, 0.2], [0.5, 2.0, -0.3], [0.2, -0.3, 0.5]]) * 1e-8
    ret = rng.standard_normal((days, minutes, n)) @ np.linalg.cholesky(sigma).T
    for k, mc in ((1, False), (5, False), (70, False), (5, True)):
        p = bm.dcc_fit(ret, k, mc, d_end=60)
        f = bm.dcc_path(ret, p, window)
        assert f.shape == (days * 2, n, n)
        assert np.linalg.eigvalsh(f)[:, 0].min() > 0
        rel = np.linalg.norm(f[120:].mean(0) - window * sigma) / np.linalg.norm(window * sigma)
        assert rel < (0.12 if k < 70 else 0.3), (k, mc, rel)


def test_dcc_cache(tmp_path, panel):
    ret = panel.ret
    p1 = bm._dcc_fit_cached(ret, panel.roots, 5, False, 30, "composite", tmp_path)
    assert len(list(tmp_path.glob("dcc_*.json"))) == 1
    p2 = bm._dcc_fit_cached(ret, panel.roots, 5, False, 30, "composite", tmp_path)
    assert p1["a"] == p2["a"] and np.allclose(p1["qbar"], p2["qbar"])
    ret2 = ret.copy(); ret2[3, 7] *= 2
    bm._dcc_fit_cached(ret2, panel.roots, 5, False, 30, "composite", tmp_path)  # other data: a new key
    bm._dcc_fit_cached(ret, panel.roots, 5, False, 31, "composite", tmp_path)
    assert len(list(tmp_path.glob("dcc_*.json"))) == 3


# ---------------------------------------------------------------- the scorer (experiments/f9_score.py)

from experiments import f9_score as sc  # noqa: E402


def spd_stack(rng, t_n, n):
    a = rng.standard_normal((t_n, n, n))
    return a @ a.transpose(0, 2, 1) + 0.5 * np.eye(n)


def test_scorer_checks_forecasts(tmp_path):
    rng = np.random.default_rng(0)
    cov = spd_stack(rng, 40, 3)
    idx = np.arange(20, 40)
    good = np.full_like(cov, np.nan)
    good[idx] = spd_stack(rng, 20, 3)
    ft, why = sc.check_forecast(good, cov, idx)
    assert why == "ok" and np.array_equal(ft, good[idx])  # NaN outside the test indices is allowed
    bad = {"missing": good.copy(), "not_pd": good.copy(), "asym": good.copy(), "inf": good.copy()}
    bad["missing"][25] = np.nan
    bad["not_pd"][30] = -good[30]
    bad["asym"][22, 0, 1] += 0.1
    bad["inf"][39, 1, 1] = np.inf
    for name, f in bad.items():
        ft, why = sc.check_forecast(f, cov, idx)
        assert ft is None and why != "ok", name
    assert sc.check_forecast(good[:-1], cov, idx)[0] is None
    assert sc.check_forecast(good[:, :2, :2], cov, idx)[0] is None
    # a folder with good, bad and unreadable files: the bad ones are reported and skipped
    np.savez_compressed(tmp_path / "a_good.npz", F=good)
    np.savez_compressed(tmp_path / "b_not_pd.npz", F=bad["not_pd"])
    np.savez_compressed(tmp_path / "c_wrong_key.npz", G=good)
    (tmp_path / "d_garbage.npz").write_bytes(b"this is not an archive")
    (tmp_path / "a_good.json").write_text('{"description": "a test model"}')
    ok, report = sc.load_forecasts(tmp_path, cov, idx)
    assert list(ok) == ["a_good"] and len(report) == 4
    by = {r["model"]: r for r in report}
    assert by["a_good"]["scored"] and by["a_good"]["description"] == "a test model"
    assert "positive definite" in by["b_not_pd"]["reason"] and "cannot read" in by["c_wrong_key"]["reason"]
    assert "cannot read" in by["d_garbage"]["reason"] and not by["d_garbage"]["scored"]


def test_model_confidence_set():
    """Two equally good models and clearly worse ones: the set keeps the best two and drops the worst;
    identical columns share a result."""
    rng = np.random.default_rng(1)
    t_n = 600
    common = rng.standard_normal(t_n)
    shift = np.array([0.0, 0.0, 0.08, 0.5, 1.0])
    losses = 1.0 + 0.5 * common[:, None] + 0.7 * rng.standard_normal((t_n, 5)) + shift
    losses = np.column_stack([losses, losses[:, 0]])  # a duplicate of the first model
    names = ["best_a", "best_b", "close", "worse", "worst", "copy_of_a"]
    res = sc.model_confidence_set(losses, names, size=0.10, block=10, reps=500, seed=0)
    assert res["best_a"]["in"] and res["best_b"]["in"] and res["copy_of_a"]["in"]
    assert not res["worse"]["in"] and not res["worst"]["in"]
    assert res["copy_of_a"]["p"] == res["best_a"]["p"]
    assert res["worst"]["p"] <= res["worse"]["p"] <= max(res["best_a"]["p"], res["best_b"]["p"])
    # coverage: with equal expected losses the true best set is rarely rejected
    kept = 0
    for seed in range(40):
        r = np.random.default_rng(100 + seed)
        x = r.standard_normal((300, 4)) ** 2
        out = sc.model_confidence_set(x, list("abcd"), size=0.10, block=5, reps=300, seed=seed)
        kept += all(v["in"] for v in out.values())
    assert kept >= 31  # nominal 90% of 40 = 36; allow sampling error


def test_proxy_noise_closed_forms():
    rng = np.random.default_rng(2)
    n, m = 6, 35
    a = rng.standard_normal((n, n))
    sigma = (a @ a.T + n * np.eye(n)) * 1e-8
    truth, prox = sc.simulate_proxies(sigma, m, 0.0, 6000, rng)
    assert np.allclose(prox.mean(0), truth, rtol=0.05, atol=0.02 * np.abs(truth).max())
    s = sc.scalar_family(truth, prox)
    cs = np.array([0.7, 1.0, 1.2])
    fam = sc.family_losses(s, cs)
    for j, c in enumerate(cs):  # the sufficient statistics reproduce the losses of the shared module
        for k, fn in ev.LOSSES.items():
            assert np.allclose(fam[k][:50, j], fn(c * truth, prox[:50]), rtol=1e-8), (k, c)
    opt = sc.family_optimum(s)
    theory = sc.wishart_scale(n, m)
    assert 0.85 < theory < 0.93
    assert abs(opt["frobenius"][0] - 1.0) < 4 * opt["frobenius"][1] and abs(opt["qlike"][0] - 1.0) < 4 * opt["qlike"][1]
    for k in ("airm", "logeuclid"):  # the geodesic losses are minimised below the truth, at the Wishart value
        assert abs(opt[k][0] - theory) < 4 * opt[k][1] and opt[k][0] + 10 * opt[k][1] < 1.0, k
        grid = np.linspace(0.6, 1.4, 81)
        assert abs(grid[np.argmin(sc.family_losses(s, grid)[k].mean(0))] - opt[k][0]) < 0.011
    # heavier tails with the same covariance: still unbiased, and the geodesic optimum moves further from the truth
    truth_t, prox_t = sc.simulate_proxies(sigma, m, 0.0, 6000, rng, "student_t5")
    assert np.allclose(prox_t.mean(0), truth_t, rtol=0.1, atol=0.05 * np.abs(truth).max())
    assert sc.family_optimum(sc.scalar_family(truth_t, prox_t))["airm"][0] < opt["airm"][0]
    # bootstrap of given returns: unbiased for the window's realized matrix, and the same downward optimum
    r = rng.standard_normal((400, m, n)) * 1e-4
    cov = np.einsum("tmi,tmj->tij", r, r)
    many = np.mean([sc.bootstrap_proxies(r[:3], 0.0, rng) for _ in range(3000)], 0)
    assert np.allclose(many, cov[:3], rtol=0.1, atol=0.03 * np.abs(cov[:3]).max())
    sb = sc.scalar_family(cov, sc.bootstrap_proxies(r, 0.0, rng))
    ob = sc.family_optimum(sb)
    assert ob["airm"][0] < 0.95 and abs(ob["qlike"][0] - 1.0) < 5 * ob["qlike"][1] + 0.01
    fl = sc.bootstrap_floor(r, cov, 0.0)
    assert fl["qlike"] > 0 and fl["airm"] > fl["qlike"] and fl["dropped_singular"] == 0
    # shrinkage is applied to both the proxy and the truth
    truth_s, prox_s = sc.simulate_proxies(sigma, m, 0.05, 10, rng)
    assert np.isclose(truth_s[0, 1], 0.95 * truth[0, 1]) and np.isclose(truth_s[0, 0], truth[0, 0])


def test_forward_target():
    from spdcov.data import CovSeries
    cov = np.arange(40, dtype=float)[:, None, None] * np.ones((1, 2, 2))
    day, slot = np.repeat(np.arange(20), 2), np.tile(np.arange(2), 20)
    series = CovSeries(cov, day, slot, np.arange(20).astype("datetime64[D]"), ["a", "b"], 70, 1, 0.0)
    idx = np.arange(20, 40)
    ok, tgt = sc.forward_target(series, idx, days=3)
    assert ok.sum() == 16 and np.allclose(tgt[0], (20 + 22 + 24) / 3) and np.allclose(tgt[-1], (35 + 37 + 39) / 3)
    # a day that lacks a window: found by day and slot, not by position
    keep = np.arange(40) != 25  # day 12, slot 1
    s2 = CovSeries(cov[keep], day[keep], slot[keep], series.dates, ["a", "b"], 70, 1, 0.0)
    idx2 = np.arange(20, 39)
    ok2, tgt2 = sc.forward_target(s2, idx2, days=3)
    v = cov[keep][idx2][:, 0, 0]
    assert not ok2[v == 21].any() and not ok2[v == 23].any() and ok2[v == 27].all() and ok2.sum() == 13
    assert np.allclose(tgt2[0], (20 + 22 + 24) / 3) and np.allclose(tgt2[list(v[ok2]).index(27)], (27 + 29 + 31) / 3)


def test_unshrunk_and_groups():
    from spdcov.data import CovSeries
    from spdcov.rcov import shrink_to_diagonal
    raw = spd_stack(np.random.default_rng(3), 6, 4)
    s = CovSeries(shrink_to_diagonal(raw, 0.05), np.arange(6), np.zeros(6, int), np.arange(6).astype("datetime64[D]"), list("abcd"), 280, 1, 0.05)
    assert np.allclose(sc.unshrunk(s), raw, rtol=1e-12)
    s0 = CovSeries(raw, s.day, s.slot, s.dates, s.roots, 280, 1, 0.0)
    assert sc.unshrunk(s0) is raw
    assert [sc.group_of(c) for c in ("w70", "v2_w70", "tick_w15", "hold_six35", "hold_tick_w15")] == ["development", "v2", "tick", "hold", "hold"]
    assert sc.is_tick("tick_w15") and sc.is_tick("hold_tick_six15") and not sc.is_tick("v2_daily")


@pytest.mark.skipif(not PANEL.exists(), reason="the market panel is only on the compute instance")
def test_scorer_end_to_end(tmp_path):
    """A folder with persistence, an EWMA, a perfect-foresight file and two broken files: the scorer runs,
    skips the broken ones, ranks the cheat first and flags it as below the noise floor."""
    import pandas as pd
    full = load_panel()
    series = standard_series("six35", full)
    cov = series.cov
    f = np.full_like(cov, np.nan); f[1:] = cov[:-1]
    np.savez_compressed(tmp_path / "persistence.npz", F=f)
    np.savez_compressed(tmp_path / "ewma.npz", F=bm.ewma_paths(cov, [0.9])[0])
    np.savez_compressed(tmp_path / "zz_cheat.npz", F=0.9 * cov + 0.1 * np.roll(cov, 1, 0))  # mostly the target itself
    np.savez_compressed(tmp_path / "broken_shape.npz", F=cov[:100])
    g = f.copy(); g[-1] = -g[-1]
    np.savez_compressed(tmp_path / "broken_not_pd.npz", F=g)
    out = tmp_path / "out"
    summary = sc.score_config("six35", full, folder=tmp_path, out=out, mcs_reps=200, n_boot=200, log=lambda s: None)
    assert summary["n_models"] == 3 and len(summary["skipped_files"]) == 2
    for name in ("scores.csv", "scores.md", "dm.csv", "per_fold.csv", "per_fold.md", "files.csv", "summary.json", "cumulative_vs_ewma.png"):
        assert (out / name).exists(), name
    t = pd.read_csv(out / "scores.csv", index_col=0)
    assert t.index[0] == "zz_cheat" and bool(t.loc["zz_cheat", "below_gaussian_noise_floor"])
    assert not t.loc["ewma", "below_gaussian_noise_floor"] and t.loc["ewma", "qlike_vs_persistence"] < 1
    assert np.isclose(t.loc["persistence", "qlike_vs_persistence"], 1.0) and t.loc["zz_cheat", "mcs_p_qlike"] > 0.1
    dm = pd.read_csv(out / "dm.csv")
    row = dm[(dm.model == "ewma") & (dm.reference == "persistence") & (dm.loss == "qlike")].iloc[0]
    assert row.dm_stat < -3 and row.boot_ci95_hi < 0
    assert np.isclose(t.loc["ewma", "gmv_vol_ann"], np.sqrt(t.loc["ewma", "gmv_var"] * 8 * 252))
    # a folder without the reference models, and an empty folder: still not fatal
    alone = tmp_path / "alone"
    alone.mkdir()
    np.savez_compressed(alone / "only_model.npz", F=bm.ewma_paths(cov, [0.8])[0])
    summary = sc.score_config("six35", full, folder=alone, out=alone / "out", mcs_reps=100, n_boot=100, log=lambda s: None)
    t = pd.read_csv(alone / "out" / "scores.csv", index_col=0)
    assert summary["n_models"] == 1 and np.isnan(t.loc["only_model", "qlike_vs_ewma"]) and t.loc["only_model", "qlike"] > 0
    empty = tmp_path / "empty"
    empty.mkdir()
    assert sc.score_config("six35", full, folder=empty, out=empty / "out", log=lambda s: None)["n_models"] == 0


def test_scorer_on_a_tick_like_series(tmp_path):
    """A series that is not built from bars and has a label: no panel is needed, the noise floors are left out,
    and the frozen list's `base_ewma` / `base_persistence` serve as the reference models."""
    import pandas as pd
    from spdcov.data import CovSeries
    rng = np.random.default_rng(4)
    days, k, n = 250, 3, 4
    base = spd_stack(rng, 1, n)[0]
    lvl = np.exp(np.cumsum(0.1 * rng.standard_normal(days * k)))
    w = rng.standard_normal((days * k, 30, n)) @ np.linalg.cholesky(base).T
    cov = np.einsum("tmi,tmj->tij", w, w) / 30 * lvl[:, None, None]
    series = CovSeries(cov, np.repeat(np.arange(days), k), np.tile(np.arange(k), days), np.arange(days).astype("datetime64[D]"),
                       list("abcd"), 15, 0.25, 0.0, label="tick_test")
    f = np.full_like(cov, np.nan); f[1:] = cov[:-1]
    np.savez_compressed(tmp_path / "base_persistence.npz", F=f)
    np.savez_compressed(tmp_path / "base_ewma.npz", F=bm.ewma_paths(cov, [0.9])[0])
    np.savez_compressed(tmp_path / "base_other.npz", F=bm.ewma_paths(cov, [0.7])[0])
    out = tmp_path / "out"
    summary = sc.score_config("tick_test", folder=tmp_path, out=out, mcs_reps=100, n_boot=100, log=lambda s: None, series=series)
    assert summary["n_models"] == 3 and summary["tick_based"] and summary["gaussian_noise_floor"] == {} and summary["bootstrap_noise_floor"] == {}
    assert summary["reference_models"] == {"ewma": "base_ewma", "persistence": "base_persistence"}
    t = pd.read_csv(out / "scores.csv", index_col=0)
    assert np.isclose(t.loc["base_ewma", "qlike_vs_ewma"], 1.0) and t.loc["base_ewma", "qlike_vs_persistence"] < 1
    assert not t.below_gaussian_noise_floor.any() and t.n_fwd5.iloc[0] == 50 * k - 4 * k
    assert "noise floors" in (out / "scores.md").read_text() and (out / "cumulative_vs_ewma.png").exists()
    dm = pd.read_csv(out / "dm.csv")
    assert set(dm.reference) == {"ewma", "persistence"} and len(dm[(dm.model == "base_ewma") & (dm.reference == "ewma")]) == 0
