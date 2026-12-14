import numpy as np

from spdcov import evaluate as ev
from spdcov.data import CovSeries, Panel, cov_series
from spdcov.rcov import realized_cov, shrink_to_diagonal, to_corr


def make_panel(days=30, minutes=280, n=5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    sigma = a @ a.T / n * 1e-6
    ret = rng.standard_normal((days, minutes, n)) @ np.linalg.cholesky(sigma).T
    return Panel(ret, np.arange(days).astype("datetime64[D]"), [f"A{i}" for i in range(n)], np.arange(minutes)), sigma


def test_realized_cov_one_minute():
    panel, _ = make_panel()
    c = realized_cov(panel.ret, 70)
    assert c.shape == (30, 4, 5, 5)
    r = panel.ret[3, 70:140]
    assert np.allclose(c[3, 1], r.T @ r)


def test_realized_cov_is_unbiased_at_every_horizon():
    panel, sigma = make_panel(days=4000, minutes=140)
    for step, sub in ((1, True), (5, True), (5, False), (7, True)):
        c = realized_cov(panel.ret, 140, step, subsample=sub).mean((0, 1))
        assert np.allclose(c, 140 * sigma, rtol=0.03, atol=0.03 * 140 * np.abs(sigma).max()), (step, sub)


def test_subsampling_reduces_variance():
    panel, _ = make_panel(days=3000, minutes=140)
    v_sub = realized_cov(panel.ret, 140, 5, subsample=True)[..., 0, 0].var()
    v_one = realized_cov(panel.ret, 140, 5, subsample=False)[..., 0, 0].var()
    assert v_sub < v_one


def test_shrink_and_corr():
    panel, _ = make_panel()
    c = realized_cov(panel.ret, 140)
    s = shrink_to_diagonal(c, 0.3)
    i = np.arange(5)
    assert np.allclose(s[..., i, i], c[..., i, i])
    assert np.allclose(s[..., 0, 1], 0.7 * c[..., 0, 1])
    assert np.allclose(np.diagonal(to_corr(c), axis1=-2, axis2=-1), 1.0)


def test_cov_series_layout_and_spd_check():
    panel, _ = make_panel()
    s = cov_series(panel, 70)
    assert len(s) == 120 and s.per_day == 4
    assert list(s.day[:5]) == [0, 0, 0, 0, 1] and list(s.slot[:5]) == [0, 1, 2, 3, 0]
    assert np.allclose(s.cov[5], realized_cov(panel.ret, 70)[1, 1])
    try:
        cov_series(panel, 4)  # 4 returns for 5 assets: singular
    except ValueError:
        pass
    else:
        raise AssertionError("singular matrices were accepted")
    assert len(cov_series(panel, 4, shrink=0.2)) == 30 * 70


def test_walk_forward_has_no_overlap():
    panel, _ = make_panel(days=100)
    s = cov_series(panel, 140)
    folds = ev.walk_forward(s, first_train_days=40, test_days=20)
    assert len(folds) == 3
    for f in folds:
        assert f.train.max() < f.test.min()
        assert s.day[f.train].max() < s.day[f.test].min()
    idx = ev.test_index(folds)
    assert len(np.unique(idx)) == len(idx) == 60 * 2
    rolling = ev.walk_forward(s, first_train_days=40, test_days=20, max_train_days=30)
    assert all(len(np.unique(s.day[f.train])) == 30 for f in rolling)


def test_losses():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((6, 4, 4)); c = a @ a.transpose(0, 2, 1) + np.eye(4)
    b = rng.standard_normal((6, 4, 4)); f = b @ b.transpose(0, 2, 1) + np.eye(4)
    for name, fn in ev.LOSSES.items():
        assert np.allclose(fn(c, c), 0, atol=1e-9), name
        assert np.all(fn(f, c) > 0), name
    g = rng.standard_normal((4, 4))
    for name in ("qlike", "airm"):  # invariant under a change of basis
        assert np.allclose(ev.LOSSES[name](g @ f @ g.T, g @ c @ g.T), ev.LOSSES[name](f, c)), name
    # Stein loss is minimised in expectation at the true covariance even with a noisy proxy
    sigma = c[0]
    x = rng.standard_normal((20000, 8, 4)) @ np.linalg.cholesky(sigma).T
    proxy = np.einsum("bti,btj->bij", x, x) / 8
    at_truth = ev.loss_qlike(sigma, proxy).mean()
    assert at_truth < ev.loss_qlike(1.2 * sigma, proxy).mean() and at_truth < ev.loss_qlike(0.8 * sigma, proxy).mean()


def test_gmv():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((5, 5)); c = a @ a.T + np.eye(5)
    w = ev.gmv_weights(c)
    assert np.isclose(w.sum(), 1.0)
    v = ev.gmv_realized_variance(c, c)
    for _ in range(50):
        u = w + 0.1 * rng.standard_normal(5); u /= u.sum()
        assert u @ c @ u >= v - 1e-12


def test_diebold_mariano_size_and_power():
    rng = np.random.default_rng(3)
    rej = 0
    for _ in range(400):
        a, b = rng.standard_normal(300) ** 2, rng.standard_normal(300) ** 2
        rej += ev.diebold_mariano(a, b)["p"] < 0.05
    assert 0.02 < rej / 400 < 0.09
    a, b = rng.standard_normal(300) ** 2, 1.5 * rng.standard_normal(300) ** 2
    out = ev.diebold_mariano(a, b)
    assert out["stat"] < 0 and out["p"] < 0.01
    boot = ev.block_bootstrap_mean_diff(a, b, n_boot=500)
    assert boot["ci95"][1] < 0


def test_score_rejects_bad_forecasts():
    panel, _ = make_panel(days=60)
    s = cov_series(panel, 140)
    idx = ev.test_index(ev.walk_forward(s, 40, 10))
    f = np.full_like(s.cov, np.nan)
    f[1:] = s.cov[:-1]
    out = ev.score({"persistence": f, "truth": s.cov}, s, idx, baseline="persistence")
    assert out["mean"]["truth"]["frobenius"] == 0 and out["mean"]["persistence"]["frobenius"] > 0
    assert out["mean"]["truth"]["vs_persistence"]["frobenius"]["stat"] < 0
    try:
        ev.score({"late": np.full_like(s.cov, np.nan)}, s, idx)
    except ValueError:
        pass
    else:
        raise AssertionError("missing forecasts were accepted")
