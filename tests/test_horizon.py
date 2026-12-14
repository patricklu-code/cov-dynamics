"""Tests of spdcov.horizon (amendment A11): targets, loss parts, causal smoothers, no lookahead, recovery of a known
reversion on synthetic data, and the scorer's refusal to overwrite."""
import numpy as np
import pytest

from spdcov import airm
from spdcov import horizon as hz
from spdcov.evaluate import Fold


def synthetic(t_n=300, n=4, rho=0.9, m=80, seed=0, sd=0.25):
    """S_t = Wishart(Sigma_t, m) / m with log Sigma_t a symmetric-matrix AR(1) around a fixed mean."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, n))
    base = airm.logm(base @ base.T / n + np.eye(n))
    lt = np.zeros((n, n))
    cov, sig = np.empty((t_n, n, n)), np.empty((t_n, n, n))
    for t in range(t_n):
        e = rng.normal(size=(n, n)) * sd
        lt = rho * lt + np.sqrt(1 - rho ** 2) * 0.5 * (e + e.T)
        sig[t] = airm.expm(base + lt)
        x = rng.multivariate_normal(np.zeros(n), sig[t], size=m)
        cov[t] = x.T @ x / m
    return cov, sig


def folds_of(t_n, first=200, step=20):
    return [Fold(np.arange(d), np.arange(d, min(d + step, t_n))) for d in range(first, t_n, step)]


def test_targets_and_origins():
    cov, _ = synthetic(60)
    for h in (1, 5, 20):
        y = hz.targets(cov, h)
        assert np.allclose(y[7], cov[8:8 + h].mean(0))
        assert np.isfinite(y[60 - h - 1]).all() and np.isnan(y[60 - h]).all()
    folds = folds_of(300)
    fo = hz.fold_origins(folds, 300, 20)
    assert fo[0]["train"][-1] + 20 == 199                      # the last training target ends on the last training day
    assert fo[0]["fit"][-1] + 20 <= fo[0]["val"][0]
    assert len(fo[-1]["test"]) == 0 and fo[-2]["test"].max() + 20 == 299    # the last block has no 20-day target
    assert len(hz.test_origins(folds, 300, 20)) == 300 - 20 - 200


def test_loss_parts_definitions():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 5, 6, 6))
    f, y = a @ hz._t(a) + np.eye(6), b @ hz._t(b) + np.eye(6)
    lp = hz.loss_parts(f, y)
    df, dy = np.sqrt(np.einsum("tii->ti", f)), np.sqrt(np.einsum("tii->ti", y))
    f_corr_only = hz.corr_of(f) * dy[:, :, None] * dy[:, None, :]      # variances of the target
    f_var_only = hz.corr_of(y) * df[:, :, None] * df[:, None, :]       # correlations of the target
    assert np.allclose(lp["corr"], hz.stein(f_corr_only, y))
    assert np.allclose(lp["var"], hz.stein(f_var_only, y))
    s = np.exp(rng.normal(size=(5, 6)))
    f2 = f * s[:, :, None] * s[:, None, :]                             # other variances, the same correlations
    assert np.allclose(hz.loss_parts(f2, y)["corr"], lp["corr"])
    f3 = hz.corr_of(a @ hz._t(a) + 3 * np.eye(6)) * df[:, :, None] * df[:, None, :]   # other correlations, same variances
    assert np.allclose(hz.loss_parts(f3, y)["var"], lp["var"])
    assert np.allclose(hz.loss_parts(y, y)["stein"], 0) and np.allclose(hz.loss_parts(y, y)["var"], 0)
    assert (lp["corr"] > 0).all() and (lp["var"] > 0).all() and (lp["qvar"] > 0).all()


def test_smoothers():
    cov, _ = synthetic(40)
    e = hz.ewm_paths(cov, (3.0,))[0]
    w = 0.5 ** (np.arange(11)[::-1] / 3.0)
    assert np.allclose(e[10], np.einsum("t,tij->ij", w / w.sum(), cov[:11]))
    tm = hz.trailing_means(cov, (1, 5))
    assert np.allclose(tm[0, 9], cov[9]) and np.allclose(tm[1, 9], cov[5:10].mean(0)) and np.isnan(tm[1, 3]).all()
    fr = hz.frechet_ewm_paths(cov, (3.0,), wmin=1e-12)[0]
    assert airm.dist(fr[10], airm.frechet_mean(cov[:11], w)) < 1e-6
    cov2 = cov.copy()
    cov2[21:] = cov[21:][::-1]
    assert np.array_equal(hz.frechet_ewm_paths(cov2, (3.0,))[0][:21], hz.frechet_ewm_paths(cov, (3.0,))[0][:21])


def test_var_har_recovers_coefficients():
    rng = np.random.default_rng(2)
    phi = np.concatenate([np.ones((4000, 1)), np.exp(rng.normal(size=(4000, 2)))], 1)
    b = np.array([0.3, 0.5, 0.2])
    y = (phi @ b) * rng.chisquare(50, 4000) / 50
    assert np.allclose(hz.fit_var_har(phi, y), b, atol=0.03)


@pytest.mark.parametrize("h", [1, 5])
def test_no_lookahead(h):
    """Forecasts at the origins up to a cut are bit-identical when every later matrix is replaced; the cut is the
    first test day of a fold, so the fold's fitted parameters cannot depend on its own test block either."""
    cov, _ = synthetic(300, seed=3)
    folds = folds_of(300)
    cut = 240
    other = cov.copy()
    other[cut + 1:] = synthetic(300, seed=4)[0][cut + 1:] * 3.0
    hls = (2.0, 8.0, 32.0)
    c1, c2 = hz.Ctx(cov, (h,), hls), hz.Ctx(other, (h,), hls)
    idx = hz.test_origins(folds, 300, h)
    keep = idx[idx <= cut]
    assert len(keep) > 20
    for name in hz.ALL:
        f1, f2 = hz.run_model(c1, folds, name, h)[0], hz.run_model(c2, folds, name, h)[0]
        hz.check_forecast(f1, idx, name)
        assert np.array_equal(f1[keep], f2[keep]), name
        assert not np.allclose(f1[idx[idx > cut + 5]], f2[idx[idx > cut + 5]]), name
        assert np.isnan(f1[np.setdiff1d(np.arange(300), idx)]).all(), name


def test_reversion_is_found_on_a_stationary_series():
    """True covariance = a fast stationary AR(1) in logs: at 20 days the fitted weight on the current smoothed
    value is well below one and reversion beats the plain EWMA; the long-run mean is close to optimal."""
    cov, _ = synthetic(420, rho=0.8, seed=5, m=200, sd=0.5)
    folds = folds_of(420)
    ctx = hz.Ctx(cov, (20,), (2.0, 5.0, 13.0, 32.0))
    idx = hz.test_origins(folds, 420, 20)
    loss = {}
    for name in ("ewma", "rev_ar", "rev_le", "rev_geo", "fa_revm", "fa", "lrm"):
        f, meta = hz.run_model(ctx, folds, name, 20)
        loss[name] = hz.stein(f[idx], ctx.Y[20][idx]).mean()
        if "rev" in name:
            ws = [p["w"] for p in meta["per_fold"] if "w" in p]
            assert np.mean(ws) < 0.6, (name, ws)
    assert loss["rev_ar"] < loss["ewma"] and loss["rev_geo"] < loss["ewma"] and loss["rev_le"] < loss["ewma"]
    assert loss["fa_revm"] < loss["fa"]


def test_no_reversion_on_a_random_walk():
    cov, _ = synthetic(420, rho=0.9999, seed=6, m=200, sd=6.0)
    folds = folds_of(420)
    ctx = hz.Ctx(cov, (5,), (2.0, 5.0, 13.0))
    f, meta = hz.run_model(ctx, folds, "rev_geo", 5)
    assert np.mean([p["w"] for p in meta["per_fold"]]) > 0.85


def test_compare_and_fold_rel():
    rng = np.random.default_rng(7)
    a, b = 1 + rng.random(100), 1.2 + rng.random(100)
    folds = folds_of(300)
    idx = np.arange(200, 300)
    pos = hz.fold_positions(folds, idx)
    c = hz.compare(a, b, 20, hz.boot_index(100, hz.block_of(20), 200), pos)
    assert c["n_nonoverlap"] == 5 and c["rel"] < 0 and c["lo"] <= c["rel"] <= c["hi"] and c["wins"] == 5
    assert hz.block_of(20) == 40 and hz.block_of(1) == 10
    fr = hz.fold_rel(a, b, pos + [np.array([], int)])
    assert np.isnan(fr[-1]) and np.isclose(np.nanmean(fr), a.mean() / b.mean() - 1)


def test_log_har_recovers_coefficients():
    rng = np.random.default_rng(3)
    t_n, n = 400, 3
    lv = np.zeros((t_n, n))
    for t in range(1, t_n):
        lv[t] = 0.9 * lv[t - 1] + 0.3 * rng.standard_normal(n)
    cov = np.einsum("ti,ij->tij", np.exp(lv), np.eye(n))
    ctx = hz.Ctx(cov, (1,), hls=(2, 8))
    fo = ctx.fold(300)
    rows = np.arange(hz.BURN, 299)
    _, d, info = hz._frame_vars(ctx, fo, 1, rows, rows, "asset", False, True)
    b = np.array(info["var_coef"])
    assert abs(b[1] - 0.9) < 0.1 and abs(b[2]) < 0.15 and abs(b[3]) < 0.15
    assert np.corrcoef(np.log(d).ravel(), lv[rows + 1].ravel())[0, 1] > 0.85


def test_scorer_refuses_to_overwrite(tmp_path):
    from experiments import r3_hor_score as sc
    (tmp_path / "SCORES.md").write_text("x")
    with pytest.raises(SystemExit):
        sc.run(["none"], tmp_path)
