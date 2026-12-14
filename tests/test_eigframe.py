"""Tests of the frame / variance split (spdcov/eigframe.py), on synthetic data only."""
import numpy as np
import pytest

from spdcov import airm
from spdcov import eigframe as ef
from spdcov.evaluate import Fold


# ------------------------------------------------------------------------------------------ synthetic data

def rand_spd(rng, *shape, n=4, cond=20.0):
    q = np.linalg.qr(rng.standard_normal(shape + (n, n)))[0]
    w = np.exp(rng.uniform(0, np.log(cond), shape + (n,)))
    return (q * w[..., None, :]) @ np.swapaxes(q, -1, -2)


def rand_invertible(rng, n, cond=5.0):
    q1 = np.linalg.qr(rng.standard_normal((n, n)))[0]
    q2 = np.linalg.qr(rng.standard_normal((n, n)))[0]
    return (q1 * np.exp(rng.uniform(-0.5 * np.log(cond), 0.5 * np.log(cond), n))) @ q2.T


def noisy_series(days=130, per_day=2, n=3, m=25, seed=0):
    """Sample covariances of m returns whose true covariance follows a slow random walk in log space, congruent
    with a time-of-day pattern (no frame structure at all). Returns cov, slot, day."""
    rng = np.random.default_rng(seed)
    T = days * per_day
    slot = np.tile(np.arange(per_day), days)
    day = np.repeat(np.arange(days), per_day)
    pattern = rand_spd(rng, per_day, n=n, cond=4.0)
    walk = np.cumsum(0.05 * airm.sym(rng.standard_normal((T, n, n))), 0)
    base = rand_spd(rng, n=n, cond=30.0) * 1e-4
    r = airm.sqrtm(base)
    cov = np.empty((T, n, n))
    for t in range(T):
        p = airm.sqrtm(pattern[slot[t]])
        sigma = p @ r @ airm.expm(walk[t]) @ r @ p
        x = rng.standard_normal((m, n)) @ np.linalg.cholesky(sigma).T
        cov[t] = x.T @ x / m
    return cov, slot, day


def frame_series(kind, days=260, per_day=2, n=4, m=40, seed=0, angle=1.2):
    """Truth Sigma_t = G_t diag(d_t) G_t' times a scalar time-of-day factor, with log d_ti = mu_i + slow + fast
    (two AR(1) per coordinate, independent across coordinates).

    fixed     G_t = G, a fixed invertible matrix that is not orthogonal: the frame is W = G^-T, fixed.
    rotating  G_t = Q0 expm(theta_t K), theta_t growing linearly to `angle` radians: an orthogonal frame that
              turns, with well separated variance levels mu.

    Returns cov (sample covariances of m returns), sigma (truth), slot, day, G (T, n, n)."""
    rng = np.random.default_rng(seed)
    T = days * per_day
    slot = np.tile(np.arange(per_day), days)
    day = np.repeat(np.arange(days), per_day)
    tod = np.exp(rng.uniform(-0.5, 0.5, per_day))
    slow = np.zeros((T, n))
    fast = np.zeros((T, n))
    ps, pf = 0.5 ** (1.0 / (40 * per_day)), 0.5 ** (1.0 / (1.5 * per_day))
    for t in range(1, T):
        slow[t] = ps * slow[t - 1] + 0.6 * np.sqrt(1 - ps ** 2) * rng.standard_normal(n)
        fast[t] = pf * fast[t - 1] + 0.6 * np.sqrt(1 - pf ** 2) * rng.standard_normal(n)
    if kind == "fixed":
        mu = np.zeros(n)
        g = np.broadcast_to(rand_invertible(rng, n, cond=6.0), (T, n, n)).copy()
    elif kind == "rotating":
        mu = 1.6 * np.arange(n)[::-1]
        q0 = np.linalg.qr(rng.standard_normal((n, n)))[0]
        k = rng.standard_normal((n, n))
        k = (k - k.T) / np.linalg.norm(k - k.T) * np.sqrt(2.0)
        lam, u = np.linalg.eig(k)                                  # expm(theta K) = Re(U exp(theta lam) U^-1)
        ui = np.linalg.inv(u)
        theta = np.linspace(0.0, angle, T)
        g = np.stack([q0 @ np.real((u * np.exp(th * lam)) @ ui) for th in theta])
    else:
        raise ValueError(kind)
    d = np.exp(mu + slow + fast) * tod[slot][:, None] * 1e-4
    sigma = airm.sym((g * d[:, None, :]) @ np.swapaxes(g, 1, 2))
    cov = np.empty_like(sigma)
    for t in range(T):
        x = rng.standard_normal((m, n)) @ np.linalg.cholesky(sigma[t]).T
        cov[t] = x.T @ x / m
    return cov, sigma, slot, day, g


def make_folds(day, first=100, block=15):
    folds = []
    last = int(day.max()) + 1
    d0 = first
    while d0 < last:
        d1 = min(d0 + block, last)
        folds.append(Fold(np.where(day < d0)[0], np.where((day >= d0) & (day < d1))[0]))
        d0 = d1
    return folds


def cos_match(w, w_true):
    """Smallest over the true directions of the largest |cosine| with a column of w."""
    a = w / np.linalg.norm(w, axis=0)
    b = w_true / np.linalg.norm(w_true, axis=0)
    return float(np.abs(a.T @ b).max(0).min())


SPECS = {
    "asset_ewma": ef.Spec(frame="asset", rest="ewma"),
    "pencil_ewma": ef.Spec(frame="pencil", slow_days=20, rest="ewma"),
    "pencil_id": ef.Spec(frame="pencil", slow_days=20, rest="id"),
    "pencil_slow_refit": ef.Spec(frame="pencil", slow_days=10, refit_days=5, rest="slow", scale="online"),
    "eig_refit_har": ef.Spec(frame="eig", slow_days=10, refit_days=5, rest="har", coef="coord", level=False),
    "jd_stein_log": ef.Spec(frame="jd", rest="ewma", fit="stein", form="log", scale="none"),
    "eig_long_wins": ef.Spec(frame="eig", slow_days=None, align="wins99", rest="ewma", clip_q=0.99),
    "lowdin_carry_rcorr": ef.Spec(frame="lowdin", slow_days=10, refit_days=1, history="carry", rest="rcorr"),
    "hedge_logewma": ef.Spec(frame="hedge", slow_days=None, rest="logewma", rest_hl=3.0),
    "jd_tpca_pick": ef.Spec(frame="jd", slow_days=None, rest="tpca"),
    "asset+jd_day": ef.Spec(frame="asset+jd", slow_days=None, rest="ewma", rest_hl=2.0, jd_lag="day", jd_top=10),
    "jd_shrink": ef.Spec(frame="jd", slow_days=None, rest="ewma", rest_hl=2.0, rest_shrink=0.3),
    "jd_clip": ef.Spec(frame="jd", slow_days=None, rest="ewma", rest_hl=3.0, jd_clip=0.9),
    "asset_tpca_ols_persist": ef.Spec(frame="asset", slow_days=None, rest="tpca", rest_basis="persist", rest_mode="ols"),
    "asset_nest_pencil": ef.Spec(frame="asset", slow_days=None, rest="nest",
                                 inner=ef.Spec(frame="pencil", slow_days=20, rest="ewma", rest_hl=20.0, scale="none")),
    "jd_nest_eigc_id": ef.Spec(frame="jd", slow_days=None, rest="nest", scale="online",
                               inner=ef.Spec(frame="eigc", slow_days=10, refit_days=5, rest="id", scale="none")),
}


# ------------------------------------------------------------------------------------------ algebra

def test_recompose_is_exact():
    rng = np.random.default_rng(1)
    n = 6
    s = rand_spd(rng, 5, n=n, cond=1e4)
    for w in (np.eye(n), np.linalg.qr(rng.standard_normal((n, n)))[0], rand_invertible(rng, n, 50.0)):
        y = np.swapaxes(w, 0, 1) @ s @ w
        d = np.einsum("tii->ti", y)
        back = ef.recompose(np.linalg.inv(w), d, y)
        assert np.abs(back - s).max() / np.abs(s).max() < 1e-11
        # the variances of the frame's portfolios are the ones asked for; the correlations are those of the smooth matrix
        d_hat = np.exp(rng.standard_normal((5, n)))
        h = rand_spd(rng, 5, n=n)
        yh = w.T @ h @ w
        f = ef.recompose(np.linalg.inv(w), d_hat, yh)
        yf = w.T @ f @ w
        assert np.allclose(np.einsum("tii->ti", yf), d_hat, rtol=1e-10)
        cf = yf / np.sqrt(np.einsum("ti,tj->tij", d_hat, d_hat))
        ch = yh / np.sqrt(np.einsum("ti,tj->tij", np.einsum("tii->ti", yh), np.einsum("tii->ti", yh)))
        assert np.allclose(cf, ch, atol=1e-10)
        f0 = ef.recompose(np.linalg.inv(w), d_hat, None)
        y0 = w.T @ f0 @ w
        assert np.allclose(y0, np.einsum("ti,ij->tij", d_hat, np.eye(n)), atol=1e-10 * d_hat.max())
        assert np.linalg.eigvalsh(f).min() > 0 and np.linalg.eigvalsh(f0).min() > 0


def test_frames_diagonalise():
    rng = np.random.default_rng(2)
    n = 5
    slow, long = rand_spd(rng, n=n), rand_spd(rng, n=n)
    w = ef.frame_matrix("pencil", slow, airm.invsqrtm(long))
    assert np.allclose(w.T @ long @ w, np.eye(n), atol=1e-10)
    y = w.T @ slow @ w
    assert np.allclose(y, np.diag(np.diag(y)), atol=1e-10) and np.all(np.diff(np.diag(y)) <= 1e-12)
    # under a congruence the pencil frame becomes A^-T W (up to the signs of its columns)
    a = rand_invertible(rng, n, 20.0)
    wa = ef.frame_matrix("pencil", a @ slow @ a.T, airm.invsqrtm(a @ long @ a.T))
    ref = np.linalg.inv(a).T @ w
    assert np.allclose(np.abs(wa), np.abs(ref), atol=1e-8 * np.abs(ref).max())
    e = ef.frame_matrix("eig", slow)
    assert np.allclose(e.T @ e, np.eye(n), atol=1e-12)
    assert np.array_equal(ef.frame_matrix("asset", n=n), np.eye(n))


def test_joint_diag():
    rng = np.random.default_rng(3)
    n = 6
    v = np.linalg.qr(rng.standard_normal((n, n)))[0]
    mats = np.stack([v @ np.diag(rng.standard_normal(n)) @ v.T for _ in range(8)])
    vh = ef.joint_diag(mats)
    assert np.allclose(vh.T @ vh, np.eye(n), atol=1e-12)
    assert np.allclose(np.abs(vh.T @ v).max(0), 1.0, atol=1e-8)
    # non-commuting family: the criterion does not decrease from the start, and the result moves with a rotation
    mats = airm.sym(rng.standard_normal((8, n, n)))
    crit = lambda u: float((np.einsum("ai,kab,bi->ki", u, mats, u) ** 2).sum())
    v0 = np.linalg.eigh(np.einsum("kij,kjl->il", mats, mats))[1][:, ::-1]
    vh = ef.joint_diag(mats)
    assert crit(vh) >= crit(v0) - 1e-12 and crit(vh) >= crit(np.eye(n))
    r = np.linalg.qr(rng.standard_normal((n, n)))[0]
    vr = ef.joint_diag(r @ mats @ r.T)
    assert np.allclose(np.abs(vr.T @ (r @ vh)).max(0), 1.0, atol=1e-6)


def test_variance_parts():
    rng = np.random.default_rng(4)
    n = 5
    base = rand_spd(rng, n=n, cond=50.0)
    root, iroot = airm.sqrtm(base), airm.invsqrtm(base)
    x = airm.sym(rng.standard_normal((40000, n, n)) * np.sqrt(2))
    eigw = np.linalg.eigh(base)[1]
    for w in (np.eye(n), eigw, rand_invertible(rng, n, 10.0)):
        p = ef.variance_parts(x, x, w, root, iroot)
        assert np.allclose(p["level"] + p["variance"] + p["rest"], p["total"])
        assert p["rest"].min() > -1e-9 and p["variance"].min() > -1e-9
        share = (p["level"] + p["variance"]).sum() / p["total"].sum()
        assert abs(share - 2.0 / (n + 1)) < 0.01                        # a random direction: 2 / (n + 1)
        # a change of the frame's variances at constant correlations lies entirely in the subspace
        y = w.T @ base @ w
        delta = np.diag(rng.standard_normal(n))
        tangent = np.linalg.inv(w).T @ (delta @ y + y @ delta) @ np.linalg.inv(w)
        xin = iroot @ tangent @ iroot
        q = ef.variance_parts(xin[None], xin[None], w, root, iroot)
        assert abs(q["rest"][0]) < 1e-9 * q["total"][0]
    # a frame that diagonalises the base: level + variance is the squared diagonal in the frame
    p = ef.variance_parts(x[:10], x[:10], eigw, root, iroot)
    xr = eigw.T @ x[:10] @ eigw
    assert np.allclose(p["level"] + p["variance"], np.einsum("tii,tii->t", xr, xr))


def test_stein_closed_form_and_gradient():
    """The loss used for fitting (r' K r - 2 sum log r + const) is the Stein loss of the recomposed forecast."""
    cov, slot, day = noisy_series(days=120, per_day=2, n=4, seed=5)
    rows = np.where(day < 100)[0]
    for name in ("pencil_ewma", "pencil_id", "asset_ewma", "jd_stein_log"):
        spec = SPECS[name].with_(scale="none")
        prep = ef.Prep(cov, slot, day, rows, spec.align, len(cov))
        par = ef.fit_fold(prep, spec)
        f = ef.predict_fold(prep, spec, par, par["rows"])
        direct = ef.stein(f, cov[par["rows"]]).mean()
        assert abs(direct - par["train_stein"]) < 1e-8 * max(1.0, abs(direct)), name
    spec = SPECS["pencil_ewma"]
    prep = ef.Prep(cov, slot, day, rows, spec.align, len(cov))
    q = ef.fit_fold(prep, spec.with_(fit="qlike"))
    s = ef.fit_fold(prep, spec.with_(fit="stein"))
    assert s["train_stein"] <= q["train_stein"] + 1e-10


# ------------------------------------------------------------------------------------------ forecasts

@pytest.mark.parametrize("name", list(SPECS))
def test_forecasts_positive_definite(name):
    cov, slot, day = noisy_series(days=135, per_day=3, n=5, m=12, seed=6)
    folds = make_folds(day, first=105, block=15)
    f, infos = ef.run_series(cov, slot, day, folds, SPECS[name])
    idx = np.concatenate([fo.test for fo in folds])
    assert np.isfinite(f[idx]).all()
    assert np.allclose(f[idx], np.swapaxes(f[idx], 1, 2))
    ev = np.linalg.eigvalsh(f[idx])
    assert ev.min() > 0 and (ev.max(1) / ev.min(1)).max() < 1e10
    assert np.isnan(f[: idx.min()]).all()
    assert all(i["fallback"] == 0 for i in infos)


@pytest.mark.parametrize("name", list(SPECS) + ["grid"])
def test_no_lookahead(name):
    """Perturbing every matrix from a test row on changes no forecast up to and including that row."""
    cov, slot, day = noisy_series(days=125, per_day=2, n=4, seed=7)
    train, test = np.where(day < 105)[0], np.where(day >= 105)[0]
    if name == "grid":
        spec, grid = SPECS["pencil_ewma"], [{"rest_hl": 2.0}, {"rest_hl": 10.0}, {"frame": "jd"}, {"rest": "slow", "refit_days": 5}]
    else:
        spec, grid = SPECS[name], None
    f0, _ = ef.forecast_fold(cov, slot, day, train, test, spec, grid)
    rng = np.random.default_rng(8)
    for cut in (test[7], test[-1]):
        pert = cov.copy()
        g = rand_invertible(rng, 4, 30.0)
        pert[cut:] = 7.0 * g @ pert[cut:] @ g.T
        f1, _ = ef.forecast_fold(pert, slot, day, train, test, spec, grid)
        keep = test <= cut
        assert np.array_equal(f0[keep], f1[keep]), name
        if cut != test[-1]:
            assert not np.allclose(f0[~keep], f1[~keep])


def airm_err(f, g):
    """Largest affine-invariant distance between two stacks, divided by sqrt(n) (a relative error per direction)."""
    return float(airm.dist(f, g).max() / np.sqrt(f.shape[-1]))


def equivariance_error(spec, a, seed=9, grid=None, n=4):
    cov, slot, day = noisy_series(days=125, per_day=2, n=n, seed=seed)
    train, test = np.where(day < 105)[0], np.where(day >= 105)[0]
    f0, _ = ef.forecast_fold(cov, slot, day, train, test, spec, grid)
    f1, _ = ef.forecast_fold(airm.sym(a @ cov @ a.T), slot, day, train, test, spec, grid)
    return airm_err(f1, airm.sym(a @ f0 @ a.T))


EQUIVARIANT = {
    "pencil_ewma": ef.Spec(frame="pencil", slow_days=20, rest="ewma"),
    "pencil_id_online": ef.Spec(frame="pencil", slow_days=20, rest="id", scale="online"),
    "pencil_slow_refit_stein": ef.Spec(frame="pencil", slow_days=10, refit_days=5, rest="slow", fit="stein"),
    "pencil_coord_log": ef.Spec(frame="pencil", slow_days=20, rest="ewma", coef="coord", form="log", level=False),
    "jd_ewma": ef.Spec(frame="jd", rest="ewma"),
    "jd_nest_pencil": ef.Spec(frame="jd", rest="nest", inner=ef.Spec(frame="pencil", slow_days=20, rest="logewma", rest_hl=10.0)),
    "jd_tpca": ef.Spec(frame="jd", rest="tpca"),
    "jd_shrink": ef.Spec(frame="jd", rest="ewma", rest_hl=2.0, rest_shrink=0.3),
    "pencil_tpca_ols": ef.Spec(frame="pencil", slow_days=20, rest="tpca", rest_mode="ols"),
    "jd_clip": ef.Spec(frame="jd", rest="ewma", jd_clip=0.9),
    "jd_sign": ef.Spec(frame="jd", rest="ewma", jd_clip=0.0),
}
EQUIV_TOL = 1e-5


@pytest.mark.parametrize("name", list(EQUIVARIANT))
def test_generalised_frames_are_equivariant(name):
    """S -> A S A' for a random invertible A (condition number 25) gives F -> A F A' for the pencil and the
    joint-diagonaliser frames with the transport alignment. Tolerance 1e-5 (relative, affine-invariant distance
    per direction); the error is that of the stopping rules of the Frechet mean and of the optimiser."""
    rng = np.random.default_rng(10)
    for _ in range(2):
        a = rand_invertible(rng, 4, 25.0)
        assert equivariance_error(EQUIVARIANT[name], a) < EQUIV_TOL, name


def test_which_frames_are_equivariant_under_what():
    rng = np.random.default_rng(11)
    n = 4
    a = rand_invertible(rng, n, 25.0)
    rot = np.linalg.qr(rng.standard_normal((n, n)))[0]
    units = np.diag(np.exp(rng.uniform(-2, 2, n)))[rng.permutation(n)]
    asset = ef.Spec(frame="asset", rest="ewma")
    eig = ef.Spec(frame="eig", slow_days=20, rest="ewma")
    eig_units = ef.Spec(frame="eig", slow_days=20, rest="ewma", align="wins99")
    # the asset frame: units and permutations, not rotations or general maps
    assert equivariance_error(asset, units) < EQUIV_TOL
    assert equivariance_error(asset, rot) > 1e-3 and equivariance_error(asset, a) > 1e-3
    # the eigenvectors of the slow mean: rotations, not units or general maps
    assert equivariance_error(eig, rot) < EQUIV_TOL
    assert equivariance_error(eig, units) > 1e-3 and equivariance_error(eig, a) > 1e-3
    # with per-asset time-of-day factors the eigen-frame keeps neither
    assert equivariance_error(eig_units, rot) > 1e-3


# ------------------------------------------------------------------------------------------ recovery

def truth_loss(f, sigma, idx):
    return float(ef.stein(f[idx], sigma[idx]).mean())


def test_recovery_fixed_frame():
    """Truth: a fixed, non-orthogonal frame with moving variances. The joint diagonaliser and the pencil of
    (slow mean, long-run mean) find the frame; forecasting the variances in it beats the same model in the asset
    frame and a matrix EWMA, measured by the Stein loss against the true covariance."""
    cov, sigma, slot, day, g = frame_series("fixed", seed=22)
    w_true = np.linalg.inv(g[0]).T
    train = np.where(day < 200)[0]
    prep = ef.Prep(cov, slot, day, train, "frt", len(cov))
    w_jd = ef._segments(prep, ef.Spec(frame="jd"))[0]["w"]
    assert cos_match(w_jd, w_true) > 0.97
    w_pen = ef._segments(prep, ef.Spec(frame="pencil", slow_days=40))[0]["w"]
    assert cos_match(w_pen, w_true) > 0.8
    assert cos_match(np.eye(4), w_true) < 0.9                          # the asset frame is not the frame

    folds = make_folds(day, first=200, block=20)
    idx = np.concatenate([fo.test for fo in folds])
    loss = {}
    for name, spec in [("jd", ef.Spec(frame="jd", rest="id")), ("jd_ewma", ef.Spec(frame="jd", rest="ewma")),
                       ("asset", ef.Spec(frame="asset", rest="ewma")), ("pencil", ef.Spec(frame="pencil", slow_days=40, rest="ewma"))]:
        loss[name] = truth_loss(ef.run_series(cov, slot, day, folds, spec)[0], sigma, idx)
    prep = ef.Prep(cov, slot, day, np.where(day < 200)[0], "frt", len(cov))
    h = prep.ewma(5.0)
    b = prep.ainv[slot]
    loss["ewma"] = truth_loss(airm.sym(b[1:] @ h[1:] @ np.swapaxes(b[1:], 1, 2)), sigma[1:], idx - 1)
    assert loss["jd"] < 0.8 * loss["asset"], loss
    assert loss["jd_ewma"] < 0.9 * loss["asset"], loss
    assert loss["pencil"] < loss["asset"], loss
    assert loss["jd"] < 0.6 * loss["ewma"], loss


def test_recovery_rotating_frame():
    """Truth: an orthogonal frame that turns by 1.2 radians over the sample, with moving variances. A frame refitted
    from the last 10 days follows it; it beats the frame held at the long-run mean and the asset frame."""
    cov, sigma, slot, day, g = frame_series("rotating", seed=13)
    folds = make_folds(day, first=200, block=20)
    idx = np.concatenate([fo.test for fo in folds])
    moving = ef.Spec(frame="eig", slow_days=10, refit_days=5, rest="id", align="none", slotfac="wins99")
    prep = ef.Prep(cov, slot, day, np.where(day < 240)[0], "none", len(cov))
    segs = ef._segments(prep, moving)
    last = segs[-1]
    assert cos_match(last["w"], g[last["a"]]) > 0.97                  # the frame of the last segment is the current one
    assert cos_match(segs[len(segs) // 4]["w"], g[last["a"]]) < 0.95   # and an early frame is not
    loss = {}
    for name, spec in [("moving", moving), ("fixed", moving.with_(slow_days=None, refit_days=None)),
                       ("per_fold", moving.with_(refit_days=None)), ("asset", moving.with_(frame="asset", rest="ewma"))]:
        loss[name] = truth_loss(ef.run_series(cov, slot, day, folds, spec)[0], sigma, idx)
    assert loss["moving"] < 0.7 * loss["fixed"], loss
    assert loss["moving"] <= loss["per_fold"] * 1.02, loss
    assert loss["moving"] < loss["asset"], loss


# ------------------------------------------------------------------------------------------ plumbing

def test_grid_selection_and_records():
    cov, slot, day = noisy_series(days=125, per_day=2, n=4, seed=14)
    folds = make_folds(day, first=105, block=10)
    grid = [{"rest_hl": 2.0}, {"rest_hl": 8.0}, {"rest": "id"}]
    f, infos = ef.run_series(cov, slot, day, folds, ef.Spec(frame="pencil", slow_days=20), grid)
    assert len(infos) == len(folds)
    for info in infos:
        assert info["chosen"] in grid and len(info["val_stein"]) == len(grid)
        assert info["val_stein"][grid.index(info["chosen"])] == min(info["val_stein"])
    fit, val = ef.split_validation(folds[0].train, day)
    assert len(np.unique(day[val])) == 40 and day[fit].max() < day[val].min()


def test_slot_maps_remove_time_of_day():
    cov, slot, day = noisy_series(days=120, per_day=3, n=4, seed=15)
    rows = np.arange(len(cov))
    a, ainv = ef.slot_maps(cov, slot, rows, 3, "frt")
    z = a[slot] @ cov @ np.swapaxes(a[slot], 1, 2)
    m = airm.frechet_mean(cov)
    for k in range(3):
        assert airm.dist(airm.frechet_mean(z[slot == k]), m) < 1e-6
        assert np.allclose(a[k] @ ainv[k], np.eye(4), atol=1e-10)
    a, _ = ef.slot_maps(cov, slot, rows, 3, "wins99")
    assert np.allclose(a, a * np.eye(4))
