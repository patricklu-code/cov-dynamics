"""Synthetic checks of spdcov.diagnostics: every quantity is tested where its value is known."""
import numpy as np
import pytest

from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.rcov import to_corr


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def rand_spd(rng, size, n=6, cond=30.0):
    q = np.linalg.qr(rng.standard_normal((size, n, n)))[0]
    w = np.exp(rng.uniform(0, np.log(cond), (size, n)))
    return (q * w[:, None, :]) @ np.swapaxes(q, -1, -2)


# ---------------------------------------------------------------- level and shape


def test_level_shape_identity(rng):
    for n in (3, 6, 18):
        a, b = rand_spd(rng, 50, n), rand_spd(rng, 50, n) * np.exp(rng.standard_normal((50, 1, 1)))
        lev, shape = dg.level_shape_d2(a, b)
        assert np.allclose(lev + shape, airm.dist(a, b) ** 2, rtol=1e-9)
        parts = dg.d2_parts(a, b)
        assert np.allclose(parts["level"], lev) and np.allclose(parts["shape"], shape, rtol=1e-7, atol=1e-9)
        assert np.allclose(dg.logdet(dg.unit_det(a)), 0, atol=1e-9)
    # a pure rescaling is all level, a unit-determinant change is all shape
    lev, shape = dg.level_shape_d2(a, 3.0 * a)
    assert np.allclose(shape, 0, atol=1e-9) and np.allclose(lev, 18 * np.log(3.0) ** 2)
    lev, shape = dg.level_shape_d2(dg.unit_det(a), dg.unit_det(b))
    assert np.allclose(lev, 0, atol=1e-9)


def test_vol_corr_parts(rng):
    a, b = rand_spd(rng, 40), rand_spd(rng, 40)
    p = dg.vol_corr_parts(a, b)
    # correlation part is the distance to the matrix with the volatilities of A and the correlation of B
    sa = np.sqrt(np.diagonal(a, axis1=-2, axis2=-1))
    b_same_vol = to_corr(b) * sa[:, :, None] * sa[:, None, :]
    assert np.allclose(p["corr"], airm.dist(a, b_same_vol) ** 2)
    # a diagonal rescaling: correlation part zero, and if A is diagonal the volatility part is the whole distance
    s = np.exp(rng.standard_normal((40, 6)))
    b2 = a * s[:, :, None] * s[:, None, :]
    p2 = dg.vol_corr_parts(a, b2)
    assert np.allclose(p2["corr"], 0, atol=1e-9)
    assert np.allclose(p2["vol_given_corr"], airm.dist(a, b2) ** 2)
    assert np.allclose(p2["diag"], (4 * np.log(s) ** 2).sum(-1))
    d = np.zeros((40, 6, 6))
    i = np.arange(6)
    d[:, i, i] = np.exp(rng.standard_normal((40, 6)))
    d2 = d * s[:, :, None] * s[:, None, :]
    p3 = dg.vol_corr_parts(d, d2)
    assert np.allclose(p3["diag"], airm.dist(d, d2) ** 2)
    assert np.allclose(p3["diag_level"] + p3["diag_relative"], p3["diag"])
    # the split is not orthogonal in general
    assert not np.allclose(p["corr"] + p["diag"], airm.dist(a, b) ** 2, rtol=1e-2)


# ---------------------------------------------------------------- measurement noise


def test_wishart_log_bias_formula(rng):
    n, m = 6, 20
    sigma = rand_spd(rng, 1, n)[0]
    w = dg.sample_cov(m, 40000, rng, sigma)
    emp = (dg.logdet(w).mean() - dg.logdet(sigma)) / n
    se = dg.logdet(w).std() / n / np.sqrt(len(w))
    assert abs(emp - dg.wishart_log_bias(n, m)) < 4 * se
    assert dg.wishart_log_bias(n, m) < 0
    # whitened log has expectation c I
    wl = dg.whitened_log(w, sigma).mean(0)
    assert np.allclose(wl, dg.wishart_log_bias(n, m) * np.eye(n), atol=0.01)


def test_frechet_mean_of_wishart_noise_is_a_rescaling(rng):
    """Frechet mean of sample covariances of a fixed Sigma is exp(c(n, m)) Sigma: biased in level, not in shape."""
    n, m = 5, 12
    sigma = rand_spd(rng, 1, n, cond=200.0)[0]
    w = dg.sample_cov(m, 30000, rng, sigma)
    fm = airm.frechet_mean(w)
    c = dg.wishart_log_bias(n, m)
    lev, shape = dg.level_shape_d2(fm, sigma)
    assert abs((dg.logdet(fm) - dg.logdet(sigma)) / n - c) < 0.01
    assert np.sqrt(shape) < 0.03 and airm.dist(fm, np.exp(c) * sigma) < 0.04
    # the log-Euclidean mean of the same matrices is biased in shape as well
    le = airm.expm(airm.logm(w).mean(0))
    assert np.sqrt(dg.level_shape_d2(le, sigma)[1]) > 3 * np.sqrt(shape)
    # the arithmetic mean is unbiased
    assert airm.dist(w.mean(0), sigma) < 0.03


def test_gaussian_null_is_free_of_sigma_and_matches_first_order(rng):
    n, m = 6, 400
    sigma = rand_spd(rng, 1, n, cond=500.0)[0]
    d_i = dg.gaussian_null(m, 4000, rng, n=n)["airm"]
    d_s = dg.gaussian_null(m, 4000, rng, sigma=sigma)["airm"]
    se = np.sqrt(d_i.var() / len(d_i) + d_s.var() / len(d_s))
    assert abs(d_i.mean() - d_s.mean()) < 4 * se
    assert abs(d_i.mean() / dg.first_order_noise_d2(n, m) - 1) < 0.05
    # level part of the noise: Var(log det) = 2 n / m to first order, so level^2 has mean 4 / m
    lev = dg.gaussian_null(m, 4000, rng, n=n)["level"]
    assert abs(lev.mean() / (4 / m) - 1) < 0.1
    # log-Euclidean null does depend on sigma, and is not larger than the affine-invariant one
    ex = dg.gaussian_null(m, 2000, rng, sigma=sigma, extra=True)
    assert np.all(ex["logeuclid"] <= ex["airm"] + 1e-9)


def test_effective_returns_inverts_the_curve(rng):
    ms = np.array([10, 14, 20, 28, 40, 56, 80])
    curve = dg.null_curve(ms, 3000, rng, n=5)
    assert np.all(np.diff(curve) < 0)
    for k in (1, 3, 5):
        assert abs(dg.effective_returns(curve[k], ms, curve) / ms[k] - 1) < 1e-9
    assert 20 < dg.effective_returns(0.5 * (curve[2] + curve[3]), ms, curve) < 28


def test_split_half_modes(rng):
    r = rng.standard_normal((7, 3, 40, 4))
    for mode in ("oddeven", "random", "blocks"):
        a, b = dg.split_half(r, mode, rng)
        assert a.shape == (7, 3, 4, 4)
        full = np.einsum("...ti,...tj->...ij", r, r)
        assert np.allclose(0.5 * (a + b), full)  # complementary halves, each rescaled to the window
    a, b = dg.split_half(r, "oddeven")
    assert np.allclose(a[2, 1], 2 * r[2, 1, 0::2].T @ r[2, 1, 0::2])
    a, b = dg.split_half(r[..., :39, :], "oddeven")  # odd length: last return dropped, scale m / h
    assert np.allclose(a[0, 0], 39 / 19 * r[0, 0, 0:38:2].T @ r[0, 0, 0:38:2])
    assert dg.window_returns(np.zeros((3, 280, 4)), 70).shape == (3, 4, 70, 4)


def _noise_share_experiment(rng, n, m, step, df, vol_of_vol, pairs=1500):
    """Pairs of windows whose true covariances differ by a known geodesic distance; returns truth and estimates."""
    base = dg.random_spd(n, rng, cond=100.0)
    r0 = airm.sqrtm(base)
    g = step * dg.goe(n, pairs, rng) / np.sqrt(n * (n + 1) / 2)
    sig_b = airm.sym(r0 @ airm.expm(g) @ r0)
    sig_a = np.broadcast_to(base, sig_b.shape).copy()
    true_d2 = (g ** 2).sum((-1, -2))
    assert np.allclose(airm.dist(sig_a, sig_b) ** 2, true_d2)
    ra = dg.synthetic_returns(sig_a, m, rng, df, vol_of_vol)
    rb = dg.synthetic_returns(sig_b, m, rng, df, vol_of_vol)
    ca, cb = np.einsum("tmi,tmj->tij", ra, ra), np.einsum("tmi,tmj->tij", rb, rb)
    obs = (airm.dist(ca, cb) ** 2).mean()
    a1, a2 = dg.split_half(ra, "oddeven")
    b1, b2 = dg.split_half(rb, "oddeven")
    noise_half = 0.5 * ((airm.dist(a1, a2) ** 2).mean() + (airm.dist(b1, b2) ** 2).mean())
    cross = np.mean([(airm.dist(x, y) ** 2).mean() for x in (a1, a2) for y in (b1, b2)])
    return {"true_share": 1 - true_d2.mean() / obs, "additive_share": 1 - (cross - noise_half) / obs,
            "obs": obs, "noise_half": noise_half}


def test_split_half_recovers_the_noise_share(rng):
    """Low-noise regime (n = 6, 200 returns): the split-half estimate of the signal is nearly unbiased,
    for Gaussian returns and for heavy-tailed heteroskedastic ones."""
    for df, vov in ((None, 0.0), (5.0, 0.3)):
        out = _noise_share_experiment(rng, n=6, m=200, step=0.6, df=df, vol_of_vol=vov)
        assert 0.2 < out["true_share"] < 0.9
        assert abs(out["additive_share"] - out["true_share"]) < 0.05, out
    # heavy tails raise the noise above the Gaussian null; the Gaussian null alone would understate it
    g = _noise_share_experiment(rng, n=6, m=200, step=0.6, df=None, vol_of_vol=0.0)
    h = _noise_share_experiment(rng, n=6, m=200, step=0.6, df=5.0, vol_of_vol=0.3)
    assert h["noise_half"] > 1.2 * g["noise_half"]


def test_synthetic_returns_have_the_stated_covariance(rng):
    sig = np.broadcast_to(dg.random_spd(4, rng, 20.0), (3000, 4, 4)).copy()
    for df, vov in ((None, 0.0), (6.0, 0.4)):
        r = dg.synthetic_returns(sig, 50, rng, df, vov)
        c = np.einsum("tmi,tmj->tij", r, r).mean(0)
        assert airm.dist(c, sig[0]) < 0.08, (df, vov)


def test_day_block_bootstrap(rng):
    day = np.repeat(np.arange(200), 4)
    x = 2.0 + rng.standard_normal(800)
    y = 1.0 + rng.standard_normal(800)
    out = dg.day_block_bootstrap({"x": (x, day), "y": (y, day)}, 200, lambda mu: {"ratio": mu["x"] / mu["y"]}, n_boot=500)
    r = out["ratio"]
    assert np.isclose(r["value"], x.mean() / y.mean()) and r["lo"] < r["value"] < r["hi"]
    assert 0.03 < r["se"] < 0.2


# ---------------------------------------------------------------- charts and curvature


def test_chart_at_identity_is_log_euclidean_and_lower_bound(rng):
    a, b, c = rand_spd(rng, 30), rand_spd(rng, 30), rand_spd(rng, 30)
    eye = np.eye(6)
    assert np.allclose(dg.chart_dist(a, b, eye), np.sqrt(dg.le_d2(a, b)))
    assert np.all(dg.chart_dist(a, b, c) <= airm.dist(a, b) + 1e-9)  # non-positive curvature
    assert np.allclose(dg.chart_dist(a, c, c), airm.dist(a, c))  # exact along rays through the base
    v = dg.tangent_coords(a, c[0])
    assert np.allclose(np.linalg.norm(v, axis=-1), airm.dist(a, c[0]))
    assert np.allclose(dg.euclid_pairwise(v)[2, 5], dg.chart_dist(a[2], a[5], c[0]))


def test_curvature_defect_second_order(rng):
    """d^2(Exp(u), Exp(v)) - ||u - v||^2 -> ||[u, v]||^2 / 12 for small triangles; zero when u and v commute."""
    n = 5
    base = dg.random_spd(n, rng, 50.0)
    r = airm.sqrtm(base)
    u, v = dg.goe(n, 200, rng), dg.goe(n, 200, rng)
    for eps, tol in ((0.02, 0.01), (0.05, 0.03)):
        a = airm.sym(r @ airm.expm(eps * u) @ r)
        b = airm.sym(r @ airm.expm(eps * v) @ r)
        defect = airm.dist(a, b) ** 2 - dg.chart_dist(a, b, base) ** 2
        pred = dg.commutator_sq(eps * u, eps * v) / 12
        assert np.all(defect > 0)
        assert np.abs(defect / pred - 1).max() < tol, (eps, np.abs(defect / pred - 1).max())
    # Pennec's sectional curvatures: -1/4 in the plane (E_ii, E_ij), -1/8 in (E_ij, E_ik)
    e = lambda i, j: (np.outer(np.eye(n)[i], np.eye(n)[j]) + np.outer(np.eye(n)[j], np.eye(n)[i])) / (2 if i == j else np.sqrt(2))
    assert np.isclose(-dg.commutator_sq(e(0, 0), e(0, 1)) / 4, -0.25)
    assert np.isclose(-dg.commutator_sq(e(0, 1), e(0, 2)) / 4, -0.125)
    assert np.isclose(dg.commutator_sq(e(0, 0), e(1, 1)), 0) and np.isclose(dg.commutator_sq(e(0, 1), e(2, 3)), 0)
    # commuting displacements (shared eigenvectors, whitened): the chart is exact
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    da = (q * np.exp(rng.standard_normal((20, 1, n)))) @ q.T
    db = (q * np.exp(rng.standard_normal((20, 1, n)))) @ q.T
    assert np.allclose(dg.chart_dist(da, db, np.eye(n)), airm.dist(da, db))


def test_transport_rotation_and_holonomy(rng):
    n = 5
    a, b, c = rand_spd(rng, 30, n), rand_spd(rng, 30, n), rand_spd(rng, 30, n)
    o = dg.transport_rotation(a, b)
    assert np.allclose(o @ np.swapaxes(o, -1, -2), np.eye(n), atol=1e-8)
    v = dg.goe(n, 30, rng)
    ia, ib = airm.invsqrtm(a), airm.invsqrtm(b)
    lhs = ib @ airm.transport(a, b, v) @ ib
    assert np.allclose(lhs, o @ (ia @ v @ ia) @ np.swapaxes(o, -1, -2), atol=1e-8)
    # commuting points: no rotation, no holonomy
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    d1, d2, d3 = [(q * np.exp(rng.standard_normal(n))) @ q.T for _ in range(3)]
    assert np.allclose(dg.transport_rotation(d1, d2), np.eye(n), atol=1e-8)
    assert np.allclose(dg.holonomy(d1, d2, d3, v[0]), v[0], atol=1e-8)
    # holonomy preserves the norm, and for a small triangle at the identity equals -R(u, v) w / 2 up to sign:
    # w + (1/8) [[u, v], w] to second order
    h = dg.holonomy(a, b, c, v)
    assert np.allclose(airm.norm(a, h), airm.norm(a, v))
    eps = 0.03
    u, w2, w = dg.goe(n, 1, rng)[0], dg.goe(n, 1, rng)[0], dg.goe(n, 1, rng)[0]
    eye = np.eye(n)
    delta = dg.holonomy(eye, airm.expm(eps * u), airm.expm(eps * w2), w) - w
    comm = lambda x, y: x @ y - y @ x
    pred = eps ** 2 * comm(comm(u, w2), w) / 8
    err = min(np.linalg.norm(delta - pred), np.linalg.norm(delta + pred))
    assert err < 0.05 * np.linalg.norm(pred)


# ---------------------------------------------------------------- tangent PCA and PGA


def _geodesic_cloud(rng, n, size, scales, noise):
    """Points Exp_M(sum_j t_j U_j + noise) with orthonormal whitened directions U_j."""
    d = n * (n + 1) // 2
    basis = np.linalg.qr(rng.standard_normal((d, len(scales))))[0].T
    t = rng.standard_normal((size, len(scales))) * np.array(scales)
    w = t @ basis + noise * rng.standard_normal((size, d)) / np.sqrt(d)
    m = dg.random_spd(n, rng, 30.0)
    r = airm.sqrtm(m)
    return airm.sym(r @ airm.expm(airm.unvech(w)) @ r), basis, t, m


def test_tangent_pca_recovers_planted_directions(rng):
    x, basis, t, m = _geodesic_cloud(rng, 5, 600, (0.4, 0.2), 0.02)
    out = dg.tangent_pca(x)
    assert airm.dist(out["mean"], m) < 0.05
    assert np.isclose(out["eigvals"].sum(), (airm.dist(out["mean"], x) ** 2).mean())
    assert out["eigvals"][:2].sum() / out["eigvals"].sum() > 0.99
    assert abs(out["vectors"][0] @ basis[0]) > 0.99 and abs(out["vectors"][1] @ basis[1]) > 0.99
    assert abs(np.corrcoef(out["scores"][:, 0], t[:, 0])[0, 1]) > 0.99
    assert np.allclose(airm.vech(out["components"]), out["vectors"])


def test_pga_on_a_geodesic(rng):
    """Data on one geodesic through the mean: the geodesic residual is zero and PGA finds the direction."""
    x, basis, t, m = _geodesic_cloud(rng, 4, 150, (0.8,), 0.0)
    w = dg.tangent_coords(x, airm.frechet_mean(x))
    out = dg.pga(w, k=1)
    assert out["residual"] < 1e-6 * out["total"]
    fixed = dg.pga(w, k=1, fix_directions=True)
    assert fixed["residual"] <= fixed["tangent_residual"] + 1e-9
    # with noise, PGA does not do worse than tangent PCA directions with exact projection
    x, basis, t, m = _geodesic_cloud(rng, 4, 150, (1.5, 0.7), 0.8)
    w = dg.tangent_coords(x, airm.frechet_mean(x))
    free, fixed = dg.pga(w, k=1), dg.pga(w, k=1, fix_directions=True)
    assert free["residual"] <= fixed["residual"] + 1e-9
    assert abs(free["directions"][0] @ fixed["directions"][0]) > 0.9
    assert np.allclose(free["directions"] @ free["directions"].T, np.eye(1))


# ---------------------------------------------------------------- analysis of variance


def test_frechet_anova(rng):
    # commuting (diagonal) matrices: the space is flat and total = within + between exactly
    n = 4
    lab = np.repeat(np.arange(3), 100)
    logs = rng.standard_normal((300, n)) * 0.3 + np.array([0.0, 0.5, -0.5])[lab][:, None] * np.array([1.0, 0.5, 0.0, -1.0])
    x = np.zeros((300, n, n))
    x[:, np.arange(n), np.arange(n)] = np.exp(logs)
    out = dg.frechet_anova(x, lab)
    assert np.isclose(out["total"], out["within"] + out["between"])
    assert np.isclose(out["explained"], out["between"] / out["total"])
    assert np.isclose(out["within"], dg.within_variance(x, lab))
    assert out["counts"].tolist() == [100, 100, 100]
    # general SPD: total >= within + between; labels that mean nothing explain almost nothing
    y = rand_spd(rng, 300, 5, cond=5.0)
    out = dg.frechet_anova(y, rng.permutation(lab))
    assert out["total"] >= out["within"] + out["between"] - 1e-9
    assert 0 <= out["explained"] < 0.03


# ---------------------------------------------------------------- step series


def test_step_autocorrelation_of_pure_noise(rng):
    """Noisy measurements of a fixed matrix: the step series is an MA(1) with lag-one autocorrelation -1/2."""
    n, m = 5, 400
    sigma = dg.random_spd(n, rng, 40.0)
    x = dg.sample_cov(m, 6000, rng, sigma)
    base = airm.frechet_mean(x)
    for u in (dg.steps_chart(x, base), dg.steps_transported(x, base)):
        ac = dg.trace_autocorr(u, 5)
        assert abs(ac[0] + 0.5) < 0.02 and np.abs(ac[1:]).max() < 0.03
    ac = dg.path_transport_autocorr(x, 5)
    assert abs(ac[0] + 0.5) < 0.02 and np.abs(ac[1:]).max() < 0.03


def test_step_autocorrelation_of_a_random_walk(rng):
    """A geodesic random walk observed without noise: steps uncorrelated; with noise of known size the
    lag-one autocorrelation is -N / (S + 2N) for step variance S and noise variance N per matrix."""
    n, t_len, step = 4, 5000, 0.05
    d = n * (n + 1) // 2
    g = step * dg.goe(n, t_len, rng) / np.sqrt(d)
    x = np.empty((t_len, n, n))
    cur = np.eye(n)
    for t in range(t_len):
        r = airm.sqrtm(cur)
        cur = airm.sym(r @ airm.expm(g[t]) @ r)
        x[t] = cur
    ac = dg.path_transport_autocorr(x, 3)
    assert np.abs(ac).max() < 0.04
    om = dg.whitened_steps(x)
    assert np.allclose((om ** 2).sum((-1, -2)), airm.dist(x[:-1], x[1:]) ** 2)
    m = 2000
    r = dg.synthetic_returns(x, m, rng)
    noisy = np.einsum("tmi,tmj->tij", r, r)
    s_var, n_var = step ** 2, n * (n + 1) / m
    ac = dg.path_transport_autocorr(noisy, 3)
    assert abs(ac[0] - (-n_var / (s_var + 2 * n_var))) < 0.03 and abs(ac[1]) < 0.04


def test_trace_autocorr_keep_mask(rng):
    u = rng.standard_normal((500, 3))
    keep = np.ones(500, bool)
    assert np.allclose(dg.trace_autocorr(u, 4), dg.trace_autocorr(u, 4, keep))
    ar = np.zeros((4000, 2))
    e = rng.standard_normal((4000, 2))
    for t in range(1, 4000):
        ar[t] = 0.6 * ar[t - 1] + e[t]
    ac = dg.trace_autocorr(ar, 3)
    assert np.allclose(ac, [0.6, 0.36, 0.216], atol=0.05)


# ---------------------------------------------------------------- the rotation of parallel transport against scale


def _goe_unit(rng, n, size):
    g = dg.goe(n, size, rng)
    return g / np.sqrt((g * g).sum((-1, -2)))[:, None, None]


def test_rotation_angles_and_size(rng):
    n = 6
    th = np.array([0.7, 0.2, 0.05])
    r = np.zeros((n, n))
    for j, t in enumerate(th):
        r[2 * j:2 * j + 2, 2 * j:2 * j + 2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    u = np.linalg.qr(rng.standard_normal((n, n)))[0]
    q = u @ r @ u.T
    assert np.allclose(dg.rotation_angles(q), np.repeat(th, 2), atol=1e-10)
    assert np.isclose(dg.rotation_size(q), np.sqrt((4 * (1 - np.cos(th))).sum() / (2 * n)))
    assert dg.rotation_size(np.eye(n)) == 0
    # rotations drawn at random (Haar): the relative size is one in mean square
    qs, rs = np.linalg.qr(rng.standard_normal((3000, 18, 18)))
    qs = qs * np.sign(np.diagonal(rs, axis1=-2, axis2=-1))[:, None, :]
    assert abs((dg.rotation_size(qs) ** 2).mean() - 1) < 0.01


def test_transport_rotation_is_the_holonomy_through_the_identity(rng):
    n = 5
    a, b = rand_spd(rng, 20, n), rand_spd(rng, 20, n)
    eye = np.broadcast_to(np.eye(n), a.shape)
    v = dg.goe(n, 20, rng)
    q = dg.transport_rotation(a, b)
    assert np.allclose(dg.holonomy(eye, a, b, v), q @ v @ np.swapaxes(q, -1, -2), atol=1e-8)
    assert np.allclose(dg.holonomy_rotation(eye, a, b), q, atol=1e-8)


def test_first_order_rotation_formula(rng):
    n, size, eps = 6, 40, 1e-3
    a = rand_spd(rng, size, n, cond=1e4)
    om = eps * _goe_unit(rng, n, size)
    r = airm.sqrtm(a)
    b = airm.sym(r @ airm.expm(om) @ r)
    q = dg.transport_rotation(a, b)
    p = dg.displacement_parts(a, b)
    assert np.allclose(p["d2"], eps ** 2, rtol=1e-6)
    assert np.allclose(p["level"] + p["commuting"] + p["rotating"], p["d2"], rtol=1e-9)
    assert np.allclose(np.sqrt(2 * n) * dg.rotation_size(q), p["k_norm"], rtol=1e-2)
    assert np.allclose(dg.rotation_angles(q)[:, 0], p["k_angle"], rtol=1e-2)
    # the generator itself, with its sign: K_ij = tanh((l_i - l_j) / 4) Omega_ij / 2 in the eigenbasis of a
    la, ua = np.linalg.eigh(a)
    lg = np.log(la)
    ot = np.swapaxes(ua, -1, -2) @ om @ ua
    k = ua @ (0.5 * np.tanh((lg[:, :, None] - lg[:, None, :]) / 4) * ot) @ np.swapaxes(ua, -1, -2)
    err = np.sqrt(((dg.skew_part(q) - k) ** 2).sum((-1, -2))) / np.sqrt((k ** 2).sum((-1, -2)))
    assert err.max() < 1e-2
    # a base point close to the identity: K = [log a, Omega] / 8, the small-triangle value of the curvature
    la2 = 0.02 * dg.goe(n, size, rng)
    a2 = airm.expm(la2)
    r2 = airm.sqrtm(a2)
    q2 = dg.transport_rotation(a2, airm.sym(r2 @ airm.expm(om) @ r2))
    pred = (la2 @ om - om @ la2) / 8
    err = np.sqrt(((dg.skew_part(q2) - pred) ** 2).sum((-1, -2))) / np.sqrt((pred ** 2).sum((-1, -2)))
    assert err.max() < 2e-2


def test_displacement_parts_special_cases(rng):
    n, size = 6, 10
    a = rand_spd(rng, size, n)
    # a common factor: level only, no rotation
    p = dg.displacement_parts(a, 3.0 * a)
    assert np.allclose(p["level"], p["d2"]) and np.allclose(p["d2"], n * np.log(3.0) ** 2)
    assert np.allclose(p["rotating"], 0, atol=1e-9) and np.allclose(p["commuting"], 0, atol=1e-9)
    # same eigenvectors, other eigenvalues, unit geometric mean of the factors: commuting only, Q = I
    la, ua = np.linalg.eigh(a)
    f = rng.standard_normal((size, n))
    f = np.exp(f - f.mean(1, keepdims=True))
    b = (ua * (la * f)[:, None, :]) @ np.swapaxes(ua, -1, -2)
    p = dg.displacement_parts(a, b)
    assert np.allclose(p["commuting"], p["d2"], rtol=1e-8) and np.allclose(p["rotating_eff"], 0, atol=1e-9) and np.allclose(p["level"], 0, atol=1e-9)
    assert np.allclose(dg.transport_rotation(a, b), np.eye(n), atol=1e-8)
    # the eigenvectors turned by a small rotation, eigenvalues kept: rotating only
    g = rng.standard_normal((size, n, n))
    rot = np.stack([_expm_skew(1e-3 * (x - x.T)) for x in g])
    b = rot @ a @ np.swapaxes(rot, -1, -2)
    p = dg.displacement_parts(a, b)
    assert (p["rotating"] / p["d2"]).min() > 0.999
    # directions drawn uniformly at one base point: the expected shares
    base = dg.random_spd(n, rng, 500.0)
    root = airm.sqrtm(base)
    om = 1e-3 * _goe_unit(rng, n, 4000)
    p = dg.displacement_parts(np.broadcast_to(base, om.shape), airm.sym(root @ airm.expm(om) @ root))
    dim = n * (n + 1) / 2
    assert abs(p["rotating"].mean() / p["d2"].mean() - (n - 1) / (n + 1)) < 0.01
    assert abs(p["level"].mean() / p["d2"].mean() - 1 / dim) < 0.005
    assert abs(p["rotating_eff"].mean() / p["d2"].mean() - dg.generic_rotating_eff_share(base)) < 0.01
    assert dg.generic_rotating_eff_share(base) < (n - 1) / (n + 1)


def _expm_skew(k, terms=20):
    out, term = np.eye(len(k)), np.eye(len(k))
    for j in range(1, terms):
        term = term @ k / j
        out = out + term
    return out


def test_generic_rotation_curve_matches_first_order(rng):
    n = 8
    base = dg.random_spd(n, rng, 1e3)
    cur = dg.generic_rotation_curve(base, np.array([0.01, 0.02]), 4000, rng)
    pred = 0.01 * np.sqrt(dg.generic_rotating_eff_share(base)) / (2 * np.sqrt(2 * n))
    assert abs(cur["size_rms"][0] / pred - 1) < 0.03
    assert abs(cur["size_rms"][1] / cur["size_rms"][0] - 2) < 0.02 and abs(cur["angle"][1] / cur["angle"][0] - 2) < 0.02
    # without the level direction the rotation at a given length is a little larger
    shp = dg.generic_rotation_curve(base, np.array([0.01]), 4000, rng, shape_only=True)
    assert 1.0 < shp["size_rms"][0] / cur["size_rms"][0] < 1.06


def test_split_half_recovers_the_signal_rotation(rng):
    """Two true covariances with a known rotation between them, each measured with noise many times: the
    cross-window minus same-window mean square of ||Q - I|| and the inner product of generators from disjoint
    halves both recover the true value."""
    n, m, reps = 6, 120, 3000
    a_true = dg.random_spd(n, rng, 200.0)
    root = airm.sqrtm(a_true)
    b_true = airm.sym(root @ airm.expm(0.8 * _goe_unit(rng, n, 1)[0]) @ root)
    true = float(((dg.transport_rotation(a_true, b_true) - np.eye(n)) ** 2).sum())
    ra = dg.synthetic_returns(np.broadcast_to(a_true, (reps, n, n)), m, rng)
    rb = dg.synthetic_returns(np.broadcast_to(b_true, (reps, n, n)), m, rng)
    a1, a2 = dg.split_half(ra)
    b1, b2 = dg.split_half(rb)
    size2 = lambda x, y: ((dg.transport_rotation(x, y) - np.eye(n)) ** 2).sum((-1, -2))
    cross = np.mean([size2(a1, b2).mean(), size2(a2, b1).mean(), size2(a1, b1).mean(), size2(a2, b2).mean()])
    same = 0.5 * (size2(a1, a2).mean() + size2(b1, b2).mean())
    assert same > true  # in this design the noise part is larger than the signal
    assert abs((cross - same) / true - 1) < 0.1
    k1, k2 = dg.skew_part(dg.transport_rotation(a1, b1)), dg.skew_part(dg.transport_rotation(a2, b2))
    assert abs((k1 * k2).sum((-1, -2)).mean() / true - 1) < 0.1
    # no true difference: both estimates are near zero against the noise level
    c1, c2 = dg.split_half(dg.synthetic_returns(np.broadcast_to(a_true, (reps, n, n)), m, rng))
    cross0 = np.mean([size2(a1, c2).mean(), size2(a2, c1).mean(), size2(a1, c1).mean(), size2(a2, c2).mean()])
    assert abs(cross0 - same) < 0.05 * same


def test_holonomy_rotation_small_triangle(rng):
    n = 5
    a = rand_spd(rng, 1, n)[0]
    r, ir = airm.sqrtm(a), airm.invsqrtm(a)
    u, v = 0.03 * _goe_unit(rng, n, 1)[0], 0.03 * _goe_unit(rng, n, 1)[0]
    b, c = airm.sym(r @ airm.expm(u) @ r), airm.sym(r @ airm.expm(v) @ r)
    h = dg.holonomy_rotation(a, b, c)
    assert np.allclose(h @ h.T, np.eye(n), atol=1e-9)
    k = dg.holonomy_small_triangle(a, b, c)
    assert np.allclose(k, (u @ v - v @ u) / 8, atol=1e-10)
    assert np.linalg.norm(dg.skew_part(h) - k) < 0.05 * np.linalg.norm(k)
    # the rotation acts on whitened vectors as the holonomy acts on tangent vectors
    w = dg.goe(n, 1, rng)[0]
    hv = dg.holonomy(a, b, c, r @ w @ r)
    assert np.allclose(ir @ hv @ ir, h @ w @ h.T, atol=1e-9)
    # commuting vertices: no holonomy
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    d1, d2, d3 = [(q * np.exp(rng.standard_normal(n))) @ q.T for _ in range(3)]
    assert np.allclose(dg.holonomy_rotation(d1, d2, d3), np.eye(n), atol=1e-8)


def test_frechet_means_batched_and_local_means(rng):
    x = rand_spd(rng, 40, 4)
    starts, means = dg.local_means(x, 8, 4)
    assert list(starts) == list(range(0, 33, 4))
    for s0, m in zip(starts, means):
        assert np.allclose(m, airm.frechet_mean(x[s0:s0 + 8]), atol=1e-7)
    ok = np.ones(40, bool)
    ok[[1, 2, 9, 17, 30, 31, 32]] = False
    bad = x.copy()
    bad[~ok] = 0.0  # the left-out matrices may be singular
    starts, means = dg.local_means(bad, 8, 4, ok)
    for s0, m in zip(starts, means):
        sel = ok[s0:s0 + 8]
        assert np.allclose(m, airm.frechet_mean(x[s0:s0 + 8][sel]), atol=1e-7)
    starts, pts = dg.local_means(x, 1, 2)
    assert np.array_equal(pts, x[::2])


def test_chart_defect_parts(rng):
    n, size = 5, 30
    base = rand_spd(rng, 1, n)[0]
    r = airm.sqrtm(base)
    u, v = 0.2 * _goe_unit(rng, n, size), 0.2 * _goe_unit(rng, n, size)
    a, b = airm.sym(r @ airm.expm(u) @ r), airm.sym(r @ airm.expm(v) @ r)
    p = dg.chart_defect_parts(a, b, base)
    assert np.allclose(p["chart"], np.sqrt(((u - v) ** 2).sum((-1, -2)))) and np.allclose(p["d"], airm.dist(a, b))
    # the eigenbasis form of the second-order term equals the commutator of the two logs
    assert np.allclose(p["predicted"] * 12 * p["d"] ** 2, dg.commutator_sq(u, v), rtol=1e-8)
    assert np.allclose(p["predicted"], p["rotating"] * p["gap2"] / 12 * p["chart"] ** 2 / p["d"] ** 2, rtol=1e-8)
    assert np.allclose(p["rel_defect"], p["predicted"], rtol=0.1)
    # a displacement along the level, or one that commutes with the midpoint: the chart is exact
    p = dg.chart_defect_parts(a, 1.7 * a, base)
    assert np.allclose(p["rel_defect"], 0, atol=1e-10) and np.allclose(p["level"], 1) and np.allclose(p["rotating"], 0, atol=1e-9)
    w, q = np.linalg.eigh(u)
    v2 = (q * (w + rng.standard_normal((size, n)))[:, None, :]) @ np.swapaxes(q, -1, -2)
    p = dg.chart_defect_parts(a, airm.sym(r @ airm.expm(v2) @ r), base)
    assert np.allclose(p["rel_defect"], 0, atol=1e-9) and np.allclose(p["rotating"], 0, atol=1e-9)


def test_spectral_parts(rng):
    n, size = 6, 200
    a, b = rand_spd(rng, size, n), rand_spd(rng, size, n)
    p, r = dg.spectral_parts(a, b), dg.spectral_parts(b, a)
    # the distance is at least the distance between the ordered log-spectra; the parts add up and are symmetric
    assert p["spectrum_excess"].max() < 1e-9
    assert np.allclose(p["level"] + p["commuting"] + p["rotating"], p["d2"])
    for key in ("level", "commuting", "rotating"):
        assert np.allclose(p[key], r[key], atol=1e-9)
    assert np.allclose(p["level"], dg.d2_parts(a, b)["level"])
    # common eigenvectors, eigenvalues in the same order: nothing rotates
    la, ua = np.linalg.eigh(a)
    f = np.sort(np.exp(rng.standard_normal((size, n))), axis=1)
    c = (ua * (la * f)[:, None, :]) @ np.swapaxes(ua, -1, -2)
    assert np.allclose(dg.spectral_parts(a, c)["rotating"], 0, atol=1e-9)
    # eigenvectors turned, eigenvalues kept: everything rotates
    q = np.linalg.qr(rng.standard_normal((size, n, n)))[0]
    p = dg.spectral_parts(a, q @ a @ np.swapaxes(q, -1, -2))
    assert np.allclose(p["rotating"], p["d2"]) and np.allclose(p["commuting"], 0, atol=1e-9)
    # a small displacement at a base point with distinct eigenvalues: the parts of displacement_parts
    base = np.diag(np.exp(np.arange(n) * 1.0))
    root = airm.sqrtm(base)
    om = 1e-3 * _goe_unit(rng, n, size)
    bb = airm.sym(root @ airm.expm(om) @ root)
    ps, pd = dg.spectral_parts(np.broadcast_to(base, bb.shape), bb), dg.displacement_parts(np.broadcast_to(base, bb.shape), bb)
    assert np.allclose(ps["rotating"], pd["rotating"], rtol=0.02, atol=1e-12) and np.allclose(ps["commuting"], pd["commuting"], rtol=0.02, atol=1e-12)


def test_frechet_means_batched_far_apart(rng):
    """Two matrices far apart: the mean is the geodesic midpoint (the undamped fixed-point iteration oscillates
    here); three and four matrices far apart: the gradient of the Frechet function vanishes at the result."""
    n = 18
    a = rand_spd(rng, 30, n, cond=1e5)
    b = rand_spd(rng, 30, n, cond=1e5)
    assert airm.dist(a, b).min() > 6
    r, ir = airm.sqrtm(a), airm.invsqrtm(a)
    mid = airm.sym(r @ airm.sqrtm(airm.sym(ir @ b @ ir)) @ r)
    m = dg.frechet_means_batched(np.stack([a, b], 1))
    assert airm.dist(m, mid).max() < 1e-6
    for k in (3, 4):
        x = rand_spd(rng, 20 * k, n, cond=1e5).reshape(20, k, n, n)
        m = dg.frechet_means_batched(x)
        im = airm.invsqrtm(m)
        g = airm.logm(airm.sym(im[:, None] @ x @ im[:, None])).mean(1)
        assert np.sqrt((g * g).sum((-1, -2))).max() < 1e-6
