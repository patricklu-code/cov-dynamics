"""Tests of the round-2 additions to spdcov.autoencoder: clean-target (noise2noise) fitting, the linear
baselines that use two noisy copies, moving the base point of a fitted model, trailing means, and the
test for a curved family. All on synthetic data with a known answer."""
import numpy as np
import pytest
import torch

from spdcov import airm
from spdcov import autoencoder as ae


def _random_spd(n, rng, spread=1.0):
    a = rng.normal(size=(n, n))
    q, _ = np.linalg.qr(a)
    return airm.sym((q * np.exp(spread * rng.normal(size=n))) @ q.T)


def _two_copies(rng, n=4000, p=20, noise_big=3.0):
    """Signal of rank 2 along the first two axes; independent noise in the two copies, large along axis 3."""
    s = np.zeros((n, p))
    s[:, :2] = rng.normal(size=(n, 2)) * np.array([1.5, 1.0])
    sd = np.full(p, 0.3)
    sd[2] = noise_big
    return s, s + rng.normal(size=(n, p)) * sd, s + rng.normal(size=(n, p)) * sd


def test_interleave_pairs_keeps_time_order():
    xa, xb = np.arange(6.0).reshape(3, 2), -np.arange(6.0).reshape(3, 2)
    x, y = ae.interleave_pairs(xa, xb)
    assert np.array_equal(x[0::2], xa) and np.array_equal(x[1::2], xb)
    assert np.array_equal(y[0::2], xb) and np.array_equal(y[1::2], xa)


def test_cross_pca_ignores_a_noise_direction_that_pca_picks():
    rng = np.random.default_rng(0)
    s, xa, xb = _two_copies(rng)
    pca = ae.TangentPCA.fit(np.concatenate([xa, xb]), 2)
    cp = ae.cross_pca(xa, xb, 2)
    # share of each fitted subspace inside the signal plane (axes 0 and 1): 2 = all of it
    inside = lambda comp: float((comp[:, :2] ** 2).sum())
    assert inside(pca.comp) < 1.2          # ordinary PCA takes the big noise axis
    assert inside(cp.dec) > 1.98           # the cross-covariance does not see it
    err = lambda f: float(((f(xa) - s) ** 2).sum(1).mean())
    assert err(cp) < 0.5 * err(lambda x: pca.decode(pca.encode(x)))
    # the Wiener gain can only help against the truth
    assert err(ae.cross_pca(xa, xb, 2, gain=True)) < err(cp)


def test_reduced_rank_is_the_best_linear_map_of_its_rank():
    rng = np.random.default_rng(1)
    s, xa, xb = _two_copies(rng, n=3000)
    x, y = ae.interleave_pairs(xa, xb)
    loss = lambda f: float(((f(x) - y) ** 2).sum(1).mean())
    full = ae.reduced_rank(x, y, None)
    xc, yc = x - x.mean(0), y - y.mean(0)
    w = np.linalg.lstsq(xc, yc, rcond=None)[0]
    assert np.allclose(full(x), y.mean(0) + xc @ w, atol=1e-8)
    r2 = ae.reduced_rank(x, y, 2)
    assert np.linalg.matrix_rank(r2.enc @ r2.dec, tol=1e-8) == 2
    for other in (ae.cross_pca(xa, xb, 2), ae.cross_pca(xa, xb, 2, gain=True), ae.TangentPCA.fit(x, 2)):
        f = other if callable(other) else (lambda v, _o=other: _o.decode(_o.encode(v)))
        assert loss(r2) <= loss(f) + 1e-9
    assert loss(full) <= loss(r2) + 1e-9
    assert loss(ae.reduced_rank(x, y, 20)) == pytest.approx(loss(full))
    # the penalty shrinks the map
    assert np.linalg.norm(ae.reduced_rank(x, y, 2, ridge=10.0).enc) < np.linalg.norm(r2.enc)
    code, chosen = ae.select_ridge(x, y, 2)
    assert chosen in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0) and loss(code) < 1.05 * loss(r2)


def test_error_against_the_other_copy_minus_noise_is_the_error_against_the_truth():
    rng = np.random.default_rng(2)
    s, xa, xb = _two_copies(rng, n=6000, noise_big=1.0)
    s2, ya, yb = _two_copies(rng, n=40000, noise_big=1.0)
    f = ae.reduced_rank(*ae.interleave_pairs(xa, xb), 2)
    sq = lambda u, v: ((u - v) ** 2).sum(1).mean()
    noise = 0.5 * sq(ya, yb)
    cross = 0.5 * (sq(f(ya), yb) + sq(f(yb), ya))        # both directions: the difference of the two noise sizes cancels
    truth = 0.5 * (sq(f(ya), s2) + sq(f(yb), s2))
    assert cross - noise == pytest.approx(truth, rel=0.1)
    # the identity map has exactly the noise as its distance to the truth
    assert sq(ya, yb) - noise == pytest.approx(0.5 * (sq(ya, s2) + sq(yb, s2)), rel=0.03)


def test_targets_equal_to_inputs_reproduce_the_plain_autoencoder():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 10))
    spec = ae.AESpec(latent=2, max_steps=60, patience=3)
    m1, i1 = ae.fit_autoencoder(x, None, spec, seed=0)
    m2, i2 = ae.fit_autoencoder(x, None, spec, seed=0, y=x.copy())
    assert i1["best_step"] == i2["best_step"]
    assert np.allclose(m1.decode(m1.encode(x)), m2.decode(m2.encode(x)))


def test_noise2noise_network_is_closer_to_the_truth_than_the_self_trained_one():
    rng = np.random.default_rng(4)
    n, p = 2500, 10
    t = rng.normal(size=n)
    s = np.zeros((n, p))
    s[:, 0], s[:, 1] = 1.5 * t, 0.8 * (t ** 2 - 1.0)     # a curve: no linear map of rank 1 fits it
    xa, xb = s + rng.normal(size=(n, p)), s + rng.normal(size=(n, p))
    cut = 2000
    spec = ae.AESpec(latent=4, max_steps=1500, patience=20, hidden=(64, 64))
    x, y = ae.interleave_pairs(xa[:cut], xb[:cut])
    n2n, _ = ae.fit_autoencoder(x, None, spec, seed=0, y=y)
    own, _ = ae.fit_autoencoder(x, None, spec, seed=0)
    err = lambda f: float(((f(xa[cut:]) - s[cut:]) ** 2).sum(1).mean())
    net = lambda m: (lambda v: m.decode(m.encode(v)))
    e_n2n, e_own = err(net(n2n)), err(net(own))
    assert e_n2n < 0.6 * e_own                      # the self-trained code of 4 numbers keeps noise
    # and the curve is found: better than the best linear map of rank 1 and of full rank
    assert e_n2n < err(ae.reduced_rank(x, y, 1)) and e_n2n < err(ae.reduced_rank(x, y, None))


def test_linear_start_from_a_function_and_dropout():
    rng = np.random.default_rng(5)
    s, xa, xb = _two_copies(rng, n=600, p=8)
    x, y = ae.interleave_pairs(xa, xb)
    seen = []

    def start(xr, yr):
        seen.append(len(xr))
        c = ae.reduced_rank(xr, yr, 2)
        return c.enc, c.dec

    spec = ae.AESpec(latent=2, linear_skip=True, pca_init=True, max_steps=0, refit=False)
    m, info = ae.fit_autoencoder(x, None, spec, seed=0, y=y, init=start)
    assert seen == [len(x) - int(round(0.15 * len(x)))]          # fitted on the rows before the validation block only
    ref = ae.reduced_rank(x[:seen[0]], y[:seen[0]], 2)
    assert np.allclose(m.decode(m.encode(x)), (x @ ref.enc) @ ref.dec, atol=1e-10)   # the network starts at the linear map
    d = ae.AESpec(latent=2, dropout=0.3, max_steps=40, patience=2)
    md, _ = ae.fit_autoencoder(x, None, d, seed=0, y=y)
    assert not md.training and np.array_equal(md.encode(x), md.encode(x))  # dropout is off after fitting
    assert any(isinstance(l, torch.nn.Dropout) for l in md.enc)


def test_frozen_linear_paths_stay_at_their_start():
    rng = np.random.default_rng(15)
    s, xa, xb = _two_copies(rng, n=400, p=8)
    x, y = ae.interleave_pairs(xa, xb)
    ref = ae.reduced_rank(x, y, 2)
    kw = dict(latent=2, linear_skip=True, pca_init=True)
    run = lambda spec: ae._train(x, None, None, None, spec, 0, 60, y, None, (ref.enc, ref.dec))[0]   # exactly 60 steps
    frozen, free = run(ae.AESpec(skip_lr_scale=0.0, **kw)), run(ae.AESpec(**kw))
    assert np.array_equal(frozen.enc_lin.weight.detach().numpy(), ref.enc.T)
    assert np.array_equal(frozen.dec_lin.weight.detach().numpy(), ref.dec.T)
    assert not np.allclose(free.enc_lin.weight.detach().numpy(), ref.enc.T)
    assert float(frozen.dec[-1].weight.abs().max()) > 0          # the nonlinear paths did train (last layers start at zero)


def test_transport_frame_is_exact_for_data_moved_along_the_geodesic():
    rng = np.random.default_rng(6)
    n = 5
    m_old, m_new = _random_spd(n, rng), _random_spd(n, rng)
    r_old = airm.sqrtm(m_old)
    u = 0.3 * airm.unvech(rng.normal(size=(50, n * (n + 1) // 2)))
    s = airm.sym(r_old @ airm.expm(u) @ r_old)                           # matrices around M_old with whitened logs u
    e = r_old @ airm.sqrtm(airm.sym(airm.invsqrtm(m_old) @ m_new @ airm.invsqrtm(m_old))) @ airm.invsqrtm(m_old)
    assert np.allclose(e @ m_old @ e.T, m_new, atol=1e-9)
    moved = airm.sym(e @ s @ e.T)                                        # the isometry that carries M_old to M_new
    x_old = ae.Chart.fit(m_old[None]).to_x(s)
    assert np.allclose(x_old, airm.vech(u), atol=1e-8)
    x_new = ae.Chart(m_new[None], airm.sqrtm(m_new)[None], airm.invsqrtm(m_new)[None], False).to_x(moved)
    a = ae.frame_matrix(m_old, m_new, "transport")
    assert np.allclose(a @ a.T, np.eye(n), atol=1e-9)                    # a rotation
    assert np.allclose(ae.apply_frame(x_new, a), x_old, atol=1e-8)      # the model sees exactly its old coordinates
    assert np.abs(x_new - x_old).max() > 1e-2                            # reusing the coordinates is a different thing
    assert np.abs(ae.apply_frame(x_new, ae.frame_matrix(m_old, m_new, "ambient")) - x_old).max() > 1e-2
    # consistent with airm.transport: a direction at M_old carried to M_new, in whitened coordinates
    v_old = r_old @ u[0] @ r_old
    v_new = airm.transport(m_old, m_new, v_old)
    r_inv = airm.invsqrtm(m_new)
    assert np.allclose(ae.apply_frame(airm.vech(u[:1]), a, inverse=True)[0], airm.vech(r_inv @ v_new @ r_inv), atol=1e-8)
    # all three frames agree when the mean only changes its level; transport and reuse agree whenever the
    # two means commute (the ambient frame does not: it is not an isometry)
    proj = lambda other, mode: ae.span_project(x_new, airm.vech(u[:3]), ae.frame_matrix(m_old, other, mode))
    for mode in ("transport", "ambient"):
        assert np.allclose(proj(2.5 * m_old, mode), proj(2.5 * m_old, "reuse"), atol=1e-8), mode
    commuting = airm.sym(m_old @ m_old)
    assert np.allclose(proj(commuting, "transport"), proj(commuting, "reuse"), atol=1e-8)
    assert not np.allclose(proj(commuting, "ambient"), proj(commuting, "reuse"), atol=1e-3)


def test_transport_keeps_the_error_of_a_fitted_pca_and_reuse_does_not():
    rng = np.random.default_rng(7)
    n, d = 5, 2
    p = n * (n + 1) // 2
    m_old, m_new = _random_spd(n, rng, 1.5), _random_spd(n, rng, 1.5)
    basis = np.linalg.qr(rng.normal(size=(p, d)))[0].T                    # the true family: d directions at M_old
    x_old = rng.normal(size=(400, d)) @ basis * 0.5 + 0.02 * rng.normal(size=(400, p))
    pca = ae.TangentPCA.fit(x_old, d)
    err_old = ((x_old - pca.decode(pca.encode(x_old))) ** 2).sum(1).mean()
    r_old = airm.sqrtm(m_old)
    s = airm.sym(r_old @ airm.expm(airm.unvech(x_old)) @ r_old)
    e = r_old @ airm.sqrtm(airm.sym(airm.invsqrtm(m_old) @ m_new @ airm.invsqrtm(m_old))) @ airm.invsqrtm(m_old)
    moved = airm.sym(e @ s @ e.T)
    x_new = ae.Chart(m_new[None], airm.sqrtm(m_new)[None], airm.invsqrtm(m_new)[None], False).to_x(moved)
    err = {}
    for mode in ("reuse", "ambient", "transport"):
        a = ae.frame_matrix(m_old, m_new, mode)
        back = ae.apply_frame(pca.decode(pca.encode(ae.apply_frame(x_new, a))), a, inverse=True)
        err[mode] = ((x_new - back) ** 2).sum(1).mean()
        if mode != "ambient":   # for an isometric frame the model in its frame is the projection onto the carried span
            assert np.allclose(back, ae.span_project(x_new, pca.comp, a) + ae.apply_frame((pca.mu - pca.mu @ pca.comp.T @ pca.comp)[None], a, inverse=True), atol=1e-8)
    assert err["transport"] == pytest.approx(err_old, rel=1e-6)
    assert err["reuse"] > 2 * err_old and err["ambient"] > 2 * err_old


def test_trailing_means_use_only_earlier_days():
    rng = np.random.default_rng(8)
    days, per_day, n = 14, 3, 3
    cov = np.stack([_random_spd(n, rng, 0.4) for _ in range(days * per_day)])
    day = np.repeat(np.arange(days), per_day)
    m, ok = ae.trailing_means(cov, day, n_days=4, min_days=2)
    assert not ok[:2].any() and ok[2:].all() and np.isnan(m[0]).all()
    assert np.allclose(m[9], airm.frechet_mean(cov[(day >= 5) & (day < 9)]), atol=1e-8)
    assert np.allclose(m[3], airm.frechet_mean(cov[day < 3]), atol=1e-8)
    changed = cov.copy()
    changed[day >= 9] = np.stack([_random_spd(n, rng, 0.4) for _ in range((day >= 9).sum())])   # replace day 9 and the future
    m2, _ = ae.trailing_means(changed, day, n_days=4, min_days=2)
    assert np.array_equal(m[2:10], m2[2:10])            # the mean used on day 9 does not see day 9
    assert not np.allclose(m[10], m2[10])
    m3, _ = ae.trailing_means(cov, day, n_days=4, min_days=2, every=3)
    assert np.array_equal(m3[2], m[2]) and np.array_equal(m3[3], m[2]) and np.array_equal(m3[5], m[5])


def test_curvature_r2_finds_a_curved_family_and_nothing_in_a_flat_one():
    rng = np.random.default_rng(9)
    n, p = 3000, 12
    z = rng.normal(size=(n, 2)) * np.array([2.0, 1.2])
    flat = np.zeros((n, p))
    flat[:, :2] = z
    curved = flat.copy()
    curved[:, 2] = 0.1 * (z[:, 0] ** 2 - 4.0)             # bends along the first score
    curved[:, 3] = 0.15 * z[:, 0] * z[:, 1]
    noise = 0.03 * rng.normal(size=(n, p))
    cut = 2000
    for x, low, high in ((flat + noise, -0.05, 0.02), (curved + noise, 0.9, 1.0)):
        pca = ae.TangentPCA.fit(x[:cut], 2)
        zs = pca.encode(x)
        r = x - pca.decode(zs)
        out = ae.curvature_r2(zs[:cut], r[:cut], zs[cut:], r[cut:])
        assert low < out["quadratic_new"] <= high
        assert abs(out["linear_fit"]) < 1e-3              # a PCA residual has no linear relation with its scores
        assert out["predict"](zs[cut:]).shape == r[cut:].shape
    assert np.array_equal(ae.product_features(np.array([[2.0, 3.0]])), np.array([[4.0, 6.0, 9.0]]))


def test_regulariser_targets_remove_what_they_say_and_do_not_look_ahead():
    from experiments import a12_targets as a12
    rng = np.random.default_rng(10)
    days, per_day, n = 36, 3, 3
    day, slot = np.repeat(np.arange(days), per_day), np.tile(np.arange(per_day), days)
    slot_shape = np.stack([_random_spd(n, rng, 0.5) for _ in range(per_day)])
    cov = np.stack([airm.sym(airm.sqrtm(slot_shape[s]) @ _random_spd(n, rng, 0.3) @ airm.sqrtm(slot_shape[s])) * np.exp(0.05 * d) for d, s in zip(day, slot)])
    train = np.flatnonzero((day >= a12.TRAIL_DAYS) & (day < 30))
    tm = a12.target_matrices(cov, slot, day, train, per_day)
    assert set(tm) == set(a12.TARGETS)
    # time of day: after the transport every slot has the common Frechet mean
    common = airm.frechet_mean(cov[train])
    for j in range(per_day):
        assert np.allclose(airm.frechet_mean(tm["slot"][train[slot[train] == j]]), common, atol=1e-7)
    # level: unit determinant; the trailing target exists from day TRAIL_DAYS on
    for k in ("slot_ud", "slot_ud_trail", "slot_ud_multi"):
        ok = np.isfinite(tm[k]).all((1, 2))
        assert np.allclose(np.linalg.det(tm[k][ok]), 1.0, atol=1e-9)
    assert np.array_equal(np.isfinite(tm["slot_ud_trail"]).all((1, 2)), day >= a12.TRAIL_DAYS)
    # the trend exp(0.05 d) is gone from the trailing target even before the determinant is fixed: its level does not grow
    # (checked through the multi target, which keeps the level: it does grow there)
    lev = np.linalg.slogdet(tm["multi"])[1]
    assert np.polyfit(day, lev, 1)[0] > 0.1
    # no lookahead: replacing day 32 and later leaves every earlier row unchanged
    changed = cov.copy()
    changed[day >= 32] = np.stack([_random_spd(n, rng, 0.3) for _ in range((day >= 32).sum())])
    tm2 = a12.target_matrices(changed, slot, day, train, per_day)
    before = day < 32
    for k in tm:
        assert np.array_equal(tm[k][before], tm2[k][before], equal_nan=True), k
        assert not np.allclose(tm[k][~before], tm2[k][~before]), k


def test_denoiser_forecast_pieces_use_only_the_past():
    """The noise2noise forecast of a window is a function of the previous window's matrix and of training rows."""
    rng = np.random.default_rng(11)
    n, t = 3, 120
    truth = np.stack([_random_spd(n, rng, 0.3) for _ in range(t)])
    draw = lambda: np.stack([airm.sym(airm.sqrtm(s) @ _random_spd(n, rng, 0.15) @ airm.sqrtm(s)) for s in truth])
    ha, hb, full = draw(), draw(), draw()
    slot = np.zeros(t, int)
    tr, te = np.arange(80), np.arange(80, 120)

    def forecast(full_series):
        chart = ae.Chart.fit(np.concatenate([ha[tr], hb[tr]]), np.concatenate([slot[tr], slot[tr]]), True)
        f, _ = ae.select_ridge(*ae.interleave_pairs(chart.to_x(ha[tr], slot[tr]), chart.to_x(hb[tr], slot[tr])), None)
        return chart.from_x(f(chart.to_x(full_series[te - 1], slot[te - 1])), slot[te])

    base = forecast(full)
    shuffled = full.copy()
    shuffled[100:] = full[100:][::-1]                       # the future from window 100 on is reordered
    again = forecast(shuffled)
    assert np.array_equal(base[:21], again[:21])            # forecasts of windows 80..100 use windows 79..99
    assert not np.allclose(base[21:], again[21:])
    assert (np.linalg.eigvalsh(base)[:, 0] > 0).all()


def test_linear_start_with_its_constant_is_the_linear_map():
    rng = np.random.default_rng(16)
    s, xa, xb = _two_copies(rng, n=300, p=8)
    x, y = ae.interleave_pairs(xa + 0.7, xb + 0.7)                # rows that are not centred
    code = ae.reduced_rank(x, y, 2)
    spec = ae.AESpec(latent=2, linear_skip=True, pca_init=True)
    with_c, _ = ae._train(x, None, None, None, spec, 0, 0, y, None, ae.linear_start(code))
    without, _ = ae._train(x, None, None, None, spec, 0, 0, y, None, (code.enc, code.dec))
    assert np.allclose(with_c.decode(with_c.encode(x)), code(x), atol=1e-10)
    assert not np.allclose(without.decode(without.encode(x)), code(x), atol=1e-3)
    # a function returning the three parts is accepted as well, and is called on the rows of the run
    m, _ = ae._train(x[:400], None, None, None, spec, 0, 0, y[:400], None, lambda xr, yr: ae.linear_start(ae.reduced_rank(xr, yr, 2)))
    ref = ae.reduced_rank(x[:400], y[:400], 2)
    assert np.allclose(m.decode(m.encode(x)), ref(x), atol=1e-10)
