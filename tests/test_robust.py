"""Tests of spdcov.robust: the spectral filter (equivariance, no lookahead, reductions to known smoothers, the
transported memory), recovery on synthetic data with known truth (spikes of one asset, a break), the pivotal noise
calibration, the scale factor and the model classes."""
import numpy as np
import pytest

from experiments import r3_rob_models as frozen
from spdcov import airm
from spdcov import riem_round2 as r2
from spdcov import robust as rb
from spdcov.evaluate import loss_qlike
from spdcov.riem_models import Ctx

from tests.test_riem_models import congr, make_folds, noisy_series, rand_spd

EQUIV_TOL = 1e-8


def rel_dist(a, b):
    """Affine-invariant distance between two sets of matrices (max over the set)."""
    return float(np.max(airm.dist(a, b)))


def rand_gl(rng, n, cond=30.0):
    u = np.linalg.qr(rng.standard_normal((n, n)))[0]
    v = np.linalg.qr(rng.standard_normal((n, n)))[0]
    return (u * np.exp(rng.uniform(0, np.log(cond), n))) @ v.T


SPECS = {
    "geo": dict(spec=dict(p=0.0, psi="none"), par=dict(aL=[0.5, 0.3], aS=[0.2, 0.3])),
    "clip": dict(spec=dict(p=0.0, psi="clip"), par=dict(aL=[0.5], aS=[0.2], c=[2.5])),
    "clip1": dict(spec=dict(p=0.0, psi="clip", one_sided=True), par=dict(aL=[0.5], aS=[0.2], c=[2.5])),
    "norm": dict(spec=dict(p=0.0, psi="norm"), par=dict(aL=[0.5], aS=[0.2], c=[1.2])),
    "F": dict(spec=dict(p=1.0, split=False, psi="F"), par=dict(aS=[0.2], c=[0.3])),
    "t": dict(spec=dict(p=1.0, split=False, psi="t"), par=dict(aS=[0.2], c=[0.3])),
    "p05": dict(spec=dict(p=0.5, split=True, psi="clip"), par=dict(aL=[0.5], aS=[0.2], c=[3.0])),
    "cos": dict(spec=dict(p=0.0, psi="clip", adapt="cos"), par=dict(aL=[0.4], aS=[0.2], c=[3.0], eta=[0.5], leak=[0.9], beta=[0.5])),
    "edge": dict(spec=dict(p=0.0, psi="clip"), par=dict(aL=[0.5], aS=[0.1], c=[6.0], aE=[0.4], tau=[1.5])),
    "mem": dict(spec=dict(p=0.0, psi="clip"), par=dict(aL=[0.6], aS=[0.3], c=[3.0], b=[-0.5], beta=[0.2])),
    "mem_cos": dict(spec=dict(p=0.5, psi="clip", adapt="cos"), par=dict(aL=[0.6], aS=[0.3], c=[3.0], b=[-0.5], beta=[0.3], eta=[0.5], leak=[0.9])),
    "cusum": dict(spec=dict(p=0.0, psi="clip", adapt="cusum"), par=dict(aL=[0.4], aS=[0.2], c=[3.0], eta=[1.0], leak=[0.9], beta=[1.0], k0=[0.1])),
}


@pytest.fixture(scope="module")
def series():
    cov, slot, day = noisy_series(days=60, per_day=3, n=4, m=30, seed=5)
    return cov, slot, day


# ------------------------------------------------------------------------------------------ the filter itself

@pytest.mark.parametrize("name", list(SPECS))
def test_filter_is_equivariant_under_random_invertible_maps(series, name):
    cov = series[0].copy()
    cov[77, 1, 1] *= 400.0                                     # one extreme window so that the clipping is active
    cov[77] = airm.sym(cov[77])
    rng = np.random.default_rng(11)
    g = rand_gl(rng, 4)
    s = SPECS[name]
    a = rb.spectral_filter(cov, s["par"], states=False, **s["spec"])
    b = rb.spectral_filter(congr(g, cov), s["par"], states=False, **s["spec"])
    assert np.abs(a["ell"] - b["ell"]).max() < EQUIV_TOL       # the invariants are the same
    sa, sb = rb.state_sigma(a["state"]), rb.state_sigma(b["state"])
    assert rel_dist(congr(g, sa), sb) < EQUIV_TOL              # the state transforms with the data
    if name in ("clip", "norm", "clip1"):
        assert a["nclip"].sum() > 0
        assert np.array_equal(a["nclip"], b["nclip"])


@pytest.mark.parametrize("name", list(SPECS))
def test_filter_has_no_lookahead(series, name):
    cov = series[0]
    s = SPECS[name]
    par = {k: v[:1] for k, v in s["par"].items()}
    t0 = 100
    other = cov.copy()
    rng = np.random.default_rng(1)
    other[t0:] = rand_spd(rng, len(cov) - t0, n=4) * 1e-3
    a = rb.spectral_filter(cov, par, states=True, **s["spec"])
    b = rb.spectral_filter(other, par, states=True, **s["spec"])
    assert np.array_equal(a["sigma"][: t0 + 1], b["sigma"][: t0 + 1])      # sigma[t] uses z[:t]
    assert not np.allclose(a["sigma"][t0 + 1], b["sigma"][t0 + 1])
    for k in ("s", "mult", "g"):
        assert np.array_equal(a[k][:, :t0], b[k][:, :t0])


def test_states_factor_and_continuation(series):
    cov = series[0]
    s = SPECS["cos"]
    full = rb.spectral_filter(cov, s["par"], states=True, **s["spec"])
    assert rel_dist(rb.state_sigma(full["state"])[0], full["sigma_next"]) < 1e-9
    assert np.abs(rb.whitened_logeig(full["sigma"], cov) - full["ell"][0]).max() < 1e-9
    first = rb.spectral_filter(cov[:90], s["par"], states=True, **s["spec"])
    rest = rb.spectral_filter(cov[90:], s["par"], states=True, start=first["state"], **s["spec"])
    assert np.abs(np.concatenate([first["sigma"], rest["sigma"]]) - full["sigma"]).max() < 1e-12 * np.abs(full["sigma"]).max() * 1e3
    assert np.allclose(np.concatenate([first["ell"], rest["ell"]], 1), full["ell"], atol=1e-10)


def test_reductions_to_known_smoothers(series):
    cov = series[0]
    a = 0.3
    # additive retraction, nothing clipped: the arithmetic EWMA
    r = rb.spectral_filter(cov, dict(aS=[a]), p=1.0, split=False, psi="none", states=True)
    m = cov[0].copy()
    for t in range(len(cov)):
        assert np.allclose(r["sigma"][t], m, rtol=1e-9, atol=0)
        m = (1 - a) * m + a * cov[t]
    # geodesic step with one gain: the recursive affine-invariant mean
    r = rb.spectral_filter(cov, dict(aL=[a], aS=[a]), p=0.0, psi="none", states=True)
    m = cov[0].copy()
    for t in range(len(cov)):
        assert rel_dist(r["sigma"][t], m) < 1e-9
        m = airm.geodesic(m, cov[t], a)
    # level and shape gains: the step is aL * trace part + aS * trace-free part of Log
    aL, aS = 0.6, 0.15
    r = rb.spectral_filter(cov, dict(aL=[aL], aS=[aS]), p=0.0, psi="none", states=True)
    m = cov[0].copy()
    n = cov.shape[-1]
    for t in range(40):
        assert rel_dist(r["sigma"][t], m) < 1e-9
        root, iroot = airm.sqrtm(m), airm.invsqrtm(m)
        w = airm.logm(airm.sym(iroot @ cov[t] @ iroot))
        tr = np.trace(w) / n * np.eye(n)
        m = airm.sym(root @ airm.expm(aL * tr + aS * (w - tr)) @ root)
    # a clip that never binds changes nothing; the F weight with c -> 0 is the plain additive update
    r0 = rb.spectral_filter(cov, dict(aL=[aL], aS=[aS], c=[np.inf]), p=0.0, psi="clip")
    r1 = rb.spectral_filter(cov, dict(aL=[aL], aS=[aS], c=[1e6]), p=0.0, psi="clip")
    assert np.array_equal(r0["ell"], r1["ell"]) and r1["nclip"].sum() == 0
    r2_ = rb.spectral_filter(cov, dict(aS=[a], c=[0.0]), p=1.0, split=False, psi="F")
    r3 = rb.spectral_filter(cov, dict(aS=[a]), p=1.0, split=False, psi="none")
    assert np.allclose(r2_["ell"], r3["ell"], atol=1e-12)


def test_memory_is_parallel_transport_along_the_state_path(series):
    """beta = 1: g_t is the cosine in the metric at Sigma_t between Log_{Sigma_t}(z_t) and the transport of
    Log_{Sigma_{t-1}}(z_{t-1}) along the geodesic from Sigma_{t-1} to Sigma_t."""
    cov = series[0][:40]
    par = dict(aL=[0.5], aS=[0.25], eta=[0.0], beta=[1.0])
    r = rb.spectral_filter(cov, par, p=0.0, psi="none", adapt="cos", states=True)
    sig = r["sigma"]
    for t in range(2, 40):
        v_prev = airm.log(sig[t - 1], cov[t - 1])
        v_now = airm.log(sig[t], cov[t])
        moved = airm.transport(sig[t - 1], sig[t], v_prev)
        ir = airm.invsqrtm(sig[t])
        a, b = ir @ v_now @ ir, ir @ moved @ ir
        cos = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
        assert abs(cos - r["g"][0, t]) < 1e-8


def test_memory_term_gives_the_two_rate_response():
    """Commuting matrices (diagonal): the filter with memory is, per coordinate of the log, the scalar recursion
    x+ = x + a e + a b m, m+ = (1 - beta) m + beta e; a single innovation moves the state by a at once and by
    a (1 + b) in the long run. With b = 0 the second eigendecomposition is skipped and the result is the same."""
    rng = np.random.default_rng(3)
    T, n = 80, 3
    y = rng.standard_normal((T, n)) * 0.5
    z = np.zeros((T, n, n))
    z[:, np.arange(n), np.arange(n)] = np.exp(y)
    a, b, beta = 0.4, -0.6, 0.25
    r = rb.spectral_filter(z, dict(aL=[a], aS=[a], b=[b], beta=[beta]), p=0.0, psi="none", init=np.eye(n), states=True)
    x, m = np.zeros(n), np.zeros(n)
    for t in range(T):
        assert np.allclose(np.log(np.diag(r["sigma"][t])), x, atol=1e-10)
        assert np.abs(r["sigma"][t] - np.diag(np.diag(r["sigma"][t]))).max() < 1e-10
        e = y[t] - x
        x = x + a * e + a * b * m
        m = (1 - beta) * m + beta * e
    # impulse response: one innovation, then measurements equal to the state
    x, m, resp = 0.0, 0.0, []
    for t in range(200):
        e = 1.0 if t == 0 else 0.0
        x, m = x + a * e + a * b * m, (1 - beta) * m + beta * e
        resp.append(x)
    assert resp[0] == a and abs(resp[-1] - a * (1 + b)) < 1e-12
    cov = noisy_series(days=30, per_day=3, n=4, m=30, seed=5)[0]
    r0 = rb.spectral_filter(cov, dict(aL=[0.5], aS=[0.2], b=[0.0, -0.3], beta=[0.3]), p=0.0, psi="none")
    r1 = rb.spectral_filter(cov, dict(aL=[0.5], aS=[0.2]), p=0.0, psi="none")
    assert np.abs(r0["ell"][0] - r1["ell"][0]).max() < 1e-9
    assert np.abs(r0["ell"][1] - r1["ell"][0]).max() > 1e-3


def test_cleaned_series(series):
    """clean=True returns the measurement as the update saw it: the same matrix wherever nothing is clipped, the
    spike cut where it is; equivariant; causal."""
    cov = series[0].copy()
    cov[77, 1, 1] *= 900.0                                     # a jump of asset 1 alone (an additive rank-one term)
    par = dict(aL=[0.5], aS=[0.2], c=[4.0])
    r = rb.spectral_filter(cov, par, p=0.0, psi="clip", clean=True)
    hit = r["nclip"][0] > 0
    assert hit[77] and hit.sum() <= 3
    assert rel_dist(r["cleaned"][~hit], cov[~hit]) < 1e-9
    assert r["cleaned"][77, 1, 1] < 0.2 * cov[77, 1, 1]
    others = [0, 2, 3]
    assert np.allclose(np.diag(r["cleaned"][77])[others], np.diag(cov[77])[others], rtol=0.05)
    g = rand_gl(np.random.default_rng(4), 4)
    r2_ = rb.spectral_filter(congr(g, cov), par, p=0.0, psi="clip", clean=True)
    assert rel_dist(congr(g, r["cleaned"]), r2_["cleaned"]) < EQUIV_TOL
    other = cov.copy()
    other[100:] *= 3.0
    r3 = rb.spectral_filter(other, par, p=0.0, psi="clip", clean=True)
    assert np.array_equal(r3["cleaned"][:100], r["cleaned"][:100])


def test_trimmed_and_weighted_selection_mean():
    loss = np.array([[1.0, 1.0, 50.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
    assert np.allclose(rb.trimmed_mean(loss, 0.0), [13.25, 2.0])
    assert np.allclose(rb.trimmed_mean(loss, 0.25), [1.0, 2.0])
    w = np.array([0.0, 0.0, 1.0, 1.0])
    assert np.allclose(rb.trimmed_mean(loss, 0.0, w), [25.5, 2.0])


def test_stein_loss_and_scale_from_ell(series):
    cov = series[0]
    r = rb.spectral_filter(cov, dict(aL=[0.5], aS=[0.2], c=[3.0]), states=True)
    assert np.allclose(rb.stein_from_ell(r["ell"][0])[1:], loss_qlike(r["sigma"][1:], cov[1:]), atol=1e-8)
    k = 1.37
    assert np.allclose(rb.stein_from_ell(r["ell"][0], k)[1:], loss_qlike(k * r["sigma"][1:], cov[1:]), atol=1e-8)
    rho = rb.rho_from_ell(r["ell"][0])
    assert np.allclose(rho[1:], np.trace(np.linalg.solve(r["sigma"][1:], cov[1:]), axis1=1, axis2=2) / 4)
    assert (rb.rho_from_ell(r["ell"][0], r["s"][0], 1.0) <= rho + 1e-12).all()
    # the online mean is causal and is the weighted mean it says it is
    x = np.random.default_rng(0).uniform(0.5, 2.0, 50)
    m = rb.online_mean(x, 7.0)
    lam = 0.5 ** (1 / 7.0)
    for t in (1, 2, 10, 49):
        w = lam ** np.arange(t)[::-1]
        assert abs(m[t] - (w * x[:t]).sum() / w.sum()) < 1e-12
    y = x.copy()
    y[30:] = 9.0
    assert np.array_equal(rb.online_mean(y, 7.0)[:31], m[:31])


# ------------------------------------------------------------------------------------------ synthetic truth

def _truth(n, seed, cond=20.0):
    return rand_spd(np.random.default_rng(seed), n=n, cond=cond)


def test_recovery_constant_covariance_with_single_asset_spikes():
    """Constant truth, Wishart noise, the variance of one asset multiplied by 1000 in 1% of the windows. The
    clipped filter stays as close to the truth as on clean data; the plain filter does not."""
    n, m, T = 8, 60, 1500
    rng = np.random.default_rng(3)
    sigma = _truth(n, 1)
    clean = rb.simulate_measurements(np.broadcast_to(sigma, (T, n, n)), m, rng)
    spiked = clean.copy()
    when = np.sort(rng.choice(np.arange(200, T), 15, replace=False))
    asset = rng.integers(0, n, len(when))
    for t, i in zip(when, asset):
        d = np.ones(n)
        d[i] = np.sqrt(1000.0)
        spiked[t] = spiked[t] * np.outer(d, d)
    par = dict(aL=[0.1, 0.1], aS=[0.1, 0.1], c=[np.inf, 4.0])
    rc = rb.spectral_filter(clean, par, p=0.0, psi="clip", init=sigma)
    rs = rb.spectral_filter(spiked, par, p=0.0, psi="clip", init=sigma)
    after = np.unique(np.concatenate([when + k for k in range(1, 6)]))        # the five windows after a spike
    after = after[after < T]

    def path_err(z, par, **spec):
        r = rb.spectral_filter(z, par, init=sigma, states=True, **spec)
        return airm.dist(np.broadcast_to(sigma, (T, n, n)), r["sigma"])

    geo = dict(p=0.0, psi="clip")
    plain, clip = dict(aL=[0.1], aS=[0.1], c=[np.inf]), dict(aL=[0.1], aS=[0.1], c=[4.0])
    floor = path_err(clean, plain, **geo)[200:].mean()
    assert abs(path_err(clean, clip, **geo)[200:].mean() / floor - 1) < 0.02      # nothing lost on clean data
    assert path_err(spiked, clip, **geo)[after].mean() < 1.15 * floor            # a spike costs little with the clip
    assert path_err(spiked, plain, **geo)[after].mean() > 1.6 * floor            # and a lot without it
    assert path_err(spiked, clip, **geo)[200:].mean() < 1.03 * floor
    # the additive (arithmetic) update is hit much harder; the matrix-F weight protects it
    add = dict(p=1.0, split=False)
    e_add = path_err(spiked, dict(aS=[0.1]), psi="none", **add)
    e_f = path_err(spiked, dict(aS=[0.1], c=[0.25]), psi="F", **add)
    assert e_add[after].mean() > 8 * floor
    assert e_f[after].mean() < 0.25 * e_add[after].mean()
    # the clip fires on the spike windows and (almost) nowhere else
    fired = np.flatnonzero(rs["nclip"][1] > 0)
    assert set(when) <= set(fired)
    assert len(fired) <= len(when) + 0.005 * T
    assert (rc["nclip"][1] > 0).mean() < 0.005
    # only one direction is cut on a spike window
    assert (rs["nclip"][1][when] == 1).mean() > 0.9
    # the Huber weight on the whole matrix also fires there (it shrinks every direction of the window)
    rn = rb.spectral_filter(spiked, dict(aL=[0.1], aS=[0.1], c=[1.5]), p=0.0, psi="norm", init=sigma)
    assert (rn["nclip"][0][when] > 0).all()


def test_recovery_after_a_break_adaptive_gain_is_faster():
    """The truth jumps once. The adaptive gain reaches the new truth sooner than the fixed gain it starts from,
    and costs little while nothing happens."""
    n, m, T, t0 = 8, 60, 900, 500
    rng = np.random.default_rng(4)
    s0, s1 = _truth(n, 1), _truth(n, 2, cond=60.0) * 2.0
    truth = np.concatenate([np.broadcast_to(s0, (t0, n, n)), np.broadcast_to(s1, (T - t0, n, n))])
    z = rb.simulate_measurements(truth, m, rng)
    base = dict(aL=[0.06], aS=[0.06])
    fixed = rb.spectral_filter(z, base, p=0.0, psi="none", init=s0, states=True)
    adap = rb.spectral_filter(z, dict(base, eta=[1.5], leak=[0.9], beta=[0.3]), p=0.0, psi="none", adapt="cos", init=s0, states=True)
    ef, ea = airm.dist(truth, fixed["sigma"]), airm.dist(truth, adap["sigma"])
    floor = ef[300:t0].mean()

    def response(e):                                           # windows until the error is within 1.5 x the floor
        return int(np.argmax(e[t0 + 1:] < 1.5 * floor))

    assert response(ea) < 0.6 * response(ef)
    assert ea[300:t0].mean() < 1.25 * floor
    assert adap["mult"][0, t0 + 2: t0 + 12].mean() > 1.5 * adap["mult"][0, 300:t0].mean()
    assert abs(adap["g"][0, 300:t0].mean()) < 0.1              # no systematic agreement before the break


# ------------------------------------------------------------------------------------------ noise calibration

def test_noise_distribution_is_pivotal():
    """The eigenvalues of Sigma^-1 S for S a Wishart measurement do not depend on Sigma: exactly, with the same
    normal draws; and the simulated null tables agree for two very different Sigma."""
    n, m = 6, 40
    rng = np.random.default_rng(0)
    s_a, g = rb.simulate_measurements(np.broadcast_to(np.eye(n), (50, n, n)), m, rng, return_normals=True)
    sig = rand_spd(np.random.default_rng(9), n=n, cond=1e4)
    w, q = np.linalg.eigh(sig)
    x = g @ ((q * np.sqrt(w)) @ q.T)
    s_b = np.swapaxes(x, 1, 2) @ x / m
    la = rb.whitened_logeig(np.eye(n), s_a)
    lb = rb.whitened_logeig(sig, s_b)
    assert np.abs(la - lb).max() < 1e-8
    t0 = rb.wishart_null(n, m, reps=4000, seed=1)
    t1 = rb.wishart_null(n, m, reps=4000, seed=1, sigma=sig)
    assert np.abs(t0["ell_mean"] - t1["ell_mean"]).max() < 1e-8
    assert abs(t0["d2_mean"] / (n * (n + 1) / m) - 1) < 0.25   # first-order value n (n + 1) / m against the truth
    h = rb.wishart_null(n, m, reps=4000, seed=2, halves=True)
    assert abs(h["d2_mean"] / (2 * n * (n + 1) / m) - 1) < 0.25
    assert abs(float(np.mean(rb.effective_m(h["d2_mean"], n))) / (2 * m) - 1) < 0.25   # two halves of a 2m window


@pytest.mark.parametrize("n,m", [(6, 35), (18, 70), (18, 280)])
def test_clip_threshold_is_quiet_under_pure_noise(n, m):
    """Under pure sampling noise a threshold of 4 running scales is exceeded upwards in fewer than 1 window in 500
    and a threshold of 5 never in 4000 windows, whatever n and m."""
    t = rb.wishart_null(n, m, reps=4000, seed=3)
    assert t["p_up"][4.0] < 0.002
    assert t["p_up"][5.0] == 0.0
    assert 1.2 < t["up_q"][0.5] < 3.0


def test_relative_noise_and_spectral_mean():
    n, m, T = 5, 40, 400
    rng = np.random.default_rng(5)
    sigma = _truth(n, 3)
    mm = np.where(np.arange(T) % 2 == 0, m, 4 * m)             # every other window has four times the returns
    a = np.stack([rb.simulate_measurements(sigma, int(k) // 2, rng) for k in mm])
    b = np.stack([rb.simulate_measurements(sigma, int(k) // 2, rng) for k in mm])
    rn = rb.relative_noise(a, b)
    assert 2.5 < np.median(rn[0::2]) / np.median(rn[1::2]) < 6.0
    assert abs(np.median(rn) - 1) < 0.5
    x = rb.simulate_measurements(np.broadcast_to(sigma, (T, n, n)), m, rng)
    assert rel_dist(rb.spectral_mean(x), airm.frechet_mean(x)) < 1e-9
    y = x.copy()
    y[::40, 2, :] *= 30.0
    y[::40, :, 2] *= 30.0
    d_plain = airm.dist(airm.frechet_mean(y), airm.frechet_mean(x))
    d_rob = airm.dist(rb.spectral_mean(y, 3.0), airm.frechet_mean(x))
    assert d_rob < 0.5 * d_plain
    g = rand_gl(np.random.default_rng(2), n)
    assert rel_dist(congr(g, rb.spectral_mean(y, 3.0)), rb.spectral_mean(congr(g, y), 3.0)) < EQUIV_TOL


# ------------------------------------------------------------------------------------------ model classes

def models():
    grid = {"aL": (0.3, 0.6), "aS": (0.1, 0.3), "c": (3.0, np.inf)}
    slow = rb.FilterModel(dict(p=0.0, psi="clip"), {"a": (0.05,), "c": (4.0,)})
    fast = rb.FilterModel(dict(p=0.0, psi="clip"), {"a": (0.4,), "c": (4.0,)})
    x = lambda m: r2.Aligned(m, r2.make_labels_slot(20), "frtw", stretch=True, tag="slot_min")
    return {
        "clip": x(rb.FilterModel(dict(p=0.0, psi="clip"), grid, hl_days=(5, 20), caps=(np.inf, 4.0))),
        "clip_train": x(rb.FilterModel(dict(p=0.0, psi="clip"), grid, hl_days=(5, 20), select="train", trim=0.01)),
        "gasF": x(rb.FilterModel(dict(p=1.0, split=False, psi="F"), {"aS": (0.1, 0.3), "c": (0.0, 0.2)}, hl_days=(5, 20))),
        "cos": x(rb.FilterModel(dict(p=0.0, psi="clip", adapt="cos"), {"a": (0.2,), "c": (4.0,), "eta": (0.0, 1.0), "leak": (0.9,), "beta": (0.5,)}, hl_days=(20,))),
        "mem_disc": x(rb.FilterModel(dict(p=0.0, psi="clip"), {"aL": (0.3, 0.6), "aS": (0.1, 0.3), "c": (4.0,), "b": (0.0, -0.5), "beta": (0.3,),
                                                              "aE": (0.0, 0.3)}, hl_days=(5, 20), select="disc")),
        "bank": x(rb.BankModel((1.0, 0.3, 0.06), c=(4.0, np.inf), disc_days=(20.0, np.inf), hl_days=(5, 20), caps=(np.inf, 4.0))),
        "bank_clean": x(rb.BankModel((0.5, 0.1), c=(8.0,), identity=True, split=False, target="clean", c_fit=(3.0, 6.0), hl_days=(20,))),
        "bank_ls": x(rb.BankModel((1.0, 0.3, 0.06), target="ls", hl_days=(5, 20), caps=(4.0,), bias_days=30.0, p=1.0)),
        "bank_kshape": x(rb.BankModel((1.0, 0.3, 0.06), target="ls", hl_days=(20,), kshape=(0.0, 0.5, 1.0), kshape_hl_days=15.0,
                                      first_window=(0,))),
        "bank_kshape_clean": x(rb.BankModel((1.0, 0.3, 0.06), target="ls", hl_days=(20,), kshape=(1.0,), kshape_hl_days=15.0, kshape_clean=4.0)),
        "bank_kslot": x(rb.BankModel((1.0, 0.3, 0.06), target="ls", hl_days=(20,), kshape=(0.0, 1.0), kshape_hl_days=np.inf, kshape_clean=6.0,
                                     kshape_slot=True, kshape_prior=5.0)),
        "bank_klead": x(rb.BankModel((1.0, 0.3, 0.06), target="ls", hl_days=(20,), kshape=(1.0,), kshape_hl_days=60.0,
                                     kshape_clean=(3.0, np.inf), kshape_slot=True, kshape_prior=5.0)),
        "bank_p05": x(rb.BankModel((1.0, 0.3, 0.06), target="ls", hl_days=(20,), p=0.5)),
        "bank_agree": x(rb.BankModel((1.0, 0.3, 0.06), target="ls", hl_days=(20,), agree={"beta": 0.3, "hl": 3.0, "on": (0, 1)},
                                     precision={"rnoise": np.exp(0.3 * np.sin(np.arange(390.0))), "on": (0,)})),
        "mix": x(rb.MixModel(slow, fast, "fixed", w0=(0.0, 0.5, 1.0), hl_days=(20,))),
        "switch": x(rb.MixModel(slow, fast, "switch", taus=(2.0, 10.0), biases=(0.0,), hl_days=(20,))),
        **{"cand_" + k: v for k, v in frozen.candidates(3).items()},        # the models that went to validation
    }


def test_frozen_list():
    """The frozen script writes at most two models, named r3_rob_<x>, which are two of the validated candidates."""
    for per_day in (1, 2, 8):
        fin = frozen.final(per_day)
        assert 1 <= len(fin) <= 2 and all(k.startswith("r3_rob_") for k in fin) and set(fin) == set(frozen.FINAL_TEXT)
        cand = frozen.candidates(per_day)
        assert len(cand) == 4
        for m in fin.values():
            assert any(repr(vars(m.base)) == repr(vars(c.base)) for c in cand.values())


def test_frozen_models_run_on_daily_series_of_another_size():
    """Nothing in the candidates is tied to the number of assets or of windows per day."""
    for n, per_day, days in ((2, 1, 150), (7, 1, 150), (3, 5, 110)):
        cov, slot, day = noisy_series(days=days, per_day=per_day, n=n, m=4 * n + 10, seed=n)
        folds = make_folds(day)
        ctx = Ctx(cov, slot)
        for name, m in frozen.candidates(per_day).items():
            for fold in folds[:2]:
                f = m.predict(ctx, m.fit(ctx, fold.train), fold.test)
                assert np.isfinite(f).all() and np.linalg.eigvalsh(f)[:, 0].min() > 0, (name, n, per_day)
            ctx.clear_fold()


def run(cov, slot, folds):
    ctx = Ctx(cov, slot)
    out = {}
    for name, m in models().items():
        f = np.full(cov.shape, np.nan)
        info = []
        for fold in folds:
            p = m.fit(ctx, fold.train)
            f[fold.test] = m.predict(ctx, p, fold.test)
            info.append(m.describe(p))
        ctx.clear_fold()
        out[name] = (f, info)
    return out


@pytest.fixture(scope="module")
def model_data():
    cov, slot, day = noisy_series(days=130, per_day=3, n=4, m=30, seed=7)
    cov[150, 2, :] *= 20.0
    cov[150, :, 2] *= 20.0
    return cov, slot, make_folds(day)


@pytest.fixture(scope="module")
def model_runs(model_data):
    return run(*model_data)


def test_models_forecasts_are_positive_definite_and_beat_persistence(model_data, model_runs):
    cov, slot, folds = model_data
    idx = np.concatenate([f.test for f in folds])
    pers = loss_qlike(cov[idx - 1], cov[idx]).mean()
    for name, (f, info) in model_runs.items():
        assert np.isfinite(f[idx]).all(), name
        assert np.linalg.eigvalsh(f[idx])[:, 0].min() > 0, name
        assert np.abs(f[idx] - np.swapaxes(f[idx], 1, 2)).max() < 1e-12 * np.abs(f[idx]).max() * 1e3, name
        assert loss_qlike(f[idx], cov[idx]).mean() < pers, name


def test_models_have_no_lookahead(model_data, model_runs):
    """Replace every matrix from the middle of the second test block on: the forecasts before it, and everything
    chosen in the first two folds, do not change."""
    cov, slot, folds = model_data
    t0 = int(folds[1].test[len(folds[1].test) // 2])
    other = cov.copy()
    other[t0:] = rand_spd(np.random.default_rng(8), len(cov) - t0, n=4) * 1e-4
    again = run(other, slot, folds)
    for name, (f, info) in model_runs.items():
        g, info2 = again[name]
        early = np.concatenate([folds[0].test, folds[1].test])
        early = early[early <= t0]
        assert np.array_equal(f[early], g[early]), name
        assert not np.allclose(f[folds[1].test[-1]], g[folds[1].test[-1]]), name
        assert info[0] == info2[0] and info[1] == info2[1], name


def test_models_are_equivariant(model_data, model_runs):
    """The whole pipeline (alignment by transport, dispersion step, filter, selection, scale factor) run on
    A S A' gives A F A' to 1e-8 in affine-invariant distance, and chooses the same parameters."""
    cov, slot, folds = model_data
    g = rand_gl(np.random.default_rng(21), 4, cond=30.0)
    again = run(congr(g, cov), slot, folds)
    idx = np.concatenate([f.test for f in folds])
    for name, (f, info) in model_runs.items():
        f2, info2 = again[name]
        assert rel_dist(congr(g, f[idx]), f2[idx]) < EQUIV_TOL, name
        for a, b in zip(info, info2):
            assert a.get("member") == b.get("member") and a.get("mix") == b.get("mix"), name
            assert a.get("clip") == b.get("clip") and a.get("disc_days") == b.get("disc_days"), name
            if "weights_shape" in a:
                assert np.abs(np.array(a["weights_shape"]) - np.array(b["weights_shape"])).max() < 2e-3, name


# ------------------------------------------------------------------------------------------ the bank of rates

def test_combination_gradient_and_fit(series):
    cov = series[0]
    fe = rb.bank_features(cov, (1.0, 0.4, 0.1, 0.03), c=4.0, init=np.eye(4) * cov[:20].mean(0).trace() / 4, identity=True)
    X, tau, W = fe["X"][:, 20:], fe["tau"][:, 20:], fe["W"][20:]
    assert np.abs(np.einsum("jtaa->jt", X)).max() < 1e-10                   # trace-free
    rng = np.random.default_rng(0)
    for split in (True, False):
        w = rng.uniform(-0.2, 0.6, X.shape[0] * (2 if split else 1))
        om = rng.uniform(0.5, 1.5, X.shape[1])
        om /= om.sum()
        L, g = rb.combo_loss(w, X, tau, W, om, split)
        num = np.empty_like(w)
        for i in range(len(w)):
            d = np.zeros_like(w)
            d[i] = 1e-6
            num[i] = (rb.combo_loss(w + d, X, tau, W, om, split, grad=False) - rb.combo_loss(w - d, X, tau, W, om, split, grad=False)) / 2e-6
        assert np.abs(num - g).max() < 1e-6 * max(1.0, np.abs(g).max())
        # the concentrated loss is the mean Stein loss of rho_bar * F, up to the constant mean log det W
        f = rb.combine(w, fe["X"][:, 20:], fe["tau"][:, 20:], fe["R"][20:], split)
        rho = np.exp(rb.whitened_logeig(f, cov[20:])).mean(-1)
        direct = (om * loss_qlike(f * (om @ rho), cov[20:])).sum()
        const = (om * np.linalg.slogdet(W)[1]).sum()
        assert abs(direct - (L - const)) < 1e-8
        assert np.abs(rb.combo_ell(w, X, tau, W, split) - rb.whitened_logeig(f, cov[20:])).max() < 1e-8
    fit = rb.fit_combo(X, tau, W)
    assert fit["ok"] and np.abs(rb.combo_loss(fit["w"], X, tau, W)[1]).max() < 1e-2
    # least squares in the tangent space: the normal equations hold, and it is the minimiser of its own criterion
    for split in (True, False):
        ls = rb.fit_combo_ls(X, tau, W, split=split)["w"]
        Y = airm.logm(W)

        def crit(w):
            wS, wL = (w[: len(X)], w[len(X):]) if split else (w, w)
            U = np.einsum("j,jtab->tab", wS, X) + (wL @ tau)[:, None, None] * np.eye(4)
            return ((Y - U) ** 2).sum((1, 2)).mean()
        base = crit(ls)
        for i in range(len(ls)):
            d = np.zeros_like(ls)
            d[i] = 1e-3
            assert crit(ls + d) > base and crit(ls - d) > base
    assert fit["loss"] < rb.combo_loss(np.zeros(2 * X.shape[0]), X, tau, W, grad=False)      # better than the slowest state alone


def test_bank_states_are_geodesic_filters_of_the_cleaned_series(series):
    cov = series[0].copy()
    cov[77, 1, 1] *= 900.0
    rates = (1.0, 0.3, 0.05)
    fe = rb.bank_features(cov, rates, c=4.0, init=cov[0])
    zc = fe["cleaned"]
    assert fe["nclip"][77] > 0 and zc[77, 1, 1] < 0.2 * cov[77, 1, 1]
    m = [cov[0].copy(), cov[0].copy()]
    for t in range(100):
        base = m[1]
        r, ir = airm.sqrtm(base), airm.invsqrtm(base)
        assert np.abs(fe["R"][t] - r).max() < 1e-9 * np.abs(r).max() * 1e3
        for j, state in enumerate([zc[t - 1] if t else cov[0], m[0]]):
            v = airm.logm(airm.sym(ir @ state @ ir))
            tr = np.trace(v) / 4
            assert abs(tr - fe["tau"][j, t]) < 1e-8 and np.abs(v - tr * np.eye(4) - fe["X"][j, t]).max() < 1e-8
        m = [airm.geodesic(m[0], zc[t], 0.3), airm.geodesic(m[1], zc[t], 0.05)]
    # no lookahead in the features; the targets at t use z[t] only
    other = cov.copy()
    other[100:] *= 2.5
    fo = rb.bank_features(other, rates, c=4.0, init=cov[0])
    for k in ("X", "tau"):
        assert np.array_equal(fe[k][:, :101], fo[k][:, :101])
    assert np.array_equal(fe["W"][:100], fo["W"][:100]) and np.array_equal(fe["R"][:101], fo["R"][:101])
    # equivariance: forecasts of a fixed combination transform with the data
    g = rand_gl(np.random.default_rng(6), 4)
    fg = rb.bank_features(congr(g, cov), rates, c=4.0, init=congr(g, cov[0]))
    w = np.array([0.4, 0.3, 0.6, 0.2])
    f1, f2 = rb.combine(w, fe["X"], fe["tau"], fe["R"]), rb.combine(w, fg["X"], fg["tau"], fg["R"])
    assert rel_dist(congr(g, f1), f2) < EQUIV_TOL
    assert abs(rb.combo_loss(w, fe["X"], fe["tau"], fe["W"], grad=False) - rb.combo_loss(w, fg["X"], fg["tau"], fg["W"], grad=False)) < 1e-8


def test_robust_alignment_reduces_to_the_plain_one_and_ignores_a_spike():
    cov, slot, day = noisy_series(days=60, per_day=3, n=4, m=30, seed=9)
    train = np.arange(150)
    ctx = Ctx(cov, slot)
    base = rb.FilterModel(dict(p=0.0, psi="clip"), {"a": (0.2,)}, hl_days=(20,))
    plain = r2.Aligned(base, r2.make_labels_slot(20), "frtw", stretch=True, tag="slot_min")._tf(ctx, train)
    same = rb.RobustAligned(base, c=np.inf)._tf(ctx, train)
    assert np.abs(plain.z - same.z).max() < 1e-8 * np.abs(plain.z).max() and np.abs(plain.power - same.power).max() < 1e-8
    f = rand_spd(np.random.default_rng(0), 5, n=4)
    assert rel_dist(plain.inverse(f, np.arange(5)), same.inverse(f, np.arange(5))) < 1e-8
    dirty = cov.copy()
    dirty[30, 2, 2] *= 1e4                                      # one window of slot 0 with a jump of one asset
    c2 = Ctx(dirty, slot)
    moved_plain = r2.Aligned(base, r2.make_labels_slot(20), "frtw", stretch=True, tag="slot_min")._tf(c2, train)
    moved_rob = rb.RobustAligned(base, c=4.0)._tf(c2, train)
    clean_rob = rb.RobustAligned(base, c=4.0)._tf(ctx, train)
    keep = np.arange(len(cov)) != 30
    shift_plain = airm.dist(moved_plain.z[keep], plain.z[keep]).max()
    shift_rob = airm.dist(moved_rob.z[keep], clean_rob.z[keep]).max()
    assert shift_rob < 0.25 * shift_plain
    assert abs(moved_rob.power[0] / clean_rob.power[0] - 1) < 0.25 * abs(moved_plain.power[0] / plain.power[0] - 1)
    # equivariance of the robust alignment: the aligned series turns by an orthogonal matrix only
    g = rand_gl(np.random.default_rng(1), 4)
    c3 = Ctx(congr(g, dirty), slot)
    other = rb.RobustAligned(base, c=4.0)._tf(c3, train)
    assert np.abs(np.linalg.eigvalsh(other.z) - np.linalg.eigvalsh(moved_rob.z)).max() < 1e-7 * np.abs(moved_rob.z).max()
    params = rb.RobustAligned(base, c=4.0).fit(c2, train)
    params3 = rb.RobustAligned(base, c=4.0).fit(c3, train)
    idx = np.arange(150, 170)
    assert rel_dist(congr(g, rb.RobustAligned(base, c=4.0).predict(c2, params, idx)), rb.RobustAligned(base, c=4.0).predict(c3, params3, idx)) < EQUIV_TOL


def test_matrix_scale_factor_removes_a_directional_bias():
    """Forecasts that are too small by a fixed factor in one direction: the scalar factor cannot repair it, the
    matrix factor does; and K is the identity (up to noise) for unbiased forecasts."""
    rng = np.random.default_rng(12)
    n, T, m = 4, 1500, 40
    truth = rand_spd(rng, 1, n=n)[0]
    z = rb.simulate_measurements(np.broadcast_to(truth, (T, n, n)), m, rng)
    d = np.diag([1.0, 1.0, 1.0, 1.0 / 3.0])
    biased = airm.sym(airm.sqrtm(truth) @ d @ airm.sqrtm(truth))
    f = np.broadcast_to(biased, (T, n, n))
    K, r, N = rb.shape_factor(f, z, 200.0)
    fixed = r @ K @ r
    rho = np.exp(rb.whitened_logeig(f, z)).mean(-1)
    scalar_only = loss_qlike(f * rho.mean(), z)[500:].mean()
    with_shape = loss_qlike(fixed * rb.online_mean(np.exp(rb.whitened_logeig(fixed, z)).mean(-1), 200.0)[:, None, None], z)[500:].mean()
    oracle = loss_qlike(np.broadcast_to(truth, (T, n, n)), z)[500:].mean()
    assert with_shape < oracle * 1.05 and scalar_only > oracle * 1.3
    K0, _, _ = rb.shape_factor(np.broadcast_to(truth, (T, n, n)), z, 200.0)
    assert np.abs(K0[1000:] - np.eye(n)).max() < 0.15
    # no lookahead: K[t] uses z[:t]
    z2 = z.copy()
    z2[700:] *= 5.0
    K2, _, _ = rb.shape_factor(f, z2, 200.0)
    assert np.array_equal(K[:701], K2[:701]) and not np.allclose(K[701], K2[701])


def test_slot_factor_learns_a_recurring_event():
    """One slot in which one direction has, on one day in five, ten times the variance: the forecast (the truth
    without the events) is biased in that slot and direction only; the per-slot factor finds it."""
    rng = np.random.default_rng(13)
    n, days, per_day, m = 3, 400, 4, 60
    truth = rand_spd(rng, 1, n=n)[0]
    T = days * per_day
    slot = np.tile(np.arange(per_day), days)
    z = rb.simulate_measurements(np.broadcast_to(truth, (T, n, n)), m, rng)
    event = (slot == 2) & (rng.uniform(size=T) < 0.2)
    r = airm.sqrtm(truth)
    v = r[:, 0]
    z[event] += 9.0 * np.outer(v, v)
    f = np.broadcast_to(truth, (T, n, n))
    K, root, N = rb.shape_factor(f, z, np.inf, slot, prior=5.0, normalise=False)
    late = np.arange(T) > T // 2
    k2 = K[late & (slot == 2)].mean(0)
    k0 = K[late & (slot == 0)].mean(0)
    assert abs(k2[0, 0] - (1 + 0.2 * 9.0)) < 0.5 and np.abs(k0 - np.eye(n)).max() < 0.15
    fixed = root @ K @ root
    assert loss_qlike(fixed[late], z[late]).mean() < 0.9 * loss_qlike(f[late], z[late]).mean()
    z2 = z.copy()
    z2[1000:] *= 3.0
    K2, _, _ = rb.shape_factor(f, z2, np.inf, slot, prior=5.0, normalise=False)
    assert np.array_equal(K[:1001], K2[:1001]) and not np.allclose(K[1001:1005], K2[1001:1005])
    # follow the leader: slot 2 has the recurring event, slot 1 one single huge window; the factor from the raw
    # measurements is used in slot 2 and the one from the cleaned measurements in slot 1 after its event
    zc = z.copy()
    zc[event] -= 9.0 * np.outer(v, v)
    once = 4 * 150 + 1
    w = r[:, 1]
    zr = z.copy()
    zr[once] += 3000.0 * np.outer(w, w)
    Kl, _, choice = rb.leader_factor(f, [zc, zr], zr, np.inf, slot, prior=5.0)
    assert choice[late & (slot == 2)].mean() > 0.95
    after = (np.arange(T) > once) & (slot == 1)
    assert choice[after].mean() < 0.05 and np.abs(Kl[after] - np.eye(n)).max() < 0.3
    raw_only = root @ rb.shape_factor(f, zr, np.inf, slot, prior=5.0, normalise=False)[0] @ root
    clean_only = root @ rb.shape_factor(f, zc, np.inf, slot, prior=5.0, normalise=False)[0] @ root
    lead = root @ Kl @ root
    rows = late & (np.arange(T) != once)
    assert loss_qlike(lead[rows], zr[rows]).mean() < min(loss_qlike(raw_only[rows], zr[rows]).mean(),
                                                         loss_qlike(clean_only[rows], zr[rows]).mean()) - 0.01
    zr2 = zr.copy()
    zr2[1000:] *= 3.0
    Kl2, _, c2 = rb.leader_factor(f, [zc, zr2], zr2, np.inf, slot, prior=5.0)
    assert np.array_equal(Kl[:1001], Kl2[:1001]) and np.array_equal(choice[:1001], c2[:1001])
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    rot = lambda x: q @ x @ q.T
    Kq, _, cq = rb.leader_factor(rot(f), [rot(zc), rot(zr)], rot(zr), np.inf, slot, prior=5.0)
    assert np.array_equal(cq, choice) and np.abs(Kq - rot(Kl)).max() < 1e-8
    x = rng.standard_normal((50, 2, 2))
    a = rb.online_mean0(x, np.inf, np.zeros((2, 2)), prior=2.0)
    assert np.allclose(a[10], x[:10].sum(0) / 12.0) and np.allclose(rb.online_mean0(x, 5.0, np.zeros((2, 2)))[1], x[0])
