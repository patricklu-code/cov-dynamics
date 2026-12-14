"""Tests of the geometric forecasting models (spdcov/riem_models.py, spdcov/riem_run.py)."""
import numpy as np
import pytest

from spdcov import airm
from spdcov import riem_models as rm
from spdcov.evaluate import Fold
from spdcov.riem_run import all_variants, run_models


# ------------------------------------------------------------------------------------------ synthetic data

def rand_spd(rng, *shape, n=4, cond=20.0):
    q = np.linalg.qr(rng.standard_normal(shape + (n, n)))[0]
    w = np.exp(rng.uniform(0, np.log(cond), shape + (n,)))
    return (q * w[..., None, :]) @ np.swapaxes(q, -1, -2)


def noisy_series(days=130, per_day=2, n=3, m=25, seed=0):
    """Sample covariances of m returns whose true covariance follows a slow random walk in log space times a
    time-of-day pattern. Returns cov, slot, day."""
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


def make_folds(day, first=100, block=15):
    folds = []
    for d in range(first, int(day.max()) + 1, block):
        folds.append(Fold(np.flatnonzero(day < d), np.flatnonzero((day >= d) & (day < d + block))))
    return folds


def congr(g, s):
    return g @ s @ g.T


@pytest.fixture(scope="module")
def data():
    cov, slot, day = noisy_series()
    return cov, slot, make_folds(day)


@pytest.fixture(scope="module")
def baseline(data):
    cov, slot, folds = data
    return run_models(cov, slot, folds, n_jobs=1)


# ------------------------------------------------------------------------------------------ every variant

def test_all_forecasts_are_symmetric_positive_definite(data, baseline):
    cov, slot, folds = data
    F, info = baseline
    idx = np.concatenate([f.test for f in folds])
    rest = np.setdiff1d(np.arange(len(cov)), idx)
    assert len(F) == len(all_variants(2)) > 100
    for name, f in F.items():
        assert np.isfinite(f[idx]).all(), name
        assert np.isnan(f[rest]).all(), name
        assert np.abs(f[idx] - np.swapaxes(f[idx], -1, -2)).max() <= 1e-12 * np.abs(f[idx]).max(), name
        assert np.linalg.eigvalsh(f[idx])[:, 0].min() > 0, name


def test_one_window_per_day_runs_and_is_spd():
    cov, slot, day = noisy_series(days=180, per_day=1, seed=3)
    folds = make_folds(day, first=140, block=20)
    F, _ = run_models(cov, slot, folds, n_jobs=1)
    idx = np.concatenate([f.test for f in folds])
    for name, f in F.items():
        assert np.isfinite(f[idx]).all() and np.linalg.eigvalsh(f[idx])[:, 0].min() > 0, name
    # one slot: the equivariant slot normalisation is the identity map, and so is the log-mean one for log models
    for name in ("riem_ar", "riem_ewma", "le_har", "euc_ar", "euc_ewma"):
        assert np.allclose(F[name + "_dt"][idx], F[name][idx], rtol=1e-7), name
    for name in ("le_ar", "le_ewma", "le_har"):
        assert np.allclose(F[name + "_dl"][idx], F[name][idx], rtol=1e-7), name


def test_no_lookahead_every_variant(data, baseline):
    """Changing the matrices at or after t leaves the forecast of t (and of every earlier index) unchanged."""
    cov, slot, folds = data
    F, info = baseline
    rng = np.random.default_rng(1)
    # (a) change everything from the 8th test point of the first fold on
    t0 = folds[0].test[7]
    c2 = cov.copy()
    c2[t0:] = rand_spd(rng, len(cov) - t0, n=cov.shape[1], cond=50.0) * 1e-4
    F2, _ = run_models(c2, slot, folds[:1], n_jobs=1)
    keep = folds[0].test[:8]
    after = folds[0].test[9:]
    changed = 0
    for name in F:
        assert np.allclose(F2[name][keep], F[name][keep], rtol=1e-9, atol=0), name
        changed += not np.allclose(F2[name][after], F[name][after], rtol=1e-9, atol=0)
    assert changed == len(F)  # the perturbation does reach the later forecasts of every variant
    # (b) change the whole test block and everything after it: nothing fitted may move
    t1 = folds[0].test[0]
    c3 = cov.copy()
    c3[t1:] = rand_spd(rng, len(cov) - t1, n=cov.shape[1], cond=50.0) * 1e-4
    F3, info3 = run_models(c3, slot, folds[:1], n_jobs=1)
    for name in F:
        assert np.allclose(F3[name][t1], F[name][t1], rtol=1e-9, atol=0), name
        a, b = info[name][0], info3[name][0]
        for key in ("h", "kappa", "a", "a_tr", "a_tf", "val_table", "floor"):
            if key in a:
                assert key in b and (a[key] == b[key] or np.allclose(a[key], b[key], rtol=1e-9)), (name, key)


def test_airm_variants_are_equivariant(data, baseline):
    """S -> G S G' maps every forecast of an affine-invariant model to G F G'."""
    cov, slot, folds = data
    F, _ = baseline
    rng = np.random.default_rng(2)
    n = cov.shape[1]
    idx = folds[0].test
    names = [k for k, v in all_variants(2).items() if v["family"] == "riem" and v["mode"] in ("", "dt")]
    assert len(names) > 20
    g = np.linalg.qr(rng.standard_normal((n, n)))[0] @ np.diag([0.3, 1.0, 4.0]) @ np.linalg.qr(rng.standard_normal((n, n)))[0]
    Fg, _ = run_models(congr(g, cov), slot, folds[:1], names=names, n_jobs=1)
    gi = np.linalg.inv(g)
    for name in names:
        d = airm.dist(F[name][idx], congr(gi, Fg[name][idx]))
        assert d.max() < 1e-7, (name, d.max())
    # in the coordinates of the "dx" normalisation Euclidean and log-Euclidean models are equivariant as well
    # (their fitting and validation norms are rotation invariant, and G only rotates the normalised series)
    dx = [k for k, v in all_variants(2).items() if v["mode"] == "dx"]
    assert len(dx) >= 16
    F0, _ = run_models(cov, slot, folds[:1], names=dx, n_jobs=1)
    Fg, _ = run_models(congr(g, cov), slot, folds[:1], names=dx, n_jobs=1)
    for name in dx:
        d = airm.dist(F0[name][idx], congr(gi, Fg[name][idx]))
        assert d.max() < 1e-6, (name, d.max())
    # the normalisation M_slot^-1/2 S M_slot^-1/2 is equivariant under rotations only
    ds = [k for k, v in all_variants(2).items() if v["family"] == "riem" and v["mode"] == "ds"]
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    Fq, _ = run_models(congr(q, cov), slot, folds[:1], names=ds, n_jobs=1)
    Fg, _ = run_models(congr(g, cov), slot, folds[:1], names=ds, n_jobs=1)
    for name in ds:
        assert airm.dist(F[name][idx], congr(q.T, Fq[name][idx])).max() < 1e-7, name
    assert max(airm.dist(F[name][idx], congr(gi, Fg[name][idx])).max() for name in ds) > 1e-4


# ------------------------------------------------------------------------------------------ step autoregression

def test_step_features_match_the_definition():
    """X[t, k] = whitening at S_{t-1} of the parallel transport of Log_{S_s}(S_{s+1}), s = t-2-k."""
    rng = np.random.default_rng(4)
    cov = rand_spd(rng, 12, n=4)
    ctx = rm.Ctx(cov, np.zeros(12, int))
    P = 4
    for transport in ("direct", "stepwise"):
        f = rm._diff_features(ctx, "airm", transport, P)
        for t in (6, 9, 11):
            b = cov[t - 1]
            ib = airm.invsqrtm(b)
            for k in range(P):
                s = t - 2 - k
                v = airm.log(cov[s], cov[s + 1])
                if transport == "direct":
                    v = airm.transport(cov[s], b, v)
                else:
                    for u in range(s, t - 1):
                        v = airm.transport(cov[u], cov[u + 1], v)
                assert np.allclose(f["X"][t, k], ib @ v @ ib, atol=1e-9), (transport, t, k)
                assert np.isclose(f["G"][t, k, k], airm.norm(b, v) ** 2)
            y = ib @ airm.log(b, cov[t]) @ ib
            assert np.isclose(f["b"][t, 1], (f["X"][t, 1] * y).sum())
    # lag 0: the transported last step is minus the log of the previous point
    assert np.allclose(f["X"][7, 0], -airm.logm(airm.invsqrtm(cov[6]) @ cov[5] @ airm.invsqrtm(cov[6])), atol=1e-9)
    d = rm._diff_features(ctx, "euc", "-", P)["X"]
    assert np.allclose(d[9, 2], cov[6] - cov[5])  # t = 9, k = 2: the step from s = 5 to 6
    d = rm._diff_features(ctx, "le", "-", P)["X"]
    assert np.allclose(d[9, 0], airm.logm(cov[8]) - airm.logm(cov[7]))


def simulate_geodesic_ar(a_tr, a_tf, T, n, sigma, rng, transport="direct"):
    """S_{t+1} = Exp_{S_t}( sum_k a_k Gamma(V_{t-k-1}) + noise ), with separate coefficients for the trace and
    trace-free parts of the (whitened) steps; a_tr == a_tf is the scalar model."""
    p = len(a_tr)
    s = [rand_spd(rng, n=n, cond=5.0)]
    for _ in range(p):
        r = airm.sqrtm(s[-1])
        s.append(r @ airm.expm(sigma * airm.sym(rng.standard_normal((n, n)))) @ r)
    eye = np.eye(n)
    for t in range(p, T - 1):
        r, ir = airm.sqrtm(s[t]), airm.invsqrtm(s[t])
        u = sigma * airm.sym(rng.standard_normal((n, n)))
        for k in range(p):
            j = t - k - 1
            v = airm.log(s[j], s[j + 1])
            if transport == "direct":
                v = airm.transport(s[j], s[t], v)
            else:
                for q in range(j, t):
                    v = airm.transport(s[q], s[q + 1], v)
            w = ir @ v @ ir
            tr = np.trace(w) / n
            u = u + a_tr[k] * tr * eye + a_tf[k] * (w - tr * eye)
        s.append(airm.sym(r @ airm.expm(u) @ r))
    return np.array(s)


@pytest.mark.parametrize("transport", ["direct", "stepwise"])
def test_fit_recovers_geodesic_autoregression(transport):
    rng = np.random.default_rng(5)
    a = np.array([-0.5, 0.3])
    cov = simulate_geodesic_ar(a, a, 900, 3, 0.05, rng, transport)
    ctx = rm.Ctx(cov, np.zeros(len(cov), int))
    rows = np.arange(len(cov))
    m = rm.DiffAR("airm", lags=(2,), ridges=(0.0,), transport=transport)
    est = m.fit(ctx, rows)["coef"]["a"]
    assert np.abs(est - a).max() < 0.03, est
    # too many lags: the extra coefficients are near zero
    est8 = rm.DiffAR("airm", lags=(8,), ridges=(0.0,), transport=transport).fit(ctx, rows)["coef"]["a"]
    assert np.abs(est8[:2] - a).max() < 0.04 and np.abs(est8[2:]).max() < 0.06


def test_fit_recovers_trace_and_shape_coefficients():
    rng = np.random.default_rng(6)
    a_tr, a_tf = np.array([0.6, -0.2]), np.array([-0.4, 0.1])
    cov = simulate_geodesic_ar(a_tr, a_tf, 1500, 3, 0.05, rng)
    ctx = rm.Ctx(cov, np.zeros(len(cov), int))
    coef = rm.DiffAR("airm", lags=(2,), ridges=(0.0,), struct="tf").fit(ctx, np.arange(len(cov)))["coef"]
    assert np.abs(coef["a_tr"] - a_tr).max() < 0.08 and np.abs(coef["a_tf"] - a_tf).max() < 0.03, coef


def test_fit_recovers_slot_coefficients():
    rng = np.random.default_rng(7)
    T, n, sigma = 2400, 3, 0.05
    a_slot = np.array([[-0.6], [0.4]])
    s = [rand_spd(rng, n=n, cond=5.0)]
    r = airm.sqrtm(s[0])
    s.append(r @ airm.expm(sigma * airm.sym(rng.standard_normal((n, n)))) @ r)
    for t in range(1, T - 1):  # target index t + 1
        v = airm.transport(s[t - 1], s[t], airm.log(s[t - 1], s[t]))
        r = airm.sqrtm(s[t])
        s.append(airm.exp(s[t], a_slot[(t + 1) % 2, 0] * v + r @ (sigma * airm.sym(rng.standard_normal((n, n)))) @ r))
    cov = np.array(s)
    ctx = rm.Ctx(cov, np.arange(T) % 2)
    est = rm.DiffAR("airm", lags=(1,), ridges=(0.0,), struct="slot").fit(ctx, np.arange(T))["coef"]["a"]
    assert np.abs(est - a_slot).max() < 0.04, est


@pytest.mark.parametrize("geom", ["le", "euc"])
def test_fit_recovers_chart_autoregression(geom):
    rng = np.random.default_rng(8)
    n, T, a, sigma = 3, 900, np.array([-0.5, 0.3]), 0.02
    z = [np.eye(n) * (3.0 if geom == "euc" else 0.0) + 0.1 * airm.sym(rng.standard_normal((n, n)))]
    z += [z[0] + sigma * airm.sym(rng.standard_normal((n, n))) for _ in range(2)]
    for t in range(2, T - 1):
        z.append(z[t] + a[0] * (z[t] - z[t - 1]) + a[1] * (z[t - 1] - z[t - 2]) + sigma * airm.sym(rng.standard_normal((n, n))))
    z = np.array(z)
    cov = z if geom == "euc" else airm.expm(z)
    assert np.linalg.eigvalsh(cov)[:, 0].min() > 0
    ctx = rm.Ctx(cov, np.zeros(T, int))
    est = rm.DiffAR(geom, lags=(2,), ridges=(0.0,)).fit(ctx, np.arange(T))["coef"]["a"]
    assert np.abs(est - a).max() < 0.03, est


@pytest.mark.parametrize("geom", ["airm", "le", "euc"])
@pytest.mark.parametrize("struct", ["scalar", "tf", "slot"])
def test_zero_coefficients_are_persistence(data, geom, struct):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    m = rm.DiffAR(geom, lags=(4,), ridges=(0.0,), struct=struct)
    params = m.fit(ctx, folds[0].train)
    idx = folds[0].test
    assert not np.allclose(m.predict(ctx, params, idx), cov[idx - 1], rtol=1e-3)
    params["coef"] = {k: np.zeros_like(v) for k, v in params["coef"].items()}
    assert np.allclose(m.predict(ctx, params, idx), cov[idx - 1], rtol=1e-11, atol=0)
    # an infinite ridge penalty is the same thing
    big = rm.DiffAR(geom, lags=(4,), ridges=(1e14,), struct=struct)
    assert np.allclose(big.predict(ctx, big.fit(ctx, folds[0].train), idx), cov[idx - 1], rtol=1e-8, atol=0)
    assert np.allclose(rm.Persistence().predict(ctx, rm.Persistence().fit(ctx, folds[0].train), idx), cov[idx - 1])


def test_euclidean_projection_and_floor(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    m = rm.DiffAR("euc", lags=(2,), ridges=(0.0,))
    params = m.fit(ctx, folds[0].train)
    assert np.isclose(params["floor"], np.linalg.eigvalsh(cov[folds[0].train[3:]])[:, 0].min())
    params["coef"] = {"a": np.array([3.0, -3.0])}  # wild coefficients push forecasts out of the cone
    idx = folds[0].test
    raw = m.raw(ctx, params, idx)
    assert np.linalg.eigvalsh(raw)[:, 0].min() < 0
    f = m.predict(ctx, params, idx)
    assert np.linalg.eigvalsh(f)[:, 0].min() >= params["floor"] * (1 - 1e-9)
    d = m.diagnostics(ctx, params, idx)
    assert d["not_pd"] == int((np.linalg.eigvalsh(raw)[:, 0] <= 0).sum()) > 0 and d["clipped"] >= d["not_pd"]


# ------------------------------------------------------------------------------------------ level smoothers

def test_ewma_levels():
    rng = np.random.default_rng(9)
    cov = rand_spd(rng, 30, n=4)
    alphas = [0.2, 1.0]
    lev = rm.ewma_levels(cov, alphas, "airm")
    m = cov[0]
    for t in range(1, 30):
        m = airm.geodesic(m, cov[t], 0.2)
        assert np.allclose(lev[0, t], m, rtol=1e-9)
    assert np.allclose(lev[1], cov, rtol=1e-9)  # alpha = 1 is persistence
    e = rm.ewma_levels(cov, alphas, "euc")
    assert np.allclose(e[0, 2], 0.8 * (0.8 * cov[0] + 0.2 * cov[1]) + 0.2 * cov[2])
    # commuting matrices: geodesic and log-Euclidean EWMA agree
    q = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    c = (q * np.exp(rng.standard_normal((30, 1, 4)))) @ q.T
    assert np.allclose(rm.ewma_levels(c, alphas, "airm"), rm.ewma_levels(c, alphas, "le"), rtol=1e-8)
    # the model forecasts cov[t] with the level at t - 1
    ctx = rm.Ctx(cov, np.zeros(30, int))
    mod = rm.EWMA("airm", alphas=(0.2,))
    assert np.allclose(mod.predict(ctx, mod.fit(ctx, np.arange(20)), np.arange(20, 30)), lev[0, 19:29])


def test_har_reduces_to_known_cases(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    idx = folds[0].test
    for chart in ("le", "tm", "euc"):
        m = rm.HAR(chart, horizon_sets=[(1, 6)])
        params = m.fit(ctx, folds[0].train)
        assert len(params["coef"]["a"]) == 2
        params["coef"] = {"a": np.array([1.0, 0.0])}   # weight one on the last window: persistence
        assert np.allclose(m.predict(ctx, params, idx), cov[idx - 1], rtol=1e-8)
        params["coef"] = {"a": np.array([0.0, 1.0])}   # weight one on the 6-window mean
        if chart == "euc":
            want = np.stack([cov[t - 6:t].mean(0) for t in idx])
        elif chart == "le":
            want = airm.expm(np.stack([airm.logm(cov[t - 6:t]).mean(0) for t in idx]))
        else:
            mean = airm.frechet_mean(cov[folds[0].train[6:]])
            want = np.stack([airm.exp(mean, airm.log(mean, cov[t - 6:t]).mean(0)) for t in idx])
        assert np.allclose(m.predict(ctx, params, idx), want, rtol=1e-7), chart


def test_har_recovers_coefficients():
    rng = np.random.default_rng(10)
    n, T, b = 3, 3000, np.array([0.3, 0.5])
    mu = 0.2 * airm.sym(rng.standard_normal((n, n)))
    z = [mu + 0.05 * airm.sym(rng.standard_normal((n, n))) for _ in range(5)]
    for t in range(5, T):
        z.append(mu + b[0] * (z[t - 1] - mu) + b[1] * (np.mean(z[t - 5:t], 0) - mu) + 0.05 * airm.sym(rng.standard_normal((n, n))))
    cov = airm.expm(np.array(z))
    ctx = rm.Ctx(cov, np.zeros(T, int))
    params = rm.HAR("le", horizon_sets=[(1, 5)]).fit(ctx, np.arange(T))
    assert np.abs(params["coef"]["a"] - b).max() < 0.05, params["coef"]
    assert np.abs(params["mu"] - mu).max() < 0.05


def test_multiscale_reduces_to_known_cases(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    idx = folds[0].test
    m = rm.MultiScale(span_sets=[(4, 20)])
    params = m.fit(ctx, folds[0].train)
    assert len(params["coef"]["a"]) == 3
    params["coef"] = {"a": np.zeros(3)}
    assert np.allclose(m.predict(ctx, params, idx), cov[idx - 1], rtol=1e-10)                 # zero: persistence
    params["coef"] = {"a": np.array([1.0, 0.0, 0.0])}
    assert np.allclose(m.predict(ctx, params, idx), ctx.levels(2 / 5)[idx - 1], rtol=1e-7)     # the fast level
    params["coef"] = {"a": np.array([0.0, 0.0, 1.0])}
    assert np.allclose(m.predict(ctx, params, idx), params["mean"], rtol=1e-7)                 # the long-run mean
    params["coef"] = {"a": np.array([0.0, 0.3, 0.0])}
    want = airm.geodesic(cov[idx - 1], ctx.levels(2 / 21)[idx - 1], 0.3)
    assert np.allclose(m.predict(ctx, params, idx), want, rtol=1e-7)
    ml = rm.MultiScale(span_sets=[(4, 20)], base="level")
    pl = ml.fit(ctx, folds[0].train)
    pl["coef"] = {"a": np.zeros(3)}
    assert np.allclose(ml.predict(ctx, pl, idx), ctx.levels(2 / 5)[idx - 1], rtol=1e-10)
    pl["coef"] = {"a": np.array([1.0, 0.0, 0.0])}
    assert np.allclose(ml.predict(ctx, pl, idx), cov[idx - 1], rtol=1e-7)


# ------------------------------------------------------------------------------------------ scale factor

def test_wishart_log_bias_and_kappa():
    """The Frechet mean of Wishart sample covariances is exp(c) Sigma with the closed-form c, and the Stein scale
    factor fitted on a heavily smoothed geometric forecast undoes it."""
    rng = np.random.default_rng(11)
    n, m, T = 4, 12, 4000
    sigma = rand_spd(rng, n=n, cond=10.0)
    x = rng.standard_normal((T, m, n)) @ np.linalg.cholesky(sigma).T
    cov = np.einsum("tmi,tmj->tij", x, x) / m
    c = rm.wishart_log_bias(m, n)
    assert -0.3 < c < -(n + 1) / (2 * m) * 0.9
    fm = airm.frechet_mean(cov)
    assert airm.dist(fm, np.exp(c) * sigma) < 0.03 < airm.dist(fm, sigma)
    ctx = rm.Ctx(cov, np.zeros(T, int))
    rows = np.arange(T)
    mod = rm.EWMA("airm", alphas=(0.01,), bc=True)
    params = mod.fit(ctx, rows)
    assert abs(np.log(params["kappa"]) + c) < 0.03, (params["kappa"], np.exp(-c))
    late = rows[2000:]
    f0, f1 = mod.predict_core(ctx, params, late), mod.predict(ctx, params, late)
    err = lambda f: abs(np.log(np.linalg.det(f)).mean() - np.log(np.linalg.det(sigma))) / n
    assert err(f1) < 0.02 < err(f0)
    # the Euclidean EWMA has no such bias
    pe = rm.EWMA("euc", alphas=(0.01,), bc=True).fit(ctx, rows)
    assert abs(np.log(pe["kappa"])) < 0.03


# ------------------------------------------------------------------------------------------ time of day

def test_slot_transforms(data):
    cov, slot, folds = data
    train = folds[0].train
    ctx = rm.Ctx(cov, slot)
    n = cov.shape[1]
    rng = np.random.default_rng(12)
    f = rand_spd(rng, len(cov), n=n) * 1e-4
    for mode in ("fr", "frt", "frtw", "wg", "ar", "vol", "lm"):
        tf = rm.SlotTransform(mode, ctx, train)
        z = tf.ctx.cov
        assert np.allclose(tf.inverse(z, slot), cov, rtol=1e-8), mode   # inverse undoes the map
        assert np.linalg.eigvalsh(z)[:, 0].min() > 0
        # fitted on the training indices only
        c2 = cov.copy()
        c2[train[-1] + 1:] = f[train[-1] + 1:]
        z2 = rm.SlotTransform(mode, rm.Ctx(c2, slot), train).ctx.cov
        assert np.allclose(z2[: train[-1] + 1], z[: train[-1] + 1], rtol=1e-12), mode
    fr = rm.SlotTransform("fr", ctx, train).ctx.cov
    frt = rm.SlotTransform("frt", ctx, train).ctx.cov
    mean = airm.frechet_mean(cov[train])
    for j in range(2):
        tj = train[slot[train] == j]
        assert np.allclose(airm.frechet_mean(fr[tj]), np.eye(n), atol=1e-7)      # slot means go to the identity
        assert np.allclose(airm.frechet_mean(frt[tj]), mean, rtol=1e-7)          # or to the overall mean
        a, b = tj[:20], tj[20:40]
        assert np.allclose(airm.dist(fr[a], fr[b]), airm.dist(cov[a], cov[b]), rtol=1e-7)   # same-slot distances kept
        assert np.allclose(airm.dist(frt[a], frt[b]), airm.dist(cov[a], cov[b]), rtol=1e-7)
    # "frt" commutes with a change of basis; "fr" does not
    g = rng.standard_normal((n, n)) + 2 * np.eye(n)
    cg = g @ cov @ g.T
    assert np.allclose(rm.SlotTransform("frt", rm.Ctx(cg, slot), train).ctx.cov, g @ frt @ g.T, rtol=1e-7)
    frg = rm.SlotTransform("fr", rm.Ctx(cg, slot), train).ctx.cov
    assert not np.allclose(airm.dist(frg[3::2], frg[2:-1:2]), airm.dist(fr[3::2], fr[2:-1:2]), rtol=1e-4)
    # "frtw": slot means at the identity, and a change of basis only rotates the normalised series (one rotation
    # for all slots), so Frobenius distances between any two normalised matrices are unchanged
    fx = rm.SlotTransform("frtw", ctx, train).ctx.cov
    fxg = rm.SlotTransform("frtw", rm.Ctx(cg, slot), train).ctx.cov
    for j in range(2):
        assert np.allclose(airm.frechet_mean(fx[train[slot[train] == j]]), np.eye(n), atol=1e-7)
    assert np.allclose(np.linalg.norm(fxg[3::2] - fxg[2:-1:2], axis=(1, 2)), np.linalg.norm(fx[3::2] - fx[2:-1:2], axis=(1, 2)), rtol=1e-7)
    assert not np.allclose(np.linalg.norm(frg[3::2] - frg[2:-1:2], axis=(1, 2)), np.linalg.norm(fr[3::2] - fr[2:-1:2], axis=(1, 2)), rtol=1e-4)


def test_deseason_wrapper_maps_back_with_the_target_slot(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    train, idx = folds[0].train, folds[0].test
    m = rm.Deseason(rm.Persistence(), "fr")
    params = m.fit(ctx, train)
    tf = params["tf"]
    want = tf.ainv[slot[idx]] @ tf.ctx.cov[idx - 1] @ np.swapaxes(tf.ainv[slot[idx]], -1, -2)
    assert np.allclose(m.predict(ctx, params, idx), want, rtol=1e-10)
    # seasonal persistence differs from persistence, and on this patterned series it is closer to the target
    f = m.predict(ctx, params, idx)
    assert (airm.dist(f, cov[idx]) ** 2).mean() < (airm.dist(cov[idx - 1], cov[idx]) ** 2).mean()
