import numpy as np
import pytest

from spdcov import airm

N = 18


def rand_spd(rng, *shape, n=N, cond=50.0):
    q = np.linalg.qr(rng.standard_normal(shape + (n, n)))[0]
    w = np.exp(rng.uniform(0, np.log(cond), shape + (n,)))
    return (q * w[..., None, :]) @ np.swapaxes(q, -1, -2)


def rand_sym(rng, *shape, n=N):
    return airm.sym(rng.standard_normal(shape + (n, n)))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_exp_log_inverse(rng):
    a, b = rand_spd(rng, 20), rand_spd(rng, 20)
    assert np.allclose(airm.exp(a, airm.log(a, b)), b, rtol=1e-8)
    v = 0.3 * rand_sym(rng, 20)
    assert np.allclose(airm.log(a, airm.exp(a, v)), v, atol=1e-8)


def test_distance_properties(rng):
    a, b, c = rand_spd(rng, 20), rand_spd(rng, 20), rand_spd(rng, 20)
    d = airm.dist(a, b)
    assert np.allclose(d, airm.dist(b, a))
    assert np.allclose(airm.dist(a, a), 0, atol=1e-6)
    assert np.all(d <= airm.dist(a, c) + airm.dist(c, b) + 1e-9)
    assert np.allclose(d, airm.norm(a, airm.log(a, b)))
    assert np.allclose(d, airm.dist(np.linalg.inv(a), np.linalg.inv(b)))


def test_affine_invariance(rng):
    a, b = rand_spd(rng, 20), rand_spd(rng, 20)
    g = rng.standard_normal((20, N, N))
    gt = np.swapaxes(g, -1, -2)
    assert np.allclose(airm.dist(g @ a @ gt, g @ b @ gt), airm.dist(a, b), rtol=1e-7)


def test_geodesic(rng):
    a, b = rand_spd(rng, 20), rand_spd(rng, 20)
    assert np.allclose(airm.geodesic(a, b, 0.0), a)
    assert np.allclose(airm.geodesic(a, b, 1.0), b, rtol=1e-8)
    mid = airm.geodesic(a, b, 0.5)
    assert np.allclose(airm.dist(a, mid), 0.5 * airm.dist(a, b))
    assert np.allclose(airm.geodesic(a, b, 0.3), airm.exp(a, 0.3 * airm.log(a, b)), rtol=1e-8)


def test_transport(rng):
    a, b = rand_spd(rng, 20), rand_spd(rng, 20)
    u, v = rand_sym(rng, 20), rand_sym(rng, 20)
    tu, tv = airm.transport(a, b, u), airm.transport(a, b, v)
    ia, ib = np.linalg.inv(a), np.linalg.inv(b)
    inner_a = np.trace(ia @ u @ ia @ v, axis1=-1, axis2=-2)
    inner_b = np.trace(ib @ tu @ ib @ tv, axis1=-1, axis2=-2)
    assert np.allclose(inner_a, inner_b, rtol=1e-7)  # isometry
    # the velocity of the geodesic is parallel along it
    assert np.allclose(airm.transport(a, b, airm.log(a, b)), -airm.log(b, a), rtol=1e-6, atol=1e-8)
    assert np.allclose(airm.transport(b, a, tu), u, rtol=1e-6, atol=1e-8)  # going back undoes it


def test_transport_matches_numerical_ode(rng):
    """Integrate the parallel transport equation V' = (V S^-1 S' + S' S^-1 V) / 2 along the geodesic."""
    n = 4
    a, b = rand_spd(rng, n=n, cond=5.0), rand_spd(rng, n=n, cond=5.0)
    v0 = rand_sym(rng, n=n)
    steps = 2000
    h = 1.0 / steps

    def rhs(t, v):
        s = airm.geodesic(a, b, t)
        ds = (airm.geodesic(a, b, t + 1e-6) - airm.geodesic(a, b, t - 1e-6)) / 2e-6
        si = np.linalg.inv(s)
        return 0.5 * (v @ si @ ds + ds @ si @ v)

    v = v0.copy()
    for k in range(steps):  # RK4
        t = k * h
        k1 = rhs(t, v)
        k2 = rhs(t + h / 2, v + h / 2 * k1)
        k3 = rhs(t + h / 2, v + h / 2 * k2)
        k4 = rhs(t + h, v + h * k3)
        v = v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert np.allclose(v, airm.transport(a, b, v0), rtol=1e-5, atol=1e-6)


def test_frechet_mean(rng):
    x = rand_spd(rng, 200, cond=10.0)
    m = airm.frechet_mean(x)
    assert np.abs(airm.log(m, x).mean(0)).max() < 1e-8  # gradient of the variance vanishes
    g = rng.standard_normal((N, N))
    assert np.allclose(airm.frechet_mean(g @ x @ g.T), g @ m @ g.T, rtol=1e-6)  # equivariance
    var = lambda p: (airm.dist(p, x) ** 2).mean()
    assert var(m) < var(x.mean(0)) and var(m) < var(airm.expm(airm.logm(x).mean(0)))
    # two points: the mean is the geodesic midpoint
    assert np.allclose(airm.frechet_mean(x[:2]), airm.geodesic(x[0], x[1], 0.5), rtol=1e-7)


def test_pairwise(rng):
    x = rand_spd(rng, 70)
    d = airm.pairwise_dist(x)
    assert np.allclose(d, d.T, atol=1e-7) and np.abs(np.diag(d)).max() < 1e-6
    assert np.allclose(d[3, 40], airm.dist(x[3], x[40]))
    le = airm.log_euclid_dist(x)
    assert np.allclose(le[3, 40], np.linalg.norm(airm.logm(x[3]) - airm.logm(x[40])))
    assert np.all(le <= d + 1e-6)  # non-positive curvature: log-Euclidean distance is a lower bound
    assert np.allclose(airm.pairwise_dist(x, n_jobs=4), d)
    # commuting matrices: the two distances agree
    q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    c = (q * np.exp(rng.standard_normal((5, 1, N)))) @ q.T
    assert np.allclose(airm.pairwise_dist(c), airm.log_euclid_dist(c), atol=1e-6)


def test_vech(rng):
    v = rand_sym(rng, 7)
    assert airm.vech(v).shape == (7, N * (N + 1) // 2)
    assert np.allclose(airm.unvech(airm.vech(v)), v)
    assert np.allclose(np.linalg.norm(airm.vech(v), axis=-1), np.linalg.norm(v, axis=(-1, -2)))
