import numpy as np
import pytest

from spdcov import airm
from spdcov import embed as em

N = 6


def rand_spd(rng, *shape, n=N, cond=20.0):
    q = np.linalg.qr(rng.standard_normal(shape + (n, n)))[0]
    w = np.exp(rng.uniform(0, np.log(cond), shape + (n,)))
    return (q * w[..., None, :]) @ np.swapaxes(q, -1, -2)


def two_clouds(rng, size=60, n=N, nu=60, sep=3.0):
    """Two Wishart clouds around centres that differ in shape (not in determinant)."""
    a = np.eye(n)
    g = np.diag(np.exp(sep * np.linspace(-0.5, 0.5, n)))
    x = np.concatenate([em.wishart_cloud(a, nu, size, rng), em.wishart_cloud(g, nu, size, rng)])
    return x, np.repeat([0, 1], size)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ---------------------------------------------------------------- transforms and distances

def test_airm_splits_into_level_and_shape(rng):
    x = rand_spd(rng, 40)
    d = em.distance_matrix(x, "airm", n_jobs=1)
    ds = em.distance_matrix(em.unit_det(x), "airm", n_jobs=1)
    lev = em.level(x)
    assert np.allclose(np.linalg.det(em.unit_det(x)), 1.0)
    assert np.allclose(d ** 2, ds ** 2 + N * (lev[:, None] - lev[None]) ** 2, atol=1e-8)


def test_slot_removal_is_an_isometry_within_a_slot_and_centres_each_slot(rng):
    x = rand_spd(rng, 90)
    slot = np.tile(np.arange(3), 30)
    y, means = em.remove_slot(x, slot)
    d, dy = em.distance_matrix(x, "airm", 1), em.distance_matrix(y, "airm", 1)
    same = slot[:, None] == slot[None]
    assert np.allclose(d[same], dy[same], atol=1e-8)
    assert not np.allclose(d[~same], dy[~same], atol=1e-3)
    for k in range(3):   # the Frechet mean of every slot is now the identity
        assert np.allclose(airm.frechet_mean(y[slot == k]), np.eye(N), atol=1e-7)
    # slot means estimated on a subset only use that subset
    fit = np.arange(45)
    m_fit = em.slot_means(x, slot, fit)
    x2 = x.copy()
    x2[45:] = rand_spd(rng, 45)
    assert np.allclose(em.slot_means(x2, slot, fit), m_fit)
    # removing the level and the slot mean commute
    a = em.transform(x, slot, "deslot_unitdet")
    b = em.remove_slot(em.unit_det(x), slot)[0]
    assert np.allclose(a, b, rtol=1e-7)


def test_distance_matrices(rng):
    x = rand_spd(rng, 30)
    for g in em.GEOMETRIES:
        d = em.distance_matrix(x, g, n_jobs=1)
        assert np.allclose(d, d.T) and np.all(np.diag(d) == 0) and np.all(d[~np.eye(30, dtype=bool)] > 0)
        assert np.allclose(em.cross_distance(x[:4], x, g), d[:4], atol=1e-6)
    assert np.isclose(em.distance_matrix(x, "euclid")[2, 7], np.linalg.norm(x[2] - x[7]))
    # invariance: AIRM distances do not change under a change of basis, Euclidean ones do
    gmat = rng.standard_normal((N, N))
    y = gmat @ x @ gmat.T
    assert np.allclose(em.distance_matrix(y, "airm", 1), em.distance_matrix(x, "airm", 1), rtol=1e-6)
    assert not np.allclose(em.distance_matrix(y, "euclid"), em.distance_matrix(x, "euclid"), rtol=1e-2)


def test_descriptors(rng):
    x = rand_spd(rng, 10)
    roots = list("abcdef")
    d = em.descriptors(x, roots, {"g1": ["a", "b"], "g2": ["c", "d", "e"], "g3": ["f"]})
    c = x[3] / np.sqrt(np.outer(np.diag(x[3]), np.diag(x[3])))
    assert np.isclose(d["level"][3], np.log(np.linalg.det(x[3])) / N)
    assert np.isclose(d["avg_corr"][3], c[np.triu_indices(N, 1)].mean())
    assert np.isclose(d["corr_g1_g1"][3], c[0, 1])
    assert np.isclose(d["corr_g1_g2"][3], c[:2, 2:5].mean())
    assert np.isclose(d["eig1_share"][3], np.linalg.eigvalsh(x[3])[-1] / np.trace(x[3]))
    assert "corr_g3_g3" not in d and np.isclose(d["logvar_g_g2"][3], np.log(np.diag(x[3])[2:5]).mean())


# ---------------------------------------------------------------- embeddings on known examples

def circle(rng, n=500, noise=0.03):
    theta = np.sort(rng.uniform(0, 2 * np.pi, n))
    pts = np.c_[np.cos(theta), np.sin(theta)] + noise * rng.standard_normal((n, 2))
    return theta, pts, em.coords_dist(pts)


def r2(target, basis):
    b = np.c_[np.ones(len(basis)), basis]
    res = target - b @ np.linalg.lstsq(b, target, rcond=None)[0]
    return 1 - res.var(0) / target.var(0)


def test_diffusion_map_recovers_a_noisy_circle(rng):
    theta, _, d = circle(rng)
    dm = em.diffusion_map(d, n_components=6, knn=10, decay=2.0)
    assert np.all(np.diff(dm.evals) <= 1e-12) and dm.evals[0] < 1
    assert abs(dm.evals[0] - dm.evals[1]) < 0.05 * (1 - dm.evals[0]) + 1e-3   # the first eigenvalue is double
    # the first pair of coordinates is (cos, sin) of the angle, the second pair the second harmonic
    assert np.all(r2(np.c_[np.cos(theta), np.sin(theta)], dm.psi[:, :2]) > 0.98)
    assert np.all(r2(np.c_[np.cos(2 * theta), np.sin(2 * theta)], dm.psi[:, 2:4]) > 0.95)
    # same answer for other kernel settings, including PHATE's decay
    # (with 5 neighbours the decay-40 kernel is close to a 5-nearest-neighbour graph, which on 500 noisy
    # points is barely connected: lambda_1 = 0.9999 and the first coordinates are not the harmonics)
    for kw in (dict(knn=8, decay=40.0), dict(knn=15, decay=10.0, alpha=0.0)):
        other = em.diffusion_map(d, n_components=2, **kw)
        assert np.all(r2(np.c_[np.cos(theta), np.sin(theta)], other.psi) > 0.97)


def test_diffusion_map_unrolls_a_swiss_roll(rng):
    """A narrow swiss roll is a strip: the first coordinate must be monotone in the arc length along
    the spiral, which the ambient Euclidean coordinates are not."""
    n = 900
    t = np.sort(1.5 * np.pi * (1 + 2 * rng.uniform(0, 1, n)))
    pts = np.c_[t * np.cos(t), 4 * rng.uniform(0, 1, n), t * np.sin(t)] + 0.05 * rng.standard_normal((n, 3))
    arc = 0.5 * (t * np.sqrt(1 + t ** 2) + np.arcsinh(t))
    dm = em.diffusion_map(em.coords_dist(pts), n_components=3, knn=8, decay=40.0)
    from scipy.stats import spearmanr
    assert abs(spearmanr(dm.psi[:, 0], arc)[0]) > 0.97
    mds = em.classical_mds(em.coords_dist(pts), 1)
    assert abs(spearmanr(mds.coords[:, 0], arc)[0]) < 0.5


def test_classical_mds_is_exact_for_euclidean_points(rng):
    pts = rng.standard_normal((80, 3)) * np.array([3.0, 2.0, 1.0])
    d = em.coords_dist(pts)
    mds = em.classical_mds(d, 3)
    assert np.allclose(em.coords_dist(mds.coords), d, atol=1e-8)
    assert np.isclose(mds.explained.sum(), 1.0) and mds.all_evals.min() > -1e-8
    new = rng.standard_normal((7, 3))
    d_new = np.linalg.norm(new[:, None] - pts[None], axis=-1)
    assert np.allclose(np.linalg.norm(mds.extend(d_new)[:, None] - mds.coords[None], axis=-1), d_new, atol=1e-8)
    assert np.allclose(mds.extend(d), mds.coords, atol=1e-8)


def test_nystrom_reproduces_fitted_points_and_agrees_with_re_embedding(rng):
    theta, _, d = circle(rng, n=600)
    test = np.arange(0, 600, 5)
    train = np.setdiff1d(np.arange(600), test)
    dm = em.diffusion_map(d[np.ix_(train, train)], n_components=4)
    # a fitted point extended through its own row gives back its coordinates (eigenvector equation)
    assert np.allclose(dm.extend(d[np.ix_(train, train)], self_included=True), dm.coords, atol=1e-8)
    # held-out points land where an embedding of all points puts them
    full = em.diffusion_map(d, n_components=4)
    f = em.procrustes_fit(full.coords[train, :2], dm.coords[:, :2])
    err = np.linalg.norm(f(dm.extend(d[np.ix_(test, train)])[:, :2]) - full.coords[test, :2], axis=1)
    scale = np.linalg.norm(full.coords[:, :2] - full.coords[:, :2].mean(0), axis=1).mean()
    assert np.median(err) < 0.05 * scale and err.max() < 0.2 * scale


def test_phate_and_kernel_interpolation(rng):
    theta, _, d = circle(rng, n=300)
    y, op = em.phate_embed(d, n_components=2, knn=8, decay=20.0, seed=0)
    assert y.shape == (300, 2)
    ang = np.unwrap(np.arctan2(*(y - y.mean(0)).T))
    assert abs(np.corrcoef(ang, theta)[0, 1]) > 0.99          # the loop is recovered in order
    y2, _ = em.phate_embed(d, n_components=2, knn=8, decay=20.0, seed=0)
    assert np.allclose(y, y2)                                   # fixed seed, same embedding
    test = np.arange(0, 300, 6)
    train = np.setdiff1d(np.arange(300), test)
    yt, _ = em.phate_embed(d[np.ix_(train, train)], n_components=2, knn=8, decay=20.0, seed=0)
    ext = em.kernel_interpolate(d[np.ix_(test, train)], d[np.ix_(train, train)], yt, knn=8, decay=20.0)
    ang_ext = np.arctan2(*(ext - yt.mean(0)).T)
    ang_tr = np.arctan2(*(yt - yt.mean(0)).T)
    nearest = np.abs(theta[test][:, None] - theta[train][None]).argmin(1)
    gap = np.angle(np.exp(1j * (ang_ext - ang_tr[nearest])))
    assert np.abs(gap).max() < 0.15                             # new points land next to their neighbours


def test_airm_embedding_is_invariant_under_congruence(rng):
    x, _ = two_clouds(rng, size=40)
    g = rng.standard_normal((N, N))
    a = em.diffusion_map(em.distance_matrix(x, "airm", 1), 3).coords
    b = em.diffusion_map(em.distance_matrix(g @ x @ g.T, "airm", 1), 3).coords
    assert np.allclose(a, b, atol=1e-6)


# ---------------------------------------------------------------- clustering and nulls

def test_clustering_methods_recover_two_clouds(rng):
    from sklearn.metrics import adjusted_rand_score
    x, truth = two_clouds(rng)
    for geometry in ("airm", "logeuclid"):
        d = em.distance_matrix(x, geometry, 1)
        for method in ("kmedoids", "average", "ward", "kmeans", "spectral"):
            lab = em.cluster(d, 2, method, x=x, geometry=geometry)
            assert adjusted_rand_score(truth, lab) > 0.95, (geometry, method)
        assert em.silhouette(d, truth) > 0.3
    lab, med, cost = em.kmedoids(em.distance_matrix(x, "airm", 1), 2)
    assert len(med) == 2 and lab[med[0]] != lab[med[1]] and cost > 0
    lab, cen, _ = em.geo_kmeans(x, 2, "airm")
    for c in range(2):   # the centres are the Frechet means of their clusters
        assert np.allclose(cen[c], airm.frechet_mean(x[lab == c]), rtol=1e-6)
    key = np.where(truth == 0, 5.0, 1.0)
    assert np.array_equal(em.relabel_by(truth, key), 1 - truth)


def test_wishart_cloud_and_matching(rng):
    m = rand_spd(rng)
    s = em.wishart_cloud(m, 40.0, 4000, rng)
    assert np.allclose(airm.frechet_mean(s), m, rtol=0.03, atol=0.03 * np.abs(m).max())   # centred on M
    raw = em.wishart_cloud(m, 40.0, 20000, rng, centre=False)
    assert np.allclose(raw.mean(0), m, rtol=0.03, atol=0.03 * np.abs(m).max())            # E[W / nu] = I
    disp = float((airm.dist(airm.frechet_mean(s), s) ** 2).mean())
    assert abs(em.wishart_dispersion(N, 40.0) - disp) < 0.05 * disp
    assert abs(em.match_wishart_nu(N, disp) - 40.0) < 3.0
    assert em.wishart_dispersion(N, 10.0) > em.wishart_dispersion(N, 100.0)


def test_tangent_gaussian_null_matches_second_moments_and_has_no_clusters(rng):
    x, truth = two_clouds(rng, size=150)
    m = airm.frechet_mean(x)
    null = em.tangent_gaussian_null(x, rng, size=6000)
    w_x = airm.vech(airm.logm(em.whiten(x, m)))
    w_n = airm.vech(airm.logm(em.whiten(null, m)))
    cov_x = w_x.T @ w_x / len(w_x)
    assert np.abs(w_n.T @ w_n / len(w_n) - cov_x).max() < 0.12 * np.abs(cov_x).max()
    assert np.abs(w_n.mean(0)).max() < 0.1
    # same dispersion, but the two-cluster silhouette of the data beats every null draw
    d = em.distance_matrix(x, "airm", 1)
    s_obs = em.silhouette(d, em.kmedoids(d, 2)[0])
    s_null = []
    for _ in range(19):
        dn = em.distance_matrix(em.tangent_gaussian_null(x, rng), "airm", 1)
        s_null.append(em.silhouette(dn, em.kmedoids(dn, 2)[0]))
    assert s_obs > max(s_null) + 0.05
    # and a single cloud is not flagged: its silhouette sits inside the null range
    one = em.tangent_gaussian_null(x, rng, size=300)
    d1 = em.distance_matrix(one, "airm", 1)
    s_one = em.silhouette(d1, em.kmedoids(d1, 2)[0])
    assert min(s_null) - 0.03 < s_one < max(s_null) + 0.03
    eg = em.euclid_gaussian_null(x, rng, size=5000)
    assert np.allclose(eg.mean(0), x.mean(0), atol=0.1 * np.abs(x.mean(0)).max())


def test_scale_mixture_null_matches_heavy_tails(rng):
    """A single cloud with a few far outliers: the Gaussian null has too thin a radial distribution, the
    scale mixture with the fitted tau reproduces its spread and keeps the second moments."""
    m = np.eye(N)
    z = airm.sym(0.25 * rng.standard_normal((400, N, N))) * np.exp(0.6 * rng.standard_normal(400))[:, None, None]
    x = airm.expm(z)
    tau = em.fit_mixture_tau(x)
    assert 0.35 < tau < 0.85
    assert em.fit_mixture_tau(airm.expm(airm.sym(0.25 * rng.standard_normal((400, N, N))))) < 0.15
    mean = airm.frechet_mean(x)
    cv = lambda s: (lambda d2: d2.std() / d2.mean())(airm.dist(mean, s) ** 2)
    heavy = em.tangent_gaussian_null(x, rng, size=20000, tau=tau)
    gauss = em.tangent_gaussian_null(x, rng, size=20000)
    assert abs(cv(heavy) - cv(x)) < 0.25 * cv(x) and cv(gauss) < 0.6 * cv(x)
    disp = lambda s: float((airm.dist(mean, s) ** 2).mean())
    assert abs(disp(heavy) - disp(x)) < 0.1 * disp(x) and abs(disp(gauss) - disp(x)) < 0.1 * disp(x)


def test_euclid_native_removal(rng):
    x = rand_spd(rng, 80) * np.exp(rng.standard_normal(80))[:, None, None]
    slot = np.tile(np.arange(4), 20)
    x[slot == 0] *= 5.0
    y = em.transform(x, slot, "euclid_native")
    assert np.allclose(y, np.swapaxes(y, -1, -2))
    for k in range(4):   # every slot has the same arithmetic mean, and the scale of each matrix is gone
        assert np.allclose(y[slot == k].mean(0), y.mean(0), atol=1e-10)
    assert np.allclose(em.transform(3.7 * x, slot, "euclid_native"), y)


# ---------------------------------------------------------------- persistence

def markov_labels(rng, t, stay):
    lab = np.zeros(t, int)
    for i in range(1, t):
        lab[i] = lab[i - 1] if rng.uniform() < stay else rng.integers(3)
    return lab


def test_run_lengths_and_transitions():
    lab = np.array([0, 0, 1, 1, 1, 2, 0, 0])
    assert list(em.run_lengths(lab)) == [2, 3, 1, 2]
    c = em.transition_counts(lab, 3)
    assert c.sum() == 7 and c[0, 0] == 2 and c[1, 1] == 2 and c[0, 1] == 1 and c[2, 0] == 1
    valid = np.ones(7, bool); valid[1] = False
    assert em.transition_counts(lab, 3, valid)[0, 1] == 0
    st = em.persistence_stats(lab, 3)
    assert np.isclose(st["stay"], 4 / 7) and np.isclose(st["mean_run"], 2.0)


def test_permutation_test_size_and_power(rng):
    day, slot = np.repeat(np.arange(150), 4), np.tile(np.arange(4), 150)
    p_iid = [em.permutation_persistence(rng.integers(0, 3, 600), 3, day, slot, "all", 199, seed=i)["stay"]["p"] for i in range(60)]
    assert 0.0 < np.mean(np.array(p_iid) < 0.05) < 0.15 and 0.35 < np.mean(p_iid) < 0.65
    sticky = markov_labels(rng, 600, 0.8)
    for how in ("all", "days", "within_slot"):
        out = em.permutation_persistence(sticky, 3, day, slot, how, 199)
        assert out["stay"]["p"] <= 0.01 and out["mutual_info"]["p"] <= 0.01, how
    # labels that only follow the time of day are persistent against 'all' ... but not against the
    # shuffles that keep the time-of-day pattern
    day8, slot8 = np.repeat(np.arange(100), 8), np.tile(np.arange(8), 100)
    tod = np.where(slot8 < 4, 0, 1)
    tod = np.where(rng.uniform(size=800) < 0.1, 2, tod)
    assert em.permutation_persistence(tod, 3, day8, slot8, "all", 199)["stay"]["p"] <= 0.01
    assert em.permutation_persistence(tod, 3, day8, slot8, "days", 199)["stay"]["p"] > 0.05
    assert em.permutation_persistence(tod, 3, day8, slot8, "within_slot", 199)["stay"]["p"] > 0.05


def test_shuffles_keep_what_they_should(rng):
    day, slot = np.repeat(np.arange(50), 4), np.tile(np.arange(4), 50)
    lab = rng.integers(0, 3, 200)
    for how in ("all", "days", "within_slot"):
        assert np.array_equal(np.bincount(em.shuffle_labels(lab, day, slot, how, rng), minlength=3), np.bincount(lab, minlength=3))
    ws = em.shuffle_labels(lab, day, slot, "within_slot", rng)
    for s in range(4):
        assert np.array_equal(np.sort(ws[slot == s]), np.sort(lab[slot == s]))
    dd = em.shuffle_labels(lab, day, slot, "days", rng).reshape(50, 4)
    orig = {tuple(r) for r in lab.reshape(50, 4)}
    assert all(tuple(r) in orig for r in dd)


def test_block_bootstrap_of_regime_stats(rng):
    lab = markov_labels(rng, 2000, 0.9)
    out = em.bootstrap_regime_stats(lab, 3, per_day=4, block_days=20, n_boot=300)
    share, ci = np.array(out["share"]), np.array(out["share_ci"])
    assert np.isclose(share.sum(), 1.0) and np.all(ci[0] <= share + 0.02) and np.all(share - 0.02 <= ci[1])
    tr, tci = np.array(out["transition"]), np.array(out["transition_ci"])
    assert np.allclose(tr.sum(1), 1.0) and np.all(np.diag(tr) > 0.85)
    # the joins between blocks are not counted, so the intervals bracket the true stay probability
    truth = 0.9 + 0.1 / 3
    assert np.all(np.diag(tci[0]) < truth + 0.02) and np.all(np.diag(tci[1]) > truth - 0.02)
    days = em.block_bootstrap_days(100, 10, 5, rng)
    assert days.shape == (5, 100) and np.all((np.diff(days, axis=1) % 100 == 1).mean(1) >= 0.85)


# ---------------------------------------------------------------- comparison measures

def test_trustworthiness_matches_sklearn_and_continuity_is_its_mirror(rng):
    from sklearn.manifold import trustworthiness
    pts = rng.standard_normal((150, 5))
    low = pts[:, :2] + 0.3 * rng.standard_normal((150, 2))
    dh, dl = em.coords_dist(pts), em.coords_dist(low)
    t, c = em.trust_cont(dh, dl, 7)
    assert np.isclose(t, trustworthiness(dh, low, n_neighbors=7, metric="precomputed"), atol=1e-10)
    assert np.isclose(c, em.trust_cont(dl, dh, 7)[0])
    assert em.trust_cont(dh, dh, 7) == (1.0, 1.0)


def test_knn_overlap_procrustes_and_distance_correlation(rng):
    pts = rng.standard_normal((120, 3))
    d = em.coords_dist(pts)
    assert np.all(em.knn_overlap(d, d, 10) == 1.0)
    nn = em.knn_indices(d, 5)
    assert nn.shape == (120, 5) and np.all(nn != np.arange(120)[:, None])
    assert np.isclose(d[0, nn[0, 0]], np.sort(d[0])[1])
    other = em.coords_dist(rng.standard_normal((120, 3)))
    assert em.knn_overlap(d, other, 10).mean() < 0.2
    rot = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    moved = 2.5 * pts @ rot + np.array([1.0, -2.0, 0.5])
    disp, mapped = em.procrustes(pts, moved)
    assert disp < 1e-12 and np.allclose(mapped, pts)
    assert np.allclose(em.procrustes_fit(pts, moved)(moved), pts)
    assert em.procrustes(pts, rng.standard_normal((120, 3)))[0] > 0.8
    assert em.dist_corr(d, 3 * d)["pearson"] > 0.999999 and abs(em.dist_corr(d, other)["spearman"]) < 0.1


# ---------------------------------------------------------------- regime labels as predictors

def regime_series(rng, days=70, per_day=2, n=4):
    """Two shape regimes that alternate in blocks of 10 days, a persistent level, a time-of-day effect."""
    t = days * per_day
    day, slot = np.repeat(np.arange(days), per_day), np.tile(np.arange(per_day), days)
    g = [np.eye(n), np.diag(np.exp(np.linspace(-0.8, 0.8, n)))]
    state = (day // 10) % 2
    lev = np.zeros(t)
    for i in range(1, t):
        lev[i] = 0.9 * lev[i - 1] + 0.2 * rng.standard_normal()
    cov = np.stack([em.wishart_cloud(g[state[i]], 60, 1, rng)[0] * np.exp(lev[i] + 0.5 * slot[i]) for i in range(t)])
    return cov, day, slot, state


def test_regime_forecasts_use_no_future_data_and_find_planted_regimes(rng):
    from spdcov import evaluate as ev
    from spdcov.data import CovSeries
    cov, day, slot, state = regime_series(rng)
    series = CovSeries(cov, day, slot, np.arange(70).astype("datetime64[D]"), list("abcd"), 140, 1, 0.0)
    folds = ev.walk_forward(series, first_train_days=30, test_days=10)
    out = em.regime_forecasts(cov, day, slot, folds, k=2, rolling_days=5)
    test = out["test"]
    assert np.array_equal(test, ev.test_index(folds))
    for name, f in out["F"].items():
        assert np.isfinite(f[test]).all() and np.isnan(f[: test.min()]).all(), name
        assert np.linalg.eigvalsh(f[test]).min() > 0, name
    # no lookahead: replace everything from t0 on by other matrices; forecasts and labels before t0 do not move
    t0 = int(test[len(test) // 2])
    changed = cov.copy()
    changed[t0:] = cov[t0:][rng.permutation(len(cov) - t0)] * 3.0
    out2 = em.regime_forecasts(changed, day, slot, folds, k=2, rolling_days=5)
    before = test[test < t0]
    for name in out["F"]:
        assert np.array_equal(out["F"][name][before], out2["F"][name][before]), name
    assert np.array_equal(out["label"][before], out2["label"][before])
    for q in out["scalar"]:
        for key in ("base", "regime"):
            assert np.array_equal(out["scalar"][q][key][before], out2["scalar"][q][key][before]), (q, key)
    assert not np.allclose(out["F"]["regime"][test[test > t0 + 2]], out2["F"]["regime"][test[test > t0 + 2]])
    # the planted regimes are found out of sample and help predict the next shape; the level bins do not
    for fold in folds:   # cluster numbers are arbitrary within a fold, so agreement is measured fold by fold
        agree = (out["label"][fold.test] == state[fold.test - 1]).mean()
        assert max(agree, 1 - agree) > 0.9
    loss = {name: ev.loss_qlike(f[test], cov[test]).mean() for name, f in out["F"].items()}
    assert loss["regime"] < loss["none"] - 0.05 and loss["regime"] < loss["levelbin"] - 0.05
    assert loss["regime"] < loss["rolling"]      # regimes switch every 10 days: a 5-day window lags behind
    # raw-matrix clustering runs too and gives positive definite forecasts
    raw = em.regime_forecasts(cov, day, slot, folds, k=3, on="raw", geometry="euclid")
    assert np.linalg.eigvalsh(raw["F"]["regime"][test]).min() > 0


# ---------------------------------------------------------------- distance-based anova, segmentation

def test_permanova(rng):
    pts = rng.standard_normal((120, 4))
    groups = np.repeat(np.arange(3), 40)
    pts[groups == 2] += 1.5
    d = em.coords_dist(pts)
    out = em.permanova(d, groups, n_perm=199)
    # for Euclidean points R2 is the classical between-group share of variance
    grand = ((pts - pts.mean(0)) ** 2).sum()
    within = sum(((pts[groups == g] - pts[groups == g].mean(0)) ** 2).sum() for g in range(3))
    assert np.isclose(out["r2"], 1 - within / grand) and out["p"] <= 0.01
    null = em.permanova(d, rng.permutation(groups), n_perm=199)
    assert null["p"] > 0.05 and null["r2"] < 0.06
    # a drift along the sequence makes blocks differ; labels that cycle inside the blocks carry nothing,
    # and the within-block permutation says so
    drift = pts[:, :1] * 0 + np.linspace(0, 6, 120)[:, None]
    dd = em.coords_dist(np.c_[rng.standard_normal((120, 3)), drift])
    cyc = np.tile(np.arange(5), 24)
    assert em.permanova(dd, cyc, n_perm=199, blocks=np.repeat(np.arange(24), 5))["p"] > 0.05
    # points come in units of 4 that share an offset; a label that is constant inside units and unrelated to the
    # offsets looks significant when single points are permuted and is not when whole units are permuted
    off = np.repeat(rng.standard_normal((30, 4)) * 2.0, 4, axis=0)
    du = em.coords_dist(off + 0.3 * rng.standard_normal((120, 4)))
    lab = np.repeat(rng.integers(0, 2, 30), 4)
    lab[:4], lab[4:8] = 0, 1
    unit = np.repeat(np.arange(30), 4)
    p_units = [em.permanova(du, np.repeat(np.random.default_rng(s).permutation(np.repeat([0, 1], 15)), 4), n_perm=99, seed=s, units=unit)["p"] for s in range(20)]
    p_points = [em.permanova(du, np.repeat(np.random.default_rng(s).permutation(np.repeat([0, 1], 15)), 4), n_perm=99, seed=s)["p"] for s in range(20)]
    assert np.mean(np.array(p_units) <= 0.05) <= 0.2 and np.mean(np.array(p_points) <= 0.05) >= 0.5


def test_best_segmentation_finds_planted_breaks(rng):
    w = rng.standard_normal((300, 6))
    w[100:] += 2.0
    w[220:, 0] -= 3.0
    br, rss = em.best_segmentation(w, 2)
    assert abs(br[0] - 100) <= 2 and abs(br[1] - 220) <= 2
    seg = [w[:br[0]], w[br[0]:br[1]], w[br[1]:]]
    assert np.isclose(rss, sum(((s - s.mean(0)) ** 2).sum() for s in seg))
    br1, rss1 = em.best_segmentation(w, 1)
    br3, rss3 = em.best_segmentation(w, 3)
    assert rss3 < rss < rss1 and len(br1) == 1 and len(br3) == 3
    # brute force for one break
    brute = min(range(10, 291), key=lambda b: ((w[:b] - w[:b].mean(0)) ** 2).sum() + ((w[b:] - w[b:].mean(0)) ** 2).sum())
    assert br1[0] == brute


def test_frechet_mean_safe_agrees_with_airm_and_its_fallback_has_zero_gradient(rng, monkeypatch):
    a = rng.normal(size=(40, 5, 5))
    x = np.einsum("nij,nkj->nik", a, a) + 0.5 * np.eye(5)
    ref = airm.frechet_mean(x)
    assert np.allclose(em.frechet_mean_safe(x), ref, atol=1e-6)

    def fail(*args, **kwargs):
        raise RuntimeError("Frechet mean did not converge")

    monkeypatch.setattr(airm, "frechet_mean", fail)       # force the half-step iteration
    m = em.frechet_mean_safe(x)
    grad = airm.logm(em.whiten(x, m)).mean(0)             # zero at the Frechet mean
    assert np.sqrt((grad * grad).sum()) < 1e-6
    assert np.allclose(m, ref, atol=1e-5)


# ---------------------------------------------------------------- round 2: recurrence, returns, detection

def _state(rng, n=N, scale=1.0):
    """A random unit-determinant centre at AIRM distance of order `scale` from the identity."""
    a = rng.standard_normal((n, n)) * scale / np.sqrt(n)
    s = airm.sym(a)
    s = s - np.eye(n) * np.trace(s) / n
    return airm.expm(s)


def _epochs(rng, centres, length=40, nu=40):
    return np.concatenate([em.wishart_cloud(c, nu, length, rng) for c in centres])


def test_recurrence_shares_separate_a_returning_path_from_a_drift(rng):
    a, b = _state(rng), _state(rng)
    bins = ((1, 30), (81, 119))
    back = _epochs(rng, [a, b, a])                                    # returns to the first state
    d = airm.pairwise_dist(back)
    r = em.recurrence_shares(d, np.arange(len(d)), bins, q=0.5)       # 55% of the pairs are within a state
    assert r["81_119"] > 0.8
    t = np.linspace(0, 1, 120)
    s = airm.sym(rng.standard_normal((N, N)))
    drift = np.stack([em.wishart_cloud(airm.expm(3 * u * s), 40, 1, rng)[0] for u in t])
    dd = airm.pairwise_dist(drift)
    assert em.recurrence_shares(dd, np.arange(120), bins)["81_119"] < 0.01
    assert em.recurrence_shares(dd, np.arange(120), bins, q=0.5)["81_119"] < 0.05
    bt = em.recurrence_bootstrap(d, np.arange(len(d)), bins, q=0.5, n_boot=50, seed=1)
    assert bt["81_119"]["q05"] <= bt["81_119"]["share"] <= bt["81_119"]["q95"]
    v = em.variogram(dd ** 2, 1, (1, 50, 100))
    assert v[1].mean() < v[50].mean() < v[100].mean() and len(v[100]) == 20


def test_bootstrap_breaks_recovers_planted_breaks_with_tight_intervals(rng):
    w = rng.standard_normal((300, 12))
    w[100:] += 1.0
    w[210:] -= 1.5
    r = em.bootstrap_breaks(w, 2, n_boot=100, seed=3)
    assert r["breaks"] == [100, 210]
    assert (r["q05"] >= np.array([95, 205])).all() and (r["q95"] <= np.array([105, 215])).all()
    assert (r["share_within_5"] > 0.9).all()
    assert np.allclose(em.step_fit(w, r["breaks"])[150], w[100:210].mean(0))
    assert (em.epoch_labels([100, 210], 300) == np.repeat([0, 1, 2], [100, 110, 90])).all()


def test_sequential_detector_finds_a_planted_change_without_looking_ahead(rng):
    a, b = _state(rng), _state(rng)
    x = _epochs(rng, [a, b], length=80)
    d = airm.pairwise_dist(x)
    quiet = airm.pairwise_dist(_epochs(rng, [a], length=160))
    h = 0.5
    assert em.sequential_detector(quiet, 10, h)[0] == []              # no alarm without a change
    alarms, stat = em.sequential_detector(d, 10, h)
    assert len(alarms) == 1 and 80 <= alarms[0] <= 90                 # found within one window length
    sc = em.score_alarms(alarms, [80])
    assert sc["detected"] == 1 and sc["false_alarms"] == [] and 0 <= sc["delays"][0] <= 10
    # the statistic before the break is near 0, after it near (distance of the centres)^2 / dispersion
    assert np.nanmax(stat[:80]) < h
    # no lookahead: changing everything after day 100 leaves alarms and statistic up to day 100 unchanged
    y = x.copy()
    y[101:] = em.wishart_cloud(_state(rng), 40, len(y) - 101, rng)
    a2, s2 = em.sequential_detector(airm.pairwise_dist(y), 10, h)
    assert [q for q in a2 if q <= 100] == [q for q in alarms if q <= 100]
    assert np.allclose(s2[:101], stat[:101], equal_nan=True)
    # the statistic estimates the squared distance of the means in units of the dispersion
    pts = np.r_[rng.standard_normal((200, 5)), rng.standard_normal((200, 5)) + 2.0]
    e2 = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    assert abs(em.change_statistic(e2, np.arange(200), np.arange(200, 400)) - 20.0 / 5.0) < 0.5


def test_epoch_return_test_finds_a_planted_return_and_no_other(rng):
    s = [_state(rng, scale=2.0) for _ in range(7)]
    # earlier epochs: s0 s1 s2 s3; later epochs: s4, s1 again, s5, s6
    x = _epochs(rng, [s[0], s[1], s[2], s[3], s[4], s[1], s[5], s[6]], length=40, nu=40)
    r = em.epoch_return_test(x, [40, 80, 120], [40, 80, 120], 160, n_boot=60, n_perm=100, perm_block=5, seed=5)
    later = r["later"]
    assert later[1]["verdict"] == "return" and later[1]["nearest_earlier_epoch"] == 1
    assert later[1]["rho_q95"] < 1 and later[1]["p_perm"] <= 0.05 / 4
    assert later[1]["d_nearest_over_same_state"] < 2
    # unrelated states: the nearest of several is often closer than the neighbours (rho < 1), but no earlier
    # epoch is specifically close (large p) and the distance is many times the same-state distance
    assert all(later[j]["verdict"] == "no return" and later[j]["p_perm"] > 0.05 for j in (0, 2, 3))
    assert all(later[j]["d_nearest_over_same_state"] > 5 for j in (0, 2, 3))
    assert r["epoch_mean_distances"].shape == (8, 8) and r["sizes"] == [40] * 8
