import numpy as np
import pytest
import torch

from spdcov import airm
from spdcov import autoencoder as ae

torch.set_num_threads(1)


def rand_spd(rng, *shape, n=5, cond=30.0):
    q = np.linalg.qr(rng.standard_normal(shape + (n, n)))[0]
    w = np.exp(rng.uniform(0, np.log(cond), shape + (n,)))
    return (q * w[..., None, :]) @ np.swapaxes(q, -1, -2)


def rand_sym(rng, *shape, n=5):
    return airm.sym(rng.standard_normal(shape + (n, n)))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ---- torch geometry

def test_torch_vech_matches_numpy(rng):
    v = rand_sym(rng, 6, n=18)
    x = ae.t_vech(torch.as_tensor(v))
    assert np.allclose(x.numpy(), airm.vech(v))
    assert np.allclose(ae.t_unvech(x).numpy(), v)


def test_torch_airm_distance_matches_numpy(rng):
    for n in (3, 18):
        a, b = rand_spd(rng, 12, n=n, cond=500.0), rand_spd(rng, 12, n=n, cond=500.0)
        d2 = ae.airm_dist2_t(torch.as_tensor(a), torch.as_tensor(b)).numpy()
        assert np.allclose(d2, airm.dist(a, b) ** 2, rtol=1e-9)
        # the form used in training: whitened coordinates, input as expm(-X/2), output as vech(Y)
        x, y = airm.logm(a), airm.logm(b)
        d2t = ae.airm_dist2_tangent(torch.as_tensor(airm.expm(-0.5 * x)), torch.as_tensor(airm.vech(y))).numpy()
        assert np.allclose(d2t, airm.dist(a, b) ** 2, rtol=1e-8)
        assert np.allclose(ae.sym_expm(torch.as_tensor(x)).numpy(), a, rtol=1e-9)
        assert np.allclose(ae.sym_logm(torch.as_tensor(a)).numpy(), x, atol=1e-9)


def test_gradcheck_generic_points(rng):
    n = 4
    a = torch.tensor(rand_spd(rng, 2, n=n, cond=10.0), requires_grad=True)
    b = torch.tensor(rand_spd(rng, 2, n=n, cond=10.0), requires_grad=True)
    v = torch.tensor(rand_sym(rng, 2, n=n), requires_grad=True)
    assert torch.autograd.gradcheck(ae.airm_dist2_t, (a, b), eps=1e-6, atol=1e-6)
    assert torch.autograd.gradcheck(ae.sym_expm, (v,), eps=1e-6, atol=1e-6)
    assert torch.autograd.gradcheck(ae.sym_logm, (a,), eps=1e-6, atol=1e-6)
    a_ihalf = torch.as_tensor(airm.expm(-0.5 * rand_sym(rng, 2, n=n)))
    y = torch.tensor(airm.vech(rand_sym(rng, 2, n=n)), requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: ae.airm_dist2_tangent(a_ihalf, t), (y,), eps=1e-6, atol=1e-6)


def test_gradients_at_repeated_eigenvalues(rng):
    n = 4
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    twice = (q * np.array([0.3, 0.3, 0.3, -1.0])) @ q.T  # a triple eigenvalue
    for mat in (np.zeros((n, n)), twice):
        v = torch.tensor(mat, requires_grad=True)
        assert torch.autograd.gradcheck(ae.sym_expm, (v,), eps=1e-6, atol=1e-6)
        s = torch.tensor(airm.expm(mat), requires_grad=True)
        assert torch.autograd.gradcheck(ae.sym_logm, (s,), eps=1e-6, atol=1e-6)
        # differentiating through eigh instead breaks here (NaN at exactly equal eigenvalues, a finite
        # but wrong gradient when they differ in the last bit), which is why the custom function exists
        u = torch.tensor(mat, requires_grad=True)
        w, e = torch.linalg.eigh(u)
        naive, = torch.autograd.grad(((e * torch.exp(w)) @ e.mT)[0, 1], u)
        checked, = torch.autograd.grad(ae.sym_expm(v)[0, 1], v)
        assert not torch.isfinite(naive).all() or (naive - checked).abs().max() > 1e-3
    # perfect reconstruction: the distance is 0, all eigenvalues of A^-1 B equal 1, the gradient is 0
    x = rand_sym(rng, 3, n=n)
    y = torch.tensor(airm.vech(x), requires_grad=True)
    a_ihalf = torch.as_tensor(airm.expm(-0.5 * x))
    d2 = ae.airm_dist2_tangent(a_ihalf, y)
    g, = torch.autograd.grad(d2.sum(), y)
    assert d2.abs().max() < 1e-20 and torch.isfinite(g).all() and g.abs().max() < 1e-9
    assert torch.autograd.gradcheck(lambda t: ae.airm_dist2_tangent(a_ihalf, t), (y,), eps=1e-6, atol=1e-6)
    a = torch.tensor(rand_spd(rng, 2, n=n), requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: ae.airm_dist2_t(t, t.detach()), (a,), eps=1e-6, atol=1e-6)


def test_airm_loss_is_at_least_the_tangent_loss(rng):
    # non-positive curvature: the log-Euclidean distance of the whitened matrices is a lower bound
    x, y = 0.7 * rand_sym(rng, 50, n=6), 0.7 * rand_sym(rng, 50, n=6)
    d2 = ae.airm_dist2_tangent(torch.as_tensor(airm.expm(-0.5 * x)), torch.as_tensor(airm.vech(y))).numpy()
    assert np.all(d2 >= ((x - y) ** 2).sum((-1, -2)) - 1e-9)


# ---- representation

def test_chart_round_trip_is_exact(rng):
    s = rand_spd(rng, 80, n=18, cond=1000.0) * 1e-5  # the scale of realized covariances
    slot = np.tile(np.arange(4), 20)
    for by_slot in (False, True):
        chart = ae.Chart.fit(s[:60], slot[:60], by_slot)
        x = chart.to_x(s, slot)
        assert x.shape == (80, 171)
        back = chart.from_x(x, slot)
        assert np.abs(back / s - 1)[np.abs(s) > 1e-9].max() < 1e-7 and np.allclose(back, s, rtol=1e-8, atol=1e-16)
        assert np.allclose(chart.to_x(back, slot), x, atol=1e-8)
        # the Euclidean norm of x is the AIRM distance to the mean of the matrix's slot
        m = chart.mean[slot if by_slot else np.zeros(80, int)]
        assert np.allclose(np.linalg.norm(x, axis=1), airm.dist(m, s), rtol=1e-8)
        # the training matrices are centred in the chart (definition of the Frechet mean)
        assert np.abs(x[:60].mean(0)).max() < 1e-8
    # deseasonalising is a congruence per slot: distances inside a slot are unchanged
    w = chart.whiten(s, slot)
    assert np.allclose(airm.dist(w[0], w[4]), airm.dist(s[0], s[4]))


def test_decoder_outputs_are_spd(rng):
    s = rand_spd(rng, 40, n=18, cond=1000.0) * 1e-5
    chart = ae.Chart.fit(s)
    torch.manual_seed(0)
    model = ae.SPDAutoencoder(171, 3, linear_skip=True).double()
    out = chart.from_x(model.decode(rng.standard_normal((200, 3))))
    assert np.allclose(out, np.swapaxes(out, -1, -2))
    assert np.linalg.eigvalsh(out).min() > 0
    # far outside any training range the output is expm of a huge matrix: still positive definite in
    # exact arithmetic, but its condition number (here up to 1e18) exceeds double precision
    w = np.linalg.eigvalsh(chart.from_x(model.decode(5.0 * rng.standard_normal((200, 3)))))
    assert np.isfinite(w).all() and (w[:, 0] > -1e-9 * w[:, -1]).all()
    rec = chart.from_x(model.decode(model.encode(chart.to_x(s))))
    assert np.linalg.eigvalsh(rec).min() > 0


# ---- synthetic data with a known two-dimensional latent

def synthetic(rng, n_obs, curved, n=5, sigma=0.05):
    """S = M^(1/2) expm(X) M^(1/2), X = a U1 + b U2 (+ curved terms in U3, U4) + noise, in vech coordinates."""
    p = n * (n + 1) // 2
    gen = np.random.default_rng(123)  # the family is fixed; rng draws the sample
    u = np.linalg.qr(gen.standard_normal((p, 4)))[0].T
    m = rand_spd(gen, n=n, cond=20.0)
    ab = rng.uniform(-1.5, 1.5, (n_obs, 2))
    clean = ab @ u[:2]
    if curved:
        clean = clean + 0.8 * (ab[:, :1] ** 2 - 0.75) * u[2] + 0.8 * ab[:, :1] * ab[:, 1:] * u[3]
    x = clean + sigma * rng.standard_normal((n_obs, p))
    r = airm.sqrtm(m)
    to_s = lambda v: airm.sym(r @ airm.expm(airm.unvech(v)) @ r)
    return to_s(x), to_s(clean), ab, p * sigma ** 2


def recon_error(chart, model, s, target):
    rec = chart.from_x(model.decode(model.encode(chart.to_x(s))))
    return float((airm.dist(rec, target) ** 2).mean())


SPEC = ae.AESpec(latent=2, lr=2e-3, max_steps=4000, patience=40)


def test_linear_family_pca_and_autoencoder_reach_the_noise_level(rng):
    s, clean, _, noise = synthetic(rng, 900, curved=False)
    tr, te = slice(0, 600), slice(600, 900)
    chart = ae.Chart.fit(s[tr])
    x = chart.to_x(s[tr])
    pca = ae.TangentPCA.fit(x, 2)
    net, info = ae.fit_autoencoder(x, None, SPEC, seed=0)
    for model, tol in ((pca, 1.05), (net, 1.3)):
        assert recon_error(chart, model, s[te], s[te]) < tol * noise      # error against the noisy input
        assert recon_error(chart, model, s[te], clean[te]) < 0.4 * noise  # and it removes most of the noise
    assert recon_error(chart, ae.TangentPCA.fit(x, 1), s[te], s[te]) > 10 * noise  # one dimension is not enough


def test_curved_family_autoencoder_beats_pca(rng):
    s, clean, ab, noise = synthetic(rng, 1200, curved=True)
    tr, te = slice(0, 900), slice(900, 1200)
    chart = ae.Chart.fit(s[tr])
    x = chart.to_x(s[tr])
    pca = ae.TangentPCA.fit(x, 2)
    e_pca = recon_error(chart, pca, s[te], s[te])
    assert e_pca > 5 * noise  # the family is not linear in the tangent space
    for recon in ("tangent", "airm"):
        net, _ = ae.fit_autoencoder(x, None, ae.AESpec(latent=2, lr=2e-3, max_steps=4000, patience=40, recon=recon), seed=0)
        e_net = recon_error(chart, net, s[te], s[te])
        assert e_net < 0.3 * e_pca and e_net < 3 * noise, (recon, e_net, e_pca, noise)
    # the geometric term: with the true latent as the target the encoder reproduces it on new points
    net, _ = ae.fit_autoencoder(x, ab[tr], ae.AESpec(latent=2, lam=10.0, lr=2e-3, max_steps=4000, patience=40), seed=0)
    z = net.encode(chart.to_x(s[te]))
    assert 1 - ((z - ab[te]) ** 2).sum() / ((ab[te] - ab[te].mean(0)) ** 2).sum() > 0.97
    assert recon_error(chart, net, s[te], s[te]) < 0.3 * e_pca
    # split latent: one tied coordinate, one free
    net, _ = ae.fit_autoencoder(x, ab[tr], ae.AESpec(latent=2, lam=10.0, n_reg=1, lr=2e-3, max_steps=4000, patience=40), seed=0)
    z = net.encode(chart.to_x(s[te]))
    assert np.corrcoef(z[:, 0], ab[te, 0])[0, 1] > 0.98


def test_pca_initialised_network_starts_at_pca(rng):
    s, _, _, _ = synthetic(rng, 400, curved=True)
    chart = ae.Chart.fit(s)
    x = chart.to_x(s)
    spec = ae.AESpec(latent=2, linear_skip=True, pca_init=True, refit=False, max_steps=0)
    net, info = ae.fit_autoencoder(x, None, spec, seed=0)
    comp = ae.TangentPCA.fit(x[:340], 2).comp  # the fit block (first 85%)
    assert info["best_step"] == 0
    assert np.allclose(net.encode(x), x @ comp.T) and np.allclose(net.decode(net.encode(x)), x @ comp.T @ comp)


# ---- embedding helpers

def test_embedding_helpers(rng):
    e = rng.standard_normal((60, 3))
    rot = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    moved = 2.5 * e @ rot + np.array([1.0, -2.0, 0.5])
    f = ae.procrustes_fit(e, moved)
    assert np.allclose(f(e), moved)
    d = ae._pdist_rows(moved, moved)
    scaled, c = ae.scale_to_distances(e, d)
    assert np.isclose(c, 2.5) and np.allclose(ae._pdist_rows(scaled, scaled), d, atol=1e-6)
    # neighbour scores: a faithful latent scores 1, a random one about 0.5
    q, ref = rng.standard_normal((40, 3)), rng.standard_normal((300, 3))
    d_in = ae._pdist_rows(q, ref)
    good = ae.neighbour_scores(d_in, 3.0 * d_in, k=10)
    assert good == {"trust": 1.0, "cont": 1.0, "knn_overlap": 1.0}
    bad = ae.neighbour_scores(d_in, ae._pdist_rows(rng.standard_normal((40, 3)), rng.standard_normal((300, 3))), k=10)
    assert 0.4 < bad["trust"] < 0.6 and 0.4 < bad["cont"] < 0.6 and bad["knn_overlap"] < 0.15
    assert ae.dist_corr(ae._pdist_rows(q, q), q @ rot)["pearson"] > 0.999999
    # kernel extension: a new point on top of a reference point lands near that point's embedding
    ext = ae.kernel_extend(ae._pdist_rows(ref[:5] + 1e-9, ref), ref)
    assert np.abs(ext - ref[:5]).max() < 0.8
    assert np.allclose(ae.knn_decode(ref[:5], ref, ref, k=1), ref[:5])


def test_phate_on_airm_distances_keeps_neighbours_on_a_geodesic(rng):
    t = np.sort(rng.uniform(-2, 2, 150))
    v = rand_sym(np.random.default_rng(5), n=4)
    s = airm.expm(t[:, None, None] * v)  # points on a geodesic through the identity
    d = ae.metric_distances(s, s, "airm")
    assert np.allclose(d, np.abs(t[:, None] - t[None]) * np.linalg.norm(v), atol=1e-6)
    emb = ae.phate_embedding(d, dims=(2,))[2]
    assert np.array_equal(emb, ae.phate_embedding(d, dims=(3, 2))[2])  # deterministic, also after another dimension
    emb, _ = ae.scale_to_distances(emb, d)
    # PHATE bends a line into an arc, so distances are only roughly kept, but neighbours are
    scores = ae.neighbour_scores(d, ae._pdist_rows(emb, emb), k=10)
    assert scores["trust"] > 0.97 and scores["cont"] > 0.97 and ae.dist_corr(d, emb)["spearman"] > 0.7


def test_path_stats(rng):
    # tangent PCA through the centre of the chart decodes a segment through 0 to a geodesic at constant speed
    pca = ae.TangentPCA(np.zeros(15), np.linalg.qr(rng.standard_normal((15, 2)))[0].T, np.ones(2))
    z = rng.standard_normal((6, 2))
    out = ae.path_stats(pca.decode, -z, z)
    assert np.allclose(out["ratio"], 1.0, atol=1e-9) and out["speed_cv"].max() < 1e-9
    # away from the centre a straight segment in the chart is longer than the geodesic
    out = ae.path_stats(pca.decode, z, z[::-1] + 3.0)
    assert out["ratio"].min() >= 1.0 - 1e-12 and out["ratio"].max() > 1.0001


# ---- no information from the future

def make_series(rng, t=160, n=4, per_day=2):
    v = np.cumsum(0.15 * rng.standard_normal((t, n, n)), 0)
    s = airm.expm(airm.sym(v) * 0.5) * 1e-4
    return s, np.tile(np.arange(per_day), t // per_day)


SPECS = {
    "ae": ae.AESpec(latent=2, max_steps=150, patience=5),
    "grae": ae.AESpec(latent=3, n_reg=2, lam=1.0, max_steps=150, patience=5),
}


def test_nothing_from_test_indices_enters_training(rng):
    s, slot = make_series(rng)
    train = np.arange(120)
    other = s.copy()
    other[120:] = rand_spd(rng, 40, n=4)  # replace everything after the training block
    for by_slot in (False, True):
        a = ae.fit_fold(s, slot, train, SPECS, seed=3, by_slot=by_slot)
        b = ae.fit_fold(other, slot, train, SPECS, seed=3, by_slot=by_slot)
        assert np.array_equal(a["chart"].mean, b["chart"].mean) and np.array_equal(a["targets"][2], b["targets"][2])
        for name in SPECS:
            for u, v in zip(a["models"][name].state_dict().values(), b["models"][name].state_dict().values()):
                assert torch.equal(u, v)
    # the seed matters, and a change inside the training block does change the fit
    c = ae.fit_fold(s, slot, train, SPECS, seed=4, by_slot=True)
    assert not torch.equal(a["models"]["ae"].enc[0].weight, c["models"]["ae"].enc[0].weight)
    changed = s.copy()
    changed[100:120] = rand_spd(rng, 20, n=4)
    assert not np.allclose(ae.fit_fold(changed, slot, train, SPECS, seed=3, by_slot=True)["chart"].mean, a["chart"].mean)


def test_forecasts_do_not_see_the_future(rng):
    s, slot = make_series(rng)
    train, test = np.arange(120), np.arange(120, 160)
    cut = 140
    other = s.copy()
    other[cut:] = rand_spd(rng, 160 - cut, n=4) * 1e-4  # change the future from index `cut` on

    def run(c):
        fit = ae.fit_fold(c, slot, train, SPECS, seed=0, by_slot=True)
        enc = {**fit["models"], "tpca": ae.TangentPCA.fit(fit["x"], 2), "full": ae.Identity()}
        return ae.fold_forecasts(c, slot, train, test, fit["chart"], enc, per_day=2, transport=("grae",))

    fa, meta = run(s)
    fb, _ = run(other)
    assert {"persistence", "ewma_euclid", "grae_ewma_dec", "grae_ewma_res", "grae_ar_dec", "grae_pers_dec", "grae_ewma_tr",
            "tpca_ewma_res", "tpca_ar_resb", "full_ewma_dec", "full_ar_decb", "ewma_euclid_ds"} <= set(fa)
    for name in fa:
        assert np.isnan(fa[name][:120]).all(), name                      # nothing outside the test indices
        assert np.isfinite(fa[name][test]).all(), name
        assert np.linalg.eigvalsh(fa[name][test]).min() > 0, name        # every forecast is SPD
        assert np.array_equal(fa[name][:cut + 1], fb[name][:cut + 1], equal_nan=True), name  # F[t] uses cov[:t] only
        assert not np.allclose(fa[name][cut + 1:], fb[name][cut + 1:]), name
    assert np.array_equal(fa["persistence"][test], s[test - 1])
    # the level correction is one number per fold, fitted on the validation block
    k = meta["tpca_ar_resb"]["level_factor"]
    assert np.allclose(fa["tpca_ar_resb"][test], k * fa["tpca_ar_res"][test]) and 0.5 < k < 2
    # with a chart by slot and weight 1 the deseasonalised EWMA is the last matrix moved to the next slot's mean
    chart = ae.Chart.fit(s[train], slot[train], True)
    f1, _ = ae.fold_forecasts(s, slot, train, test, chart, {}, alphas=(1.0,), per_day=2)
    assert np.allclose(f1["ewma_euclid_ds"][test], chart.unwhiten(chart.whiten(s[test - 1], slot[test - 1]), slot[test]))
    assert np.allclose(f1["ewma_euclid"][test], s[test - 1])


def test_level_factor_is_the_qlike_optimum(rng):
    f, c = rand_spd(rng, 50, n=4), rand_spd(rng, 50, n=4)
    k = ae._level_factor(f, c)
    assert ae._qlike(k * f, c) < min(ae._qlike(1.02 * k * f, c), ae._qlike(0.98 * k * f, c))


def test_ewma_and_har_are_causal(rng):
    z = rng.standard_normal((60, 3))
    f = ae.ewma_forecast(z, 0.3)
    assert np.isnan(f[0]).all() and np.allclose(f[1], z[0]) and np.allclose(f[2], 0.7 * z[0] + 0.3 * z[1])
    assert np.allclose(ae.ewma_forecast(z, 1.0)[1:], z[:-1])
    h = ae.har_design(z, (1, 5, 22))
    assert np.isnan(h[:22]).all() and np.allclose(h[30, :3], z[29]) and np.allclose(h[30, 3:6], z[25:30].mean(0))
    assert np.allclose(h[30, 6:], z[8:30].mean(0))
    z2 = z.copy()
    z2[40:] += 1.0
    assert np.array_equal(ae.har_design(z2)[:41], h[:41], equal_nan=True)
    assert np.array_equal(ae.ewma_forecast(z2, 0.3)[:41], f[:41], equal_nan=True)
