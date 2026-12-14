"""Tests of spdcov/steinfit.py: derivatives against finite differences, the loss used in the fit against the loss of
the forecast that is issued, equivariance, no lookahead, recovery of known coefficients, and the bias of the
least-squares fit under Wishart noise."""
import numpy as np
import pytest

from spdcov import airm
from spdcov import steinfit as sf
from spdcov.evaluate import Fold, loss_qlike
from spdcov.riem_models import Ctx, DiffAR, wishart_log_bias

from tests.test_riem_models import congr, make_folds, noisy_series, rand_spd

EQUIV_TOL = 1e-5     # affine-invariant distance between F(A S A') and A F(S) A' (the fits are iterative)


def rand_sym(rng, *shape, n=4, scale=1.0):
    return scale * airm.sym(rng.standard_normal(shape + (n, n)))


@pytest.fixture(scope="module")
def data():
    cov, slot, day = noisy_series(days=130, per_day=3, n=3, m=25, seed=3)
    return cov, slot, make_folds(day)


def models():
    small = dict(lags=(2, 4), ridges=(0.01, 1.0), maxiter=200)
    return {
        "ls": sf.SteinAR(fit="ls", intercept=None, val="airm", **small),
        "ls_k": sf.SteinAR(fit="ls", **small),
        "st_a": sf.SteinAR(intercept=None, **small),
        "st_ab": sf.SteinAR(**small),
        "st_slot": sf.SteinAR(intercept="slot", **small),
        "st_split": sf.SteinAR(split=True, **small),
        "st_slotcoef": sf.SteinAR(slot_coef=True, **small),
        "st_frame": sf.SteinAR(frame="one", **small),
        "st_frame_slot": sf.SteinAR(frame="slot", intercept="slot", **small),
        "st_decay": sf.SteinAR(shape="decay", P=24, ridges=(0.0,), pairs=((0.5, 0.88), (0.65, 0.92))),
        "hy_frame_slot": sf.SteinAR(fit="hybrid", frame="slot", intercept="slot", **small),
        "ls_slotk": sf.SteinAR(fit="hybrid", intercept="slot", **small),
        "hy_gain": sf.SteinAR(fit="hybrid", gain="one", **small),
        "hy_gain2": sf.SteinAR(fit="hybrid", gain="split", intercept="slot", **small),
        "st_anchor": sf.SteinAR(anchors=(1.0, 10.0), lags=(4,), ridges=(0.01,)),
        "le_hy_gain2": sf.SteinAR(geom="le", fit="hybrid", gain="split", **small),
        "ls_rev": sf.SteinAR(fit="ls", revert=True, **small),
        "st_rev": sf.SteinAR(revert=True, **small),
        "le_ls_rev": sf.SteinAR(geom="le", fit="ls", revert=True, **small),
        "xs_ls_rev_on": sf.AlignedStein(sf.OnlineScale(sf.SteinAR(fit="ls", revert=True, **small), half_lives=(5, 20))),
        "hyw_frame_slot_v": sf.SteinAR(fit="hybrid", frame="slot", intercept="slot", clip=0.95, frame_ridges=(0.1, 1.0, 10.0),
                                       lags=(2, 4), ridges=(0.01,)),
        "xs_hyw_frame_slot": sf.AlignedStein(sf.SteinAR(fit="hybrid", frame="slot", intercept="slot", clip=0.95, **small)),
        "staw_frame_slot": sf.SteinAR(anchors=(1.0, 10.0), frame="slot", intercept="slot", clip=0.95, lags=(4,), ridges=(0.01,)),
        "stw_ab": sf.SteinAR(clip=0.95, **small),
        "stw_ab_recal": sf.SteinAR(clip=0.95, recal=True, **small),
        "x_stw": sf.AlignedStein(sf.SteinAR(clip=0.95, **small), stretch=False),
        "xs_hy_frame": sf.AlignedStein(sf.SteinAR(fit="hybrid", frame="one", **small), stretch=True),
        "st_le": sf.SteinAR(geom="le", **small),
        "st_levels": sf.LevelsAR(alphas=(0.2, 0.5), lags=(2, 4), ridges=(0.1,)),
        "st_online": sf.OnlineScale(sf.SteinAR(**small), (2, 10)),
        "x_st": sf.AlignedStein(sf.SteinAR(**small), stretch=False),
        "xs_st": sf.AlignedStein(sf.SteinAR(**small), stretch=True),
        "xs_ls": sf.AlignedStein(sf.SteinAR(fit="ls", **small), stretch=True),
        "xs_st_le": sf.AlignedStein(sf.SteinAR(geom="le", **small), stretch=True),
        "xs_st_online": sf.AlignedStein(sf.OnlineScale(sf.SteinAR(intercept="slot", **small), (2, 10)), stretch=True),
    }


EQUIVARIANT = ("ls", "ls_k", "st_a", "st_ab", "st_slot", "st_split", "st_slotcoef", "st_frame", "st_frame_slot", "st_decay",
               "hy_frame_slot", "ls_slotk", "stw_ab", "stw_ab_recal", "x_stw", "xs_hy_frame", "hy_gain", "hy_gain2", "st_anchor", "ls_rev", "st_rev", "xs_ls_rev_on",
               "hyw_frame_slot_v", "xs_hyw_frame_slot", "staw_frame_slot",
               "st_levels", "st_online", "x_st", "xs_st", "xs_ls", "xs_st_online")


def run(cov, slot, folds, names=None):
    ctx = Ctx(cov, slot)
    F, P = {}, {}
    for name, m in models().items():
        if names is not None and name not in names:
            continue
        f = np.full(cov.shape, np.nan)
        P[name] = []
        for fold in folds:
            p = m.fit(ctx, fold.train)
            f[fold.test] = m.predict(ctx, p, fold.test)
            P[name].append(m.describe(p))
            ctx.clear_fold()
        F[name] = f
    return F, P


@pytest.fixture(scope="module")
def baseline(data):
    cov, slot, folds = data
    return run(cov, slot, folds)


# ------------------------------------------------------------------------------------------ matrix calculus

def test_divided_differences_and_frechet_derivatives():
    rng = np.random.default_rng(0)
    x = np.array([0.3, 0.3 + 1e-9, -1.2, 2.0])
    d = sf.exp_dd(x)
    assert np.allclose(np.diag(d), np.exp(x))
    assert np.isclose(d[0, 1], np.exp(0.3), rtol=1e-8)
    assert np.isclose(d[0, 2], (np.exp(0.3) - np.exp(-1.2)) / 1.5)
    u, h = rand_sym(rng, 5), rand_sym(rng, 5)
    eps = 1e-6
    fd = (airm.expm(u + eps * h) - airm.expm(u - eps * h)) / (2 * eps)
    assert np.abs(sf.dexp(u, h) - fd).max() < 1e-7 * np.abs(fd).max()
    f = airm.expm(u)
    fd = (airm.logm(f + eps * h) - airm.logm(f - eps * h)) / (2 * eps)
    assert np.abs(sf.dlog(f, h) - fd).max() < 1e-7 * np.abs(fd).max()
    assert np.allclose(sf.dlog(f, sf.dexp(u, h)), h, atol=1e-9)
    k = rand_sym(rng, 5)                                    # self-adjoint
    assert np.isclose((sf.dexp(u, h) * k).sum(), (h * sf.dexp(u, k)).sum())


@pytest.mark.parametrize("mode", ["chart", "chart_power", "based", "based_power"])
def test_stein_terms_gradient_against_finite_differences(mode):
    rng = np.random.default_rng(1)
    m, n = 6, 4
    U, C = rand_sym(rng, m, n=n, scale=0.4), rand_spd(rng, m, n=n, cond=10.0)
    root = airm.sqrtm(rand_spd(rng, m, n=n, cond=5.0)) if mode.startswith("based") else None
    power = rng.uniform(0.7, 1.4, m) if mode.endswith("power") else None
    A, B, dA, cB = sf.stein_terms(U, C, root, power)
    # the two parts are those of the forecast that the mode describes
    if root is None:
        F = airm.expm(U if power is None else U / power[:, None, None])
    else:
        F = root @ airm.expm(U) @ root
        if power is not None:
            w, q = np.linalg.eigh(F)
            F = (q * (w ** (1 / power)[:, None])[:, None, :]) @ np.swapaxes(q, -1, -2)
    assert np.allclose(A, np.trace(np.linalg.solve(F, C), axis1=-1, axis2=-2), rtol=1e-10)
    assert np.allclose(B, np.linalg.slogdet(F)[1], rtol=1e-10, atol=1e-10)
    eps = 1e-6
    for _ in range(4):
        H = rand_sym(rng, m, n=n)
        Ap, Bp, _, _ = sf.stein_terms(U + eps * H, C, root, power, grad=False)
        Am, Bm, _, _ = sf.stein_terms(U - eps * H, C, root, power, grad=False)
        fdA, fdB = (Ap - Am) / (2 * eps), (Bp - Bm) / (2 * eps)
        gA = (dA * H).sum((-1, -2))
        gB = cB * np.trace(H, axis1=-1, axis2=-2)
        assert np.abs(gA - fdA).max() < 1e-6 * np.abs(fdA).max()
        assert np.abs(gB - fdB).max() < 1e-6 * max(np.abs(fdB).max(), 1e-3)


def _fit_pieces(model, ctx, rows, h):
    fold = model._fold(ctx, rows)
    D = model._data(ctx, h, rows, fold)
    return D, model._zero(D)


@pytest.mark.parametrize("name", ["st_a", "st_ab", "st_slot", "st_split", "st_slotcoef", "st_frame", "st_frame_slot", "st_decay",
                                  "st_le", "st_levels", "xs_st", "xs_st_le", "x_st", "hy_gain", "hy_gain2", "le_hy_gain2",
                                  "hy_frame_slot", "st_rev"])
def test_objective_gradient_against_finite_differences(data, name):
    """Directional derivatives of the penalised mean Stein loss in all parameters, central differences."""
    cov, slot, folds = data
    rng = np.random.default_rng(2)
    model = models()[name]
    ctx = Ctx(cov, slot)
    train = folds[0].train
    if isinstance(model, sf.AlignedStein):
        ctx, model = model._tf(ctx, train).ctx, model.base
    rows = train[train >= model.warm(ctx)]
    h = model.grid(ctx)[0]
    D, like = _fit_pieces(model, ctx, rows, h)
    x0 = 0.1 * rng.standard_normal(model._pack(like).size)
    s2 = model._penalty_scale(D)
    f0, g = model._objective(x0, like, D, 0.3, s2)
    assert np.isfinite(f0)
    eps = 1e-6
    for _ in range(6):
        v = rng.standard_normal(x0.size)
        v /= np.linalg.norm(v)
        fd = (model._objective(x0 + eps * v, like, D, 0.3, s2)[0] - model._objective(x0 - eps * v, like, D, 0.3, s2)[0]) / (2 * eps)
        assert abs(g @ v - fd) < 1e-6 * max(abs(fd), 1e-2), (name, g @ v, fd)


def test_anchored_and_partial_objective_gradient(data):
    """The anchored penalty, and the gradient over a subset of the parameters with the others fixed (fit "hybrid")."""
    cov, slot, folds = data
    rng = np.random.default_rng(6)
    ctx = Ctx(cov, slot)
    model = sf.SteinAR(anchors=(2.0,), lags=(4,), ridges=(0.01,))
    rows = folds[0].train[folds[0].train >= model.warm(ctx)]
    D, like = _fit_pieces(model, ctx, rows, model.grid(ctx)[0])
    x0 = 0.1 * rng.standard_normal(model._pack(like).size)
    anchor = (2.0, 0.2 * rng.standard_normal(4))
    v = rng.standard_normal(x0.size)
    g = model._objective(x0, like, D, 0.0, 1.3, None, anchor)[1]
    fd = (model._objective(x0 + 1e-6 * v, like, D, 0.0, 1.3, None, anchor)[0] - model._objective(x0 - 1e-6 * v, like, D, 0.0, 1.3, None, anchor)[0]) / 2e-6
    assert abs(g @ v - fd) < 1e-6 * max(abs(fd), 1e-2)
    model = sf.SteinAR(fit="hybrid", frame="one", gain="split", lags=(4,), ridges=(0.01,))
    D, th = _fit_pieces(model, ctx, rows, model.grid(ctx)[0])
    th = {k: 0.1 * rng.standard_normal(v.shape) for k, v in th.items()}
    like, fixed = {k: th[k] for k in ("b", "B", "g")}, {"a": th["a"]}
    x0 = model._pack(like)
    v = rng.standard_normal(x0.size)
    g = model._objective(x0, like, D, 0.1, 1.0, fixed)[1]
    assert g.size == x0.size
    fd = (model._objective(x0 + 1e-6 * v, like, D, 0.1, 1.0, fixed)[0] - model._objective(x0 - 1e-6 * v, like, D, 0.1, 1.0, fixed)[0]) / 2e-6
    assert abs(g @ v - fd) < 1e-6 * max(abs(fd), 1e-2)


def test_weighted_objective_gradient(data):
    cov, slot, folds = data
    rng = np.random.default_rng(5)
    model = sf.SteinAR(lags=(4,), ridges=(0.1,), weights=lambda ctx, rows: 0.5 + (rows % 3))
    ctx = Ctx(cov, slot)
    rows = folds[0].train[folds[0].train >= model.warm(ctx)]
    D, like = _fit_pieces(model, ctx, rows, model.grid(ctx)[0])
    x0 = 0.1 * rng.standard_normal(model._pack(like).size)
    f0, g = model._objective(x0, like, D, 0.1, 1.0)
    v = rng.standard_normal(x0.size)
    fd = (model._objective(x0 + 1e-6 * v, like, D, 0.1, 1.0)[0] - model._objective(x0 - 1e-6 * v, like, D, 0.1, 1.0)[0]) / 2e-6
    assert abs(g @ v - fd) < 1e-6 * abs(fd)


def test_fitted_loss_is_the_loss_of_the_issued_forecast(data):
    """The mean loss the optimiser sees equals evaluate.loss_qlike of the forecasts returned by predict, in the
    original coordinates, for every mode (whitened target, log chart, alignment with and without the power map)."""
    cov, slot, folds = data
    train = folds[0].train
    for name, model in models().items():
        if isinstance(model, sf.OnlineScale) or (isinstance(model, sf.AlignedStein) and isinstance(model.base, sf.OnlineScale)):
            continue
        ctx = Ctx(cov, slot)
        p = model.fit(ctx, train)
        inner, sub = (model.base, model._tf(ctx, train).ctx) if isinstance(model, sf.AlignedStein) else (model, ctx)
        pp = p["base"] if isinstance(model, sf.AlignedStein) else p
        rows = train[train >= inner.warm(sub)]
        D = inner._data(sub, pp["h"], rows, pp["fold"])
        internal = inner._loss_rows(pp["theta"], D)[0]
        issued = loss_qlike(model.predict(ctx, p, rows), cov[rows])
        assert np.allclose(internal, issued, rtol=1e-7, atol=1e-8), name
        assert np.isclose(internal.mean(), pp["train_loss"]), name
        if name in ("ls_slotk", "stw_ab_recal"):          # intercepts in closed form: the training ratio is one in every slot
            rho = np.trace(np.linalg.solve(model.predict(ctx, p, rows), cov[rows]), axis1=-1, axis2=-2) / cov.shape[-1]
            for j in range(3 if name == "ls_slotk" else 0):
                assert abs(rho[slot[rows] == j].mean() - 1) < 1e-9, (name, j)
            assert abs(rho.mean() - 1) < 1e-9, name


def test_stein_fit_lowers_the_training_loss_and_calibrates_the_scale(data, baseline):
    cov, slot, folds = data
    F, P = baseline
    for name in ("st_a", "st_ab", "st_slot", "st_split", "st_frame", "st_decay", "st_le", "xs_st", "hy_frame_slot", "xs_hy_frame", "hy_gain", "hy_gain2",
                 "st_anchor"):
        for d in P[name]:
            assert d["objective"] <= d["objective_start"] + 1e-9, name      # mean loss plus the ridge penalty
            assert d["grad_max"] < 1e-3, (name, d["grad_max"])
    # first-order condition of the intercept: the training mean of tr(F^-1 S)/n is one
    ctx = Ctx(cov, slot)
    m = models()["st_ab"]
    p = m.fit(ctx, folds[0].train)
    rows = folds[0].train[folds[0].train >= m.warm(ctx)]
    rho = np.trace(np.linalg.solve(m.predict(ctx, p, rows), cov[rows]), axis1=-1, axis2=-2) / cov.shape[-1]
    assert abs(rho.mean() - 1) < 1e-4


# ------------------------------------------------------------------------------------------ generic properties

def test_forecasts_are_spd_and_complete(data, baseline):
    cov, slot, folds = data
    F, _ = baseline
    idx = np.concatenate([f.test for f in folds])
    for name, f in F.items():
        ft = f[idx]
        assert np.isfinite(ft).all(), name
        assert np.allclose(ft, np.swapaxes(ft, -1, -2), rtol=1e-9, atol=1e-18), name
        assert np.linalg.eigvalsh(ft)[:, 0].min() > 0, name


def test_least_squares_fit_is_the_frozen_model(data):
    """fit "ls" without intercept and with validation by affine-invariant distance reproduces riem_models.DiffAR."""
    cov, slot, folds = data
    lags, ridges = (1, 2, 4), (0.0, 0.01, 0.1, 1.0)
    mine = sf.SteinAR(fit="ls", intercept=None, val="airm", lags=lags, ridges=ridges)
    ref = DiffAR("airm", lags=lags, ridges=ridges)
    ctx = Ctx(cov, slot)
    for fold in folds[:2]:
        p, q = mine.fit(ctx, fold.train), ref.fit(ctx, fold.train)
        assert p["h"] == q["h"]
        assert np.allclose(p["theta"]["a"], q["coef"]["a"], rtol=1e-8, atol=1e-10)
        a, b = mine.predict(ctx, p, fold.test), ref.predict(ctx, q, fold.test)
        assert airm.dist(a, b).max() < 1e-8


def test_no_lookahead(data, baseline):
    """Replacing the matrices from t0 on leaves the forecasts of every index before t0 unchanged; replacing a whole
    test block leaves everything fitted on the rows before it unchanged."""
    cov, slot, folds = data
    F, P = baseline
    rng = np.random.default_rng(7)
    fold = folds[1]
    t0 = int(fold.test[len(fold.test) // 2])
    cov2 = cov.copy()
    cov2[t0:] = rand_spd(rng, len(cov) - t0, n=cov.shape[-1], cond=50.0) * 1e-4
    F2, P2 = run(cov2, slot, folds[:2])
    before = np.concatenate([folds[0].test, fold.test[fold.test < t0]])
    after = fold.test[fold.test > t0]
    for name in F:
        assert np.array_equal(F[name][before], F2[name][before]) or \
            np.abs(F[name][before] - F2[name][before]).max() <= 1e-12 * np.abs(F[name][before]).max(), name
        assert not np.allclose(F[name][after], F2[name][after]), name
    cov3 = cov.copy()
    cov3[fold.test[0]:] = rand_spd(rng, len(cov) - fold.test[0], n=cov.shape[-1], cond=50.0) * 1e-4
    F3, P3 = run(cov3, slot, folds[:2])
    for name in F:
        for i in range(2):
            a, b = P[name][i], P3[name][i]
            assert a["h"] == b["h"], name
            assert np.allclose(a["a"], b["a"], rtol=1e-10, atol=1e-12), name
            if "b" in a:
                assert np.allclose(a["b"], b["b"], rtol=1e-10, atol=1e-12), name


def test_equivariance_under_random_invertible_maps(data, baseline):
    """F(A S A') = A F(S) A' for the intrinsic models, with A random and not orthogonal (condition number about 30).
    The fit is iterative, so the agreement is to EQUIV_TOL in affine-invariant distance, not to rounding."""
    cov, slot, folds = data
    F, P = baseline
    rng = np.random.default_rng(11)
    n = cov.shape[-1]
    u, _ = np.linalg.qr(rng.standard_normal((n, n)))
    v, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = u @ np.diag(np.exp(np.linspace(-1.7, 1.7, n))) @ v.T
    cov2 = A @ cov @ A.T
    F2, P2 = run(cov2, slot, folds[:2], names=EQUIVARIANT + ("st_le",))
    idx = np.concatenate([f.test for f in folds[:2]])
    worst = {}
    for name in EQUIVARIANT:
        worst[name] = float(airm.dist(F2[name][idx], A @ F[name][idx] @ A.T).max())
        assert worst[name] < EQUIV_TOL, (name, worst[name])
        assert [d["h"] for d in P2[name]] == [d["h"] for d in P[name][:2]], name
    # the log-chart twin is not equivariant under a general A (it is under rotations)
    assert airm.dist(F2["st_le"][idx], A @ F["st_le"][idx] @ A.T).max() > 100 * EQUIV_TOL
    R = u
    F3, _ = run(R @ cov @ R.T, slot, folds[:1], names=("st_le",))
    assert airm.dist(F3["st_le"][folds[0].test], R @ F["st_le"][folds[0].test] @ R.T).max() < EQUIV_TOL


def test_log_determinant_of_the_forecast_is_pinned_without_an_intercept(data):
    """log det F_t = log det S_{t-1} + sum_k a_k tr X[t, k] for any coefficients: the lag coefficients cannot move
    the mean level of the forecast."""
    cov, slot, folds = data
    rng = np.random.default_rng(3)
    m = sf.SteinAR(intercept=None, lags=(4,), ridges=(0.0,))
    ctx = Ctx(cov, slot)
    p = m.fit(ctx, folds[0].train)
    p["theta"]["a"] = rng.standard_normal(4) * 0.4
    idx = folds[0].test
    f = m.predict(ctx, p, idx)
    x = sf.step_features(ctx, "airm", 4)["trX"][idx]
    assert np.allclose(np.linalg.slogdet(f)[1], np.linalg.slogdet(cov[idx - 1])[1] + x @ p["theta"]["a"], rtol=1e-10)


# ------------------------------------------------------------------------------------------ synthetic truth

def wishart(rng, m, n, size):
    x = rng.standard_normal((size, m, n))
    return np.swapaxes(x, -1, -2) @ x / m


def simulate_episodes(a, b, n=3, m=40, episodes=3000, seed=0):
    """Independent short episodes. In each, p + 1 matrices are noisy measurements of one random covariance, and the
    last one is S_t = G^(1/2) W G^(1/2) with G = e^b Exp_{S_{t-1}}(sum_k a_k Gamma(V_{t-2-k})) and W Wishart with mean
    I: the conditional mean of S_t is G, so (a, b) minimise the expected Stein loss. (One long path of this model is
    a product of random matrices and its condition number grows without bound, hence the episodes.) Returns the
    series and the indices of the last matrix of every episode."""
    rng = np.random.default_rng(seed)
    p = len(a)
    L = p + 2
    cov = np.empty((episodes * L, n, n))
    for e in range(episodes):
        r = airm.sqrtm(rand_spd(rng, n=n, cond=20.0))
        w = wishart(rng, m, n, L)
        s = airm.sym(r @ w[:-1] @ r)
        base = s[-1]
        u = np.zeros((n, n))
        for k in range(p):
            j = p - 1 - k                                   # the step from s[j] to s[j + 1]
            u += a[k] * airm.transport(s[j], base, airm.log(s[j], s[j + 1]))
        g = airm.sqrtm(np.exp(b) * airm.exp(base, u))
        cov[e * L:e * L + L - 1] = s
        cov[e * L + L - 1] = airm.sym(g @ w[-1] @ g)
    return cov, np.arange(L - 1, episodes * L, L)


def test_recovery_of_known_coefficients():
    """Data generated by the model with multiplicative Wishart noise. The Stein fit returns the lag coefficients and
    the intercept. The least-squares fit is run on the same rows for comparison."""
    a_true, b_true, n, m = np.array([-0.5, -0.2]), 0.15, 3, 40
    err_st, err_ls = [], []
    for seed in range(3):
        cov, last = simulate_episodes(a_true, b_true, n=n, m=m, episodes=3000, seed=seed)
        ctx = Ctx(cov, np.zeros(len(cov), int))
        st = sf.SteinAR(lags=(2,), ridges=(0.0,), maxiter=500)
        p = st.fit(ctx, last)
        assert p["n_fit"] == len(last)
        err_st.append(np.r_[p["theta"]["a"] - a_true, p["theta"]["b"] - b_true])
        q = sf.SteinAR(fit="ls", lags=(2,), ridges=(0.0,)).fit(ctx, last)
        err_ls.append(np.r_[q["theta"]["a"] - a_true, q["theta"]["b"] - b_true])
    err_st, err_ls = np.array(err_st), np.array(err_ls)
    print("stein", err_st.round(4).tolist(), "ls", err_ls.round(4).tolist())
    assert np.abs(err_st.mean(0)).max() < 0.01, err_st
    assert np.abs(err_st).max() < 0.02, err_st


def test_least_squares_is_biased_under_wishart_noise_and_stein_is_not():
    """Constant covariance, Wishart noise. Every model of the family forecasts a weighted geometric mean of past
    matrices, whose centre is exp(c) Sigma with c = wishart_log_bias < 0. The least-squares fit (the frozen model)
    therefore issues forecasts that are too small by that factor: measured against the TRUE covariance,
    tr(F^-1 Sigma)/n is about exp(-c) > 1. The Stein fit with the intercept has it at one, and a lower expected Stein
    loss against the truth. The Stein fit of the lag coefficients alone cannot remove the bias (the level is pinned)."""
    n, m, T, P = 6, 20, 6000, 8
    rng = np.random.default_rng(0)
    sigma = rand_spd(rng, n=n, cond=50.0)
    r = airm.sqrtm(sigma)
    cov = airm.sym(r @ wishart(rng, m, n, T) @ r)
    ctx = Ctx(cov, np.zeros(T, int))
    train, test = np.arange(T // 2), np.arange(T // 2, T)
    c = wishart_log_bias(m, n)
    out = {}
    for name, model in {"ls": sf.SteinAR(fit="ls", intercept=None, lags=(P,), ridges=(0.0,)),
                        "st_a": sf.SteinAR(intercept=None, lags=(P,), ridges=(0.0,)),
                        "st_ab": sf.SteinAR(lags=(P,), ridges=(0.0,))}.items():
        p = model.fit(ctx, train)
        f = model.predict(ctx, p, test)
        ratio = np.trace(np.linalg.solve(f, np.broadcast_to(sigma, f.shape)), axis1=-1, axis2=-2) / n
        out[name] = {"ratio": float(ratio.mean()), "loss": float(loss_qlike(f, np.broadcast_to(sigma, f.shape)).mean()),
                     "level": float((np.linalg.slogdet(f)[1] - np.linalg.slogdet(sigma)[1]).mean() / n), "b": p["theta"].get("b")}
    # least squares: too small by exp(c) (plus the dispersion of a mean of nine noisy matrices)
    assert out["ls"]["ratio"] > np.exp(-c) > 1.15
    assert abs(out["ls"]["level"] - c) < 0.01
    # the level cannot be moved by the lag coefficients
    assert abs(out["st_a"]["level"] - c) < 0.01
    assert out["st_a"]["ratio"] > 1.1
    # with the intercept the Stein fit is calibrated against the truth and has the lowest loss against it
    assert abs(out["st_ab"]["ratio"] - 1.0) < 0.01, out
    assert out["st_ab"]["loss"] < 0.7 * out["ls"]["loss"], out
    assert out["st_ab"]["loss"] < out["st_a"]["loss"], out
    assert abs(float(out["st_ab"]["b"][0]) + c) < 0.05


def test_hybrid_keeps_least_squares_dynamics_and_winsorising_bounds_the_target(data):
    cov, slot, folds = data
    ctx = Ctx(cov, slot)
    train = folds[0].train
    hy = sf.SteinAR(fit="hybrid", frame="one", lags=(4,), ridges=(0.01,))
    p = hy.fit(ctx, train)
    assert np.array_equal(p["theta"]["a"], p["ls_a"])
    assert np.abs(p["theta"]["B"]).max() > 0 and p["objective"] < p["objective_start"]
    gm = sf.SteinAR(fit="hybrid", gain="split", lags=(4,), ridges=(0.01,))
    p = gm.fit(ctx, train)
    assert np.array_equal(p["theta"]["a"], p["ls_a"]) and p["theta"]["g"].shape == (2,)
    assert p["objective"] <= p["objective_start"]
    weak, strong = (sf.SteinAR(anchors=(mu,), lags=(4,), ridges=(0.01,)).fit(ctx, train) for mu in (1e-3, 1e4))
    free = sf.SteinAR(lags=(4,), ridges=(0.0,)).fit(ctx, train)
    assert np.abs(strong["theta"]["a"] - strong["ls_a"]).max() < 1e-3      # a large anchor is the least-squares fit
    assert np.abs(weak["theta"]["a"] - free["theta"]["a"]).max() < 1e-2    # a small one is the free Stein fit
    w = sf.SteinAR(clip=0.9, lags=(4,), ridges=(0.01,))
    rows = train[train >= w.warm(ctx)]
    D = w._data(ctx, {"p": 4, "ridge": 0.01}, rows, w._fold(ctx, rows))
    before = np.abs(np.log(np.linalg.eigvalsh(D.C))).max(-1)
    keep = w._winsorise(D)
    after = np.abs(np.log(np.linalg.eigvalsh(D.C))).max(-1)
    assert np.isclose(keep["threshold"], np.quantile(before, 0.9))
    assert after.max() <= keep["threshold"] + 1e-9
    assert np.allclose(after[before <= keep["threshold"]], before[before <= keep["threshold"]])
    assert keep["n_clipped"] == int((before > keep["threshold"]).sum())
    assert np.allclose(D.ld, np.linalg.slogdet(D.C)[1])
    # the aligned design with the power map: the winsorised target is bounded in the frame of the forecast's start
    al = sf.AlignedStein(w)
    sub = al._tf(ctx, train).ctx
    D = w._data(sub, {"p": 4, "ridge": 0.01}, rows, w._fold(sub, rows))
    assert D.based
    start = w.predict(sub, {"h": {"p": 4, "ridge": 0.01}, "fold": w._fold(sub, rows), "theta": {"a": np.zeros(4), "b": np.zeros(1)}}, rows)
    dist = lambda c: np.abs(np.log(np.linalg.eigvals(np.linalg.solve(start, c)).real)).max(-1)
    before = dist(D.C)
    keep = w._winsorise(D)
    after = dist(D.C)
    assert np.isclose(keep["threshold"], np.quantile(before, 0.9)) and after.max() <= keep["threshold"] + 1e-8
    assert np.allclose(after[before <= keep["threshold"]], before[before <= keep["threshold"]])


def test_frozen_models_no_lookahead_equivariance_and_sizes():
    """The two models of experiments/r3_stein_final.py: a changed future leaves the earlier forecasts unchanged, the
    forecasts are equivariant under a random invertible map, and the models run at 6 and at 17 assets."""
    from experiments import r3_stein_final as fin
    names = list(fin.make())
    assert names == ["r3_stein_plain", "r3_stein_aligned"]
    rng = np.random.default_rng(13)
    for n, m, check in ((6, 30, True), (17, 60, False)):
        cov, slot, day = noisy_series(days=130, per_day=3, n=n, m=m, seed=5)
        fold = make_folds(day)[0]
        t0 = int(fold.test[len(fold.test) // 2])
        cov2 = cov.copy()
        cov2[t0:] = rand_spd(rng, len(cov) - t0, n=n, cond=50.0) * 1e-4
        u, _ = np.linalg.qr(rng.standard_normal((n, n)))
        v, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = u @ np.diag(np.exp(np.linspace(-1.0, 1.0, n))) @ v.T
        for name in names:
            f = {}
            for tag, c in (("base", cov), ("future", cov2), ("mapped", A @ cov @ A.T)) if check else (("base", cov),):
                model = fin.make()[name]
                ctx = Ctx(c, slot)
                f[tag] = model.predict(ctx, model.fit(ctx, fold.train), fold.test)
            assert np.isfinite(f["base"]).all() and np.linalg.eigvalsh(f["base"])[:, 0].min() > 0, (name, n)
            if check:
                before, after = fold.test < t0, fold.test > t0
                assert np.abs(f["base"][before] - f["future"][before]).max() <= 1e-12 * np.abs(f["base"][before]).max(), name
                assert not np.allclose(f["base"][after], f["future"][after]), name
                assert airm.dist(f["mapped"], A @ f["base"] @ A.T).max() < 10 * EQUIV_TOL, name


def test_implied_weights_and_online_kappa():
    a = np.array([-0.6, -0.3, -0.1])
    w = sf.implied_weights(a)
    assert np.isclose(w.sum(), 1.0) and np.allclose(w, [0.4, 0.3, 0.2, 0.1])
    rho = np.arange(20.0)
    rows, idx = np.arange(2, 10), np.array([10, 12, 15])
    k = sf.online_kappa(rho, rows, idx, 3.0)
    lam = 0.5 ** (1 / 3.0)
    for kk, t in zip(k, idx):
        u = np.arange(2, t)
        wts = lam ** (t - 1 - u)
        assert np.isclose(kk, (wts * rho[u]).sum() / wts.sum())
