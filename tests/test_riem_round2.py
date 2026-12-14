"""Tests of the round-two code: transport ablations, alignment of domains, holonomy, the new models, no lookahead."""
import numpy as np
import pytest

from spdcov import airm
from spdcov import riem_holonomy as rh
from spdcov import riem_models as rm
from spdcov import riem_models2 as m2
from spdcov import riem_round2 as r2
from spdcov.evaluate import Fold, loss_qlike

from tests.test_riem_models import congr, make_folds, noisy_series, rand_spd


@pytest.fixture(scope="module")
def data():
    cov, slot, day = noisy_series(days=130, per_day=3, n=3, m=25, seed=3)
    return cov, slot, make_folds(day)


def round2_models(per_day):
    """Every round-two model, small grids."""
    d = lambda m: rm.Deseason(m, "frtw")
    q = dict(bc=True, val="qlike")
    lags = (1, 2, 4)
    reg = r2.make_labels_regime(3)
    out = {
        "ar_none": rm.DiffAR("airm", lags=lags, transport="none"),
        "ar_amb": rm.DiffAR("airm", lags=lags, transport="ambient"),
        "steinhar_euc": d(m2.SteinHAR("euc", bc=True)), "steinhar_le": d(m2.SteinHAR("le", bc=True)),
        "ls_le": d(m2.LevelShape("le", **q)), "ls_airm": d(m2.LevelShape("airm", **q)), "ls_euc": d(m2.LevelShape("euc", **q)),
        "lsh_le": d(m2.LevelShape("le", level="har", **q)),
        "kf": d(m2.LocalLevel("scalar", bc=True)), "kf_ls": d(m2.LocalLevel("ls", bc=True)), "kf_pc": d(m2.LocalLevel("pc", bc=True)),
        "kf_slot": d(m2.LocalLevel("ls", slot_q=True, bc=True)), "kf_mr": d(m2.LocalLevel("ls", revert=True, bc=True)),
        "ard1": d(m2.DecayAR("airm", 1, P=24, **q)), "ard2s": d(m2.DecayAR("airm", 2, slot_term=True, P=24, **q)),
        "ard2_le": d(m2.DecayAR("le", 2, P=24, **q)), "ard1_euc": d(m2.DecayAR("euc", 1, P=24, **q)),
        "k_last": d(m2.Rescaled(rm.EWMA("airm", **q), "last", (10, 20))), "k_shrink": d(m2.Rescaled(rm.EWMA("airm", **q), "shrink", (0.0, 0.5, 1.0))),
        "k_online": d(m2.Rescaled(rm.EWMA("airm", **q), "online", (5, 20))), "k_eig": d(m2.Rescaled(rm.EWMA("airm", **q), "eig")),
        "k_logmean": d(m2.Rescaled(rm.EWMA("airm", **q), "logmean")),
        "al_regime": r2.Aligned(rm.EWMA("airm", **q), reg, "frtw", tag="regime"),
        "al_slot_regime": r2.Aligned(r2.Aligned(rm.EWMA("le", **q), reg, "frtw", tag="regime"), r2.labels_slot, "frtw", tag="slot"),
        "al_first": r2.Aligned(rm.EWMA("airm", **q), r2.labels_first, "frtw", tag="first"),
        "al_stretch": r2.Aligned(rm.EWMA("airm", **q), r2.labels_slot, "frtw", stretch=True),
        "al_art": r2.Aligned(rm.EWMA("euc", **q), r2.labels_slot, "art"), "al_arl": r2.Aligned(rm.EWMA("euc", **q), r2.labels_slot, "arl"),
        "al_vg": r2.Aligned(rm.EWMA("euc", **q), r2.labels_slot, "vg"), "al_lev": r2.Aligned(rm.EWMA("euc", **q), r2.labels_slot, "lev"),
        "cew_hol": d(rh.CondEWMA("hol", alphas=(0.1, 0.3, 0.6), **q)), "cew_step": d(rh.CondEWMA("step", alphas=(0.1, 0.3, 0.6), **q)),
        "cew_coin": d(rh.CondEWMA("coin", alphas=(0.1, 0.3, 0.6), **q)),
    }
    try:
        from spdcov.riem_analog import Analog
        out["analog_pt"] = d(Analog("transport", ks=(5, 10), **q))
        out["analog_none"] = d(Analog("none", ks=(5, 10), **q))
        out["analog_le"] = d(Analog("le", ks=(5, 10), **q))
    except ImportError:
        pass
    return out


@pytest.fixture(scope="module")
def baseline(data):
    cov, slot, folds = data
    return r2.run_folds(round2_models, cov, slot, folds, n_jobs=1)


# ------------------------------------------------------------------------------------------ generic properties

def test_forecasts_are_spd_and_complete(data, baseline):
    cov, slot, folds = data
    F, info = baseline
    idx = np.concatenate([f.test for f in folds])
    for name, f in F.items():
        ft = f[idx]
        assert np.isfinite(ft).all(), name
        assert np.allclose(ft, np.swapaxes(ft, -1, -2), rtol=1e-9, atol=1e-18), name
        assert np.linalg.eigvalsh(ft)[:, 0].min() > 0, name


def test_no_lookahead_round_two(data, baseline):
    """Changing the matrices at or after t leaves the forecast of t and of every earlier index unchanged, and
    changing the whole test block leaves everything fitted unchanged."""
    cov, slot, folds = data
    F, info = baseline
    rng = np.random.default_rng(1)
    t0 = folds[0].test[7]
    c2 = cov.copy()
    c2[t0:] = rand_spd(rng, len(cov) - t0, n=cov.shape[1], cond=50.0) * 1e-4
    F2, _ = r2.run_folds(round2_models, c2, slot, folds[:1], n_jobs=1)
    keep, after = folds[0].test[:8], folds[0].test[10:]
    changed = 0
    for name in F:
        assert np.allclose(F2[name][keep], F[name][keep], rtol=1e-8, atol=0), name
        changed += not np.allclose(F2[name][after], F[name][after], rtol=1e-8, atol=0)
    assert changed == len(F)
    t1 = folds[0].test[0]
    c3 = cov.copy()
    c3[t1:] = rand_spd(rng, len(cov) - t1, n=cov.shape[1], cond=50.0) * 1e-4
    F3, info3 = r2.run_folds(round2_models, c3, slot, folds[:1], n_jobs=1)
    for name in F:
        assert np.allclose(F3[name][t1], F[name][t1], rtol=1e-8, atol=0), name
        a, b = info[name][0], info3[name][0]
        for key in ("h", "kappa", "b", "c", "gain", "scale_par", "thr", "val_table"):
            if key in a:
                assert key in b and (a[key] == b[key] or np.allclose(a[key], b[key], rtol=1e-8)), (name, key)


def test_run_folds_matches_serial_runner(data, baseline):
    cov, slot, folds = data
    F, _ = baseline
    models = round2_models(3)
    for name in ("ls_le", "kf_ls", "al_regime"):
        f, _ = rm.forecast_folds(models[name], cov, slot, folds)
        ok = np.isfinite(f[:, 0, 0])
        assert np.allclose(f[ok], F[name][ok], rtol=1e-10)


def test_sanitize_replaces_unusable_forecasts(data):
    cov, slot, folds = data
    idx = folds[0].test
    f = np.full(cov.shape, np.nan)
    f[idx] = cov[idx]
    f[idx[0]] = np.nan
    f[idx[1]] = -cov[idx[1]]
    f[idx[2]] = cov[idx[2]] * np.exp(40.0)
    n = r2.sanitize({"x": f}, cov, idx)
    assert n["x"] == 3
    assert np.allclose(f[idx[:3]], cov[idx[:3] - 1])
    assert np.allclose(f[idx[3:]], cov[idx[3:]])


# ------------------------------------------------------------------------------------------ transport ablations

def test_transport_options_of_the_step_features(data):
    cov, slot, _ = data
    ctx = rm.Ctx(cov, slot)
    P = 3
    fd = rm._diff_features(ctx, "airm", "direct", P)["X"]
    fn = rm._diff_features(rm.Ctx(cov, slot), "airm", "none", P)["X"]
    fa = rm._diff_features(rm.Ctx(cov, slot), "airm", "ambient", P)["X"]
    r, ir = rm.roots(cov)
    t, k = 40, 2
    s = t - 2 - k
    w = airm.logm(airm.sym(ir[s] @ cov[s + 1] @ ir[s]))
    assert np.allclose(fn[t, k], w)
    v = airm.log(cov[s], cov[s + 1])
    assert np.allclose(fa[t, k], ir[t - 1] @ v @ ir[t - 1])
    vt = airm.transport(cov[s], cov[t - 1], v)
    assert np.allclose(fd[t, k], ir[t - 1] @ vt @ ir[t - 1])
    # all three keep the length of a step except the ambient one
    assert np.allclose(np.linalg.norm(fn[t, k]), np.linalg.norm(fd[t, k]))
    assert not np.isclose(np.linalg.norm(fa[t, k]), np.linalg.norm(fd[t, k]), rtol=1e-3)


def test_equivariance_of_the_transport_options(data):
    """Direct transport and the ambient identification commute with S -> G S G'; no transport does not."""
    cov, slot, folds = data
    rng = np.random.default_rng(5)
    g = rng.standard_normal((3, 3)) + 2 * np.eye(3)
    gi = np.linalg.inv(g)
    cg = congr(g, cov)
    idx = folds[0].test
    for tr, same in (("direct", True), ("ambient", True), ("none", False)):
        m = rm.DiffAR("airm", lags=(3,), ridges=(0.0,), transport=tr)
        f, _ = rm.forecast_folds(m, cov, slot, folds[:1])
        fg, _ = rm.forecast_folds(m, cg, slot, folds[:1])
        d = airm.dist(f[idx], congr(gi, fg[idx])).max()
        assert (d < 1e-8) == same, (tr, d)


def test_bounded_step():
    u = np.diag([100.0, -100.0, 1.0])[None]
    b = rm._bounded(u)
    assert np.allclose(np.linalg.eigvalsh(b[0]), [-30, 1, 30])
    assert np.allclose(rm._bounded(np.full((1, 3, 3), np.nan)), 0.0)
    v = 0.1 * np.ones((2, 3, 3))
    assert np.array_equal(rm._bounded(v), v)                 # an ordinary step is returned unchanged


# ------------------------------------------------------------------------------------------ alignment of domains

def test_alignment_modes(data):
    cov, slot, folds = data
    train = folds[0].train
    n = cov.shape[1]
    m = airm.frechet_mean(cov[train])
    for mode in ("frt", "frtw", "fr"):
        al = r2.Align(mode, cov, slot, train)
        target = m if mode == "frt" else np.eye(n)
        for j in range(3):
            rows = train[slot[train] == j]
            assert airm.dist(airm.frechet_mean(al.z[rows]), target) < 1e-8, mode
            # a congruence of the domain: distances inside the domain are unchanged
            assert np.allclose(airm.dist(al.z[rows[:-1]], al.z[rows[1:]]), airm.dist(cov[rows[:-1]], cov[rows[1:]]))
        idx = folds[0].test
        assert np.allclose(al.inverse(al.z[idx], idx), cov[idx], rtol=1e-9)
    # the transport map is E = (M M_j^-1)^(1/2): E M_j E' = M and E is the map of airm.transport on tangent vectors
    al = r2.Align("frt", cov, slot, train)
    for j in range(3):
        mj = al.means[j]
        e = al.a[j]
        assert np.allclose(e @ mj @ e.T, m)
        assert np.allclose(e @ e, m @ np.linalg.inv(mj))
        v = airm.sym(np.random.default_rng(j).standard_normal((n, n)))
        assert np.allclose(e @ v @ e.T, airm.transport(mj, m, v))
    # stretching equalises the dispersions
    al = r2.Align("frtw", cov, slot, train, stretch=True)
    v = [r2.frechet_var(al.z[train[slot[train] == j]], np.eye(n)) for j in range(3)]
    assert np.allclose(v, v[0], rtol=1e-8)
    idx = folds[0].test
    assert np.allclose(al.inverse(al.z[idx], idx), cov[idx], rtol=1e-8)
    # level only
    al = r2.Align("lev", cov, slot, train)
    lev = np.linalg.slogdet(al.z)[1] / n
    means = [lev[train[slot[train] == j]].mean() for j in range(3)]
    assert np.allclose(means, means[0])
    # log recentring
    al = r2.Align("lm", cov, slot, train)
    lg = airm.logm(al.z)
    for j in range(3):
        assert np.allclose(lg[train[slot[train] == j]].mean(0), airm.logm(cov[train]).mean(0))
    # arithmetic centres
    al = r2.Align("ar", cov, slot, train)
    for j in range(3):
        assert np.allclose(al.z[train[slot[train] == j]].mean(0), np.eye(n))
    al = r2.Align("vg", cov, slot, train)
    for j in range(3):
        assert np.allclose(np.log(np.einsum("tii->ti", al.z[train[slot[train] == j]])).mean(0), 0.0, atol=1e-10)


def test_alignment_equivariance(data):
    """Under S -> G S G' the transported series is G Z G' (frt); with whitening (frtw) it is O Z O' with one
    rotation O for all domains; naive whitening (fr) gives a different rotation per domain."""
    cov, slot, folds = data
    train = folds[0].train
    rng = np.random.default_rng(7)
    g = rng.standard_normal((3, 3)) + 2 * np.eye(3)
    cg = congr(g, cov)
    z, zg = r2.Align("frt", cov, slot, train).z, r2.Align("frt", cg, slot, train).z
    assert np.allclose(zg, congr(g, z), rtol=1e-8)

    def rotations(mode):
        a, b = r2.Align(mode, cov, slot, train), r2.Align(mode, cg, slot, train)
        return [b.a[j] @ g @ np.linalg.inv(a.a[j]) for j in range(3)]
    o = rotations("frtw")
    assert np.allclose(o[0] @ o[0].T, np.eye(3), atol=1e-9)
    assert np.allclose(o[1], o[0], atol=1e-8) and np.allclose(o[2], o[0], atol=1e-8)
    o = rotations("fr")
    assert np.allclose(o[0] @ o[0].T, np.eye(3), atol=1e-9)
    assert not np.allclose(o[1], o[0], atol=1e-4)


def test_regime_labels_are_causal(data):
    cov, slot, folds = data
    train = folds[0].train
    lab = r2.make_labels_regime(3)(rm.Ctx(cov, slot), train)
    assert set(np.unique(lab)) <= {0, 1, 2}
    t0 = train[-1] + 5
    c2 = cov.copy()
    c2[t0:] *= 50.0
    lab2 = r2.make_labels_regime(3)(rm.Ctx(c2, slot), train)
    assert np.array_equal(lab[: t0 + 1], lab2[: t0 + 1])          # the label of t0 uses cov[:t0]
    assert not np.array_equal(lab[t0 + 1:], lab2[t0 + 1:])


def test_slot_share_and_dispersion_match():
    rng = np.random.default_rng(0)
    n, N = 3, 400
    labels = np.tile(np.arange(2), N // 2)
    half = np.repeat(np.arange(2), N // 2)[rng.permutation(N)]
    # same dispersion in both domains, different centres
    w = airm.sym(0.3 * rng.standard_normal((N, n, n)) * np.array([3.0, 1.0, 0.3])[None, :, None])
    centre = [np.eye(n), np.diag([4.0, 1.0, 0.25])]
    r = [airm.sqrtm(c) for c in centre]
    z = np.stack([r[k] @ airm.expm(w[i]) @ r[k] for i, k in enumerate(labels)])
    s = r2.slot_share(z, labels)
    assert s["explained"] > 0.2 and s["explained_level"] < 0.05
    zz = r2.Align("frtw", z, labels, np.arange(N)).z
    assert abs(r2.slot_share(zz, labels)["explained"]) < 1e-8
    d = r2.dispersion_match(zz, labels, half)
    assert d["cos_mean"] > 0.9
    # rotate the dispersion of one domain: the ellipsoids no longer match
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    z2 = zz.copy()
    z2[labels == 1] = q @ zz[labels == 1] @ q.T
    assert r2.dispersion_match(z2, labels, half)["cos_mean"] < 0.8


# ------------------------------------------------------------------------------------------ holonomy

def test_holonomy_is_trivial_for_commuting_matrices_and_orthogonal_otherwise():
    rng = np.random.default_rng(0)
    q = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    p = np.stack([q @ np.diag(np.exp(rng.standard_normal(4))) @ q.T for _ in range(5)])
    h = rh.loop_rotation(p)
    assert np.allclose(h, np.eye(4), atol=1e-10)
    p = rand_spd(rng, 6, 5, n=4)
    h = rh.loop_rotation(p)
    assert np.allclose(h @ np.swapaxes(h, -1, -2), np.eye(4), atol=1e-10)
    assert np.all(np.linalg.det(h) > 0)
    assert rh.angle_norm(h).min() > 1e-3
    # a common factor on one vertex changes nothing (the level commutes with everything)
    p2 = p.copy()
    p2[:, 2] *= 7.0
    assert np.allclose(rh.angle_norm(rh.loop_rotation(p2)), rh.angle_norm(h))
    # invariance of the angle under a congruence of all vertices
    g = rng.standard_normal((4, 4)) + 2 * np.eye(4)
    assert np.allclose(rh.angle_norm(rh.loop_rotation(congr(g, p))), rh.angle_norm(h), rtol=1e-8)
    # the loop rotation agrees with transporting a vector around the loop
    v = airm.sym(rng.standard_normal((4, 4)))
    a, b, c = p[0, 0], p[0, 1], p[0, 2]
    hv = airm.transport(c, a, airm.transport(b, c, airm.transport(a, b, v)))
    ra, ira = rm.roots(a)
    hh = rh.loop_rotation(np.stack([a, b, c]))
    assert np.allclose(ira @ hv @ ira, hh @ (ira @ v @ ira) @ hh.T)


def test_small_triangle_law():
    """theta -> ||[U, V]|| / (8 sqrt 2) for a small triangle with sides U, V (curvature times area)."""
    rng = np.random.default_rng(1)
    n = 4
    base = rand_spd(rng, n=n, cond=5.0)
    r = airm.sqrtm(base)
    ratios = []
    for eps in (0.2, 0.05):
        u, v = eps * airm.sym(rng.standard_normal((n, n))), eps * airm.sym(rng.standard_normal((n, n)))
        cov = np.stack([r @ airm.expm(u) @ r, base, r @ airm.expm(v) @ r])
        f = rh.triangle_features(cov)
        ratios.append(f["theta"][2] / f["comm"][2])
        cm = u @ v - v @ u
        assert np.isclose(f["comm"][2], np.linalg.norm(cm) / (8 * np.sqrt(2)))
        assert np.isclose(f["d0"][2], np.linalg.norm(u)) and np.isclose(f["d1"][2], np.linalg.norm(v))
    assert abs(ratios[0] - 1) < 0.05 and abs(ratios[1] - 1) < 0.005


def test_reordered_path_and_cycle():
    rng = np.random.default_rng(2)
    p = rand_spd(rng, 3, 6, n=3)
    steps = rh.path_frames(p)
    q = rh.reordered_path(p[:, 0], steps, range(5))
    assert np.allclose(q, p, rtol=1e-8)
    q2 = rh.reordered_path(p[:, 0], steps, [4, 3, 2, 1, 0])
    assert not np.allclose(q2[:, -1], p[:, -1], rtol=1e-3)
    # in the commuting case the order does not matter
    d = np.exp(rng.standard_normal((6, 3)))
    pc = np.stack([np.diag(x) for x in d])[None]
    sc = rh.path_frames(pc)
    assert np.allclose(rh.reordered_path(pc[:, 0], sc, [2, 0, 4, 1, 3])[:, -1], pc[:, -1])
    cov = rand_spd(rng, 20, n=3)
    c = rh.cycle_holonomy(cov, np.array([0, 5, 17]), 4)
    assert np.isnan(c[2]) and np.isclose(c[0], rh.angle_norm(rh.loop_rotation(cov[None, 0:5]))[0])


def test_triangle_features_are_causal(data):
    cov, slot, _ = data
    f = rh.triangle_features(cov)
    c2 = cov.copy()
    c2[50:] *= 3.0
    c2[50:] = congr(np.diag([1.0, 2.0, 0.5]), c2[50:])
    f2 = rh.triangle_features(c2)
    for k in ("theta", "comm", "ncomm", "d1", "d0", "chord"):
        assert np.allclose(f[k][2:50], f2[k][2:50])
        assert not np.allclose(f[k][50:60], f2[k][50:60])


def test_conditioned_ewma_reduces_to_ewma(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    idx = folds[0].test
    m = rh.CondEWMA("hol", alphas=(0.2, 0.5))
    p = m._fit1(ctx, folds[0].train[3:], {"lo": 0.2, "hi": 0.2})
    e = rm.EWMA("le", alphas=(0.2,))
    pe = e._fit1(ctx, folds[0].train[3:], {"alpha": 0.2})
    assert np.allclose(m.predict(ctx, p, idx), e.predict(ctx, pe, idx), rtol=1e-9)
    p = m._fit1(ctx, folds[0].train[3:], {"lo": 0.2, "hi": 0.5})
    assert not np.allclose(m.predict(ctx, p, idx), e.predict(ctx, pe, idx), rtol=1e-3)


# ------------------------------------------------------------------------------------------ models

def test_level_shape_reduces_to_joint_ewma(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    idx = folds[0].test
    rows = folds[0].train[1:]
    for geom in ("le", "airm", "euc"):
        ls = m2.LevelShape(geom, alphas=(0.1, 0.4))
        e = rm.EWMA(geom, alphas=(0.1, 0.4))
        f = ls.predict(ctx, ls._fit1(ctx, rows, {"a_l": 0.4, "a_s": 0.4}), idx)
        assert np.allclose(f, e.predict(ctx, e._fit1(ctx, rows, {"alpha": 0.4}), idx), rtol=1e-9), geom
        # different decays: the shape is that of the slow smoother, the level that of the fast one
        f = ls.predict(ctx, ls._fit1(ctx, rows, {"a_l": 0.4, "a_s": 0.1}), idx)
        slow = e.predict(ctx, e._fit1(ctx, rows, {"alpha": 0.1}), idx)
        fast = e.predict(ctx, e._fit1(ctx, rows, {"alpha": 0.4}), idx)
        fac = f[:, 0, 0] / slow[:, 0, 0]
        assert np.allclose(f, slow * fac[:, None, None], rtol=1e-9)
        if geom == "euc":
            assert np.allclose(np.trace(f, axis1=1, axis2=2), np.trace(fast, axis1=1, axis2=2))
        else:
            assert np.allclose(np.linalg.slogdet(f)[1], np.linalg.slogdet(fast)[1])


def test_gain_from_moments_and_filter_on_a_local_level_model():
    q, r = 0.3, 1.2
    g = m2.gain_from_moments(q + 2 * r, -r)
    k = g["gain"]
    assert np.isclose(k * k / (1 - k), q / r) and np.isclose(g["r"], r) and np.isclose(g["q"], q)
    # simulate: logs follow a random walk observed with white noise, per coordinate variances q0, r0
    rng = np.random.default_rng(0)
    n, T = 3, 6000
    d = n * (n + 1) // 2
    q0, r0 = 0.002, 0.02
    s = np.cumsum(np.sqrt(q0) * rng.standard_normal((T, d)), 0)
    x = s + np.sqrt(r0) * rng.standard_normal((T, d))
    cov = airm.expm(airm.unvech(x))
    slot = np.zeros(T, int)
    ctx = rm.Ctx(cov, slot)
    rows = np.arange(3, 5000)
    m = m2.LocalLevel("scalar")
    p = m._fit1(ctx, rows, {})
    k0 = m2.gain_from_moments(q0 + 2 * r0, -r0)["gain"]
    assert abs(p["par"][0]["gain"] - k0) < 0.02
    idx = np.arange(5000, 6000)
    f = m.predict(ctx, p, idx)
    e = rm.EWMA("le", alphas=(p["par"][0]["gain"],))
    fe = e.predict(ctx, e._fit1(ctx, rows, {"alpha": p["par"][0]["gain"]}), idx)
    assert np.allclose(airm.logm(f), airm.logm(fe), atol=1e-6)       # the filter is the EWMA with weight K
    # the gain from the moments is close to the weight that minimises the squared error
    errs = {a: ((airm.vech(airm.logm(rm.ewma_levels(cov, [a], "le")[0][idx - 1])) - x[idx]) ** 2).sum(1).mean() for a in (0.15, 0.2, 0.27, 0.35, 0.45)}
    assert min(errs, key=errs.get) == 0.27 and abs(k0 - 0.27) < 0.02
    # level and shape gains
    m = m2.LocalLevel("ls")
    p = m._fit1(ctx, rows, {})
    assert len(p["par"]) == 2 and all(abs(pp["gain"] - k0) < 0.05 for pp in p["par"])
    # a stationary state is recognised by the mean-reverting version
    phi = 0.9
    s = np.zeros((T, d))
    for t in range(1, T):
        s[t] = phi * s[t - 1] + np.sqrt(q0) * rng.standard_normal(d)
    ctx = rm.Ctx(airm.expm(airm.unvech(s + np.sqrt(r0) * rng.standard_normal((T, d)))), slot)
    p = m2.LocalLevel("scalar", revert=True)._fit1(ctx, rows, {})
    assert abs(p["par"][0]["phi"] - phi) < 0.03 and abs(p["par"][0]["r"] / (d * r0) - 1) < 0.15


def test_decay_features_are_the_ewma_in_a_flat_chart(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    th = 0.7
    f = m2._decay_features(ctx, "le", (th,), 400, 5)
    lev = airm.logm(rm.ewma_levels(cov, [1 - th], "le")[0])
    t = np.arange(300, 380)
    assert np.allclose(ctx.logs[t - 1] - f["Z"][0, t], lev[t - 1], atol=1e-10)   # c = -1 is the EWMA with weight 1 - theta
    k = ctx.per_day
    d = ctx.logs[1:] - ctx.logs[:-1]
    assert np.allclose(f["R"][300], np.mean([d[300 - 1 - j * k] for j in range(1, 6)], 0))
    assert np.allclose(f["Y"][300], d[299])
    # commuting matrices: the intrinsic features equal the log-chart ones
    rng = np.random.default_rng(0)
    cd = np.stack([np.diag(x) for x in np.exp(rng.standard_normal((60, 3)))])
    c1 = rm.Ctx(cd, np.zeros(60, int))
    a = m2._decay_features(c1, "airm", (0.5, 0.9), 30, 5)
    b = m2._decay_features(rm.Ctx(cd, np.zeros(60, int)), "le", (0.5, 0.9), 30, 5)
    assert np.allclose(a["Z"], b["Z"], atol=1e-10) and np.allclose(a["Y"], b["Y"], atol=1e-10)
    # the transported features match the stored step features of the autoregression
    X = rm._diff_features(ctx, "airm", "direct", 6)["X"]
    z = m2._decay_features(rm.Ctx(cov, slot), "airm", (th,), 6, 0)["Z"][0]
    assert np.allclose(z[50], sum(th ** (j + 1) * X[50, j] for j in range(6)))


def test_stein_har_recovers_weights_and_is_matched():
    rng = np.random.default_rng(0)
    cov, slot, day = noisy_series(days=160, per_day=2, n=3, m=200, seed=1)
    ctx = rm.Ctx(cov, slot)
    rows = np.arange(50, 300)
    m = m2.SteinHAR("euc")
    x = m.feats(ctx)
    mu = cov[rows].mean(0)
    b_true = np.array([0.1, 0.5, 0.0, 0.4, 0.0])
    truth = m._f(x, mu, b_true)
    c2 = cov.copy()
    c2[rows] = truth[rows]                                 # targets are exactly the combination
    ctx2 = rm.Ctx(c2, slot)
    ctx2.cache[("steinhar", "euc")] = x                     # keep the regressors of the original series
    p = m.fit_core(ctx2, rows, {})
    f = m._f(x[rows], c2[rows].mean(0), p["b"])
    assert p["train_loss"] < 1e-4 and loss_qlike(f, truth[rows]).mean() < 1e-4
    assert (p["b"] >= 0).all()
    for chart in ("euc", "le"):
        mm = m2.SteinHAR(chart, bc=True)
        pp = mm.fit(ctx, np.arange(0, 300))
        ff = mm.predict(ctx, pp, np.arange(300, 320))
        assert np.linalg.eigvalsh(ff)[:, 0].min() > 0 and (pp["b"] >= 0).all()
        assert mm.horizons(ctx) == (1, 2, 10, 44)


def test_rescaled_methods(data):
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    train, idx = folds[0].train, folds[0].test
    base = rm.EWMA("airm", bc=True, val="qlike")
    pb = base.fit(ctx, train)
    fb = base.predict(ctx, pb, idx)
    for method, grid in (("all", (None,)), ("shrink", (1.0,))):
        m = m2.Rescaled(rm.EWMA("airm", bc=True, val="qlike"), method, grid)
        assert np.allclose(m.predict(ctx, m.fit(ctx, train), idx), fb, rtol=1e-10), method
    m = m2.Rescaled(rm.EWMA("airm", bc=True, val="qlike"), "shrink", (0.0,))
    assert np.allclose(m.predict(ctx, m.fit(ctx, train), idx), fb / pb["kappa"], rtol=1e-10)
    # last W days: the mean of rho over those rows
    m = m2.Rescaled(rm.EWMA("airm", bc=True, val="qlike"), "last", (10,))
    p = m.fit(ctx, train)
    rho = m._rho(ctx, p["base"])
    f0 = fb / pb["kappa"]
    assert np.allclose(m.predict(ctx, p, idx), rho[train[-30:]].mean() * f0, rtol=1e-10)
    # online: the factor of target t is a weighted mean of rho over rows before t, most weight on the latest
    m = m2.Rescaled(rm.EWMA("airm", bc=True, val="qlike"), "online", (2,))
    p = m.fit(ctx, train)
    k = m._kappa(ctx, p["base"], p["rows"], 2, idx)
    lam = 0.5 ** (1 / 6)
    t = idx[5]
    past = np.arange(p["rows"][0], t)
    w = lam ** (t - 1 - past)
    assert np.isclose(k[5], (w * rho[past]).sum() / w.sum())
    # capped mean: the largest ratios are replaced by the training quantile
    m = m2.Rescaled(rm.EWMA("airm", bc=True, val="qlike"), "wins", (0.9,))
    p = m.fit(ctx, train)
    rt = rho[p["rows"]]
    assert np.allclose(m.predict(ctx, p, idx), np.minimum(rt, np.quantile(rt, 0.9)).mean() * f0, rtol=1e-10)
    m = m2.Rescaled(rm.EWMA("airm", bc=True, val="qlike"), "wins", (1.0,))
    assert np.allclose(m.predict(ctx, m.fit(ctx, train), idx), fb, rtol=1e-10)
    # per eigen-direction: after the correction the training calibration by rank is one
    m = m2.Rescaled(rm.EWMA("airm", bc=True, val="qlike"), "eig")
    p = m.fit(ctx, train)
    rows = p["rows"]
    f = m.predict(ctx, p, rows)
    w, q = np.linalg.eigh(base.predict_core(ctx, p["base"], rows))
    proj = np.einsum("mji,mjk,mki->mi", q, cov[rows], q)
    assert np.allclose((proj / (w * p["fac"])).mean(0), 1.0)
    assert np.allclose(r2.rank_calibration(base.predict_core(ctx, p["base"], rows), cov[rows]), p["fac"])
    assert np.linalg.eigvalsh(f)[:, 0].min() > 0


def test_hybrids():
    rng = np.random.default_rng(0)
    fa, fg, c = rand_spd(rng, 50, n=4), rand_spd(rng, 50, n=4), rand_spd(rng, 50, n=4)
    assert np.allclose(r2.compose(*r2.decompose(fa)), fa)
    lev, spec, q = r2.decompose(fa)
    assert np.allclose(np.log(spec).sum(-1), 0, atol=1e-10) and np.allclose(lev, np.linalg.det(fa) ** 0.25)
    h = r2.hybrid_table(fa, fg, c, loss_qlike)
    assert np.isclose(h["loss"]["aaa"], loss_qlike(fa, c).mean()) and np.isclose(h["loss"]["ggg"], loss_qlike(fg, c).mean())
    assert np.isclose(sum(h["shapley"].values()), h["total"])
    # only the level differs: all of the difference is attributed to the level
    h = r2.hybrid_table(fa, 1.7 * fa, c, loss_qlike)
    assert np.isclose(h["shapley"]["level"], h["total"]) and abs(h["shapley"]["spectrum"]) < 1e-12 and abs(h["shapley"]["vectors"]) < 1e-12


# ------------------------------------------------------------------------------------------ analog forecasting

def test_analog_features(data):
    from spdcov.riem_analog import Analog, analog_features
    cov, slot, folds = data
    ctx = rm.Ctx(cov, slot)
    f = analog_features(ctx, "last", None, (3, 6), gap=4, pre=None)
    t, k = 200, 6
    G = f["G"]
    assert np.allclose(G[t], cov[t - 1])
    cand = np.arange(1, t - 4)                                        # s <= t-1-gap
    d = airm.dist(G[cand], G[t])
    near = cand[np.argsort(d)[:k]]
    dn = np.sort(d)[:k]
    assert np.isclose(f["dist_k"][1, t], dn[-1])
    w = np.exp(-0.5 * (dn / dn[-1]) ** 2)
    w /= w.sum()
    r, ir = rm.roots(G[t])
    v = np.stack([airm.log(G[s], cov[s]) for s in near])              # the steps the neighbours took
    moved = np.stack([airm.transport(G[s], G[t], x) for s, x in zip(near, v)])
    assert np.allclose(f["A"]["transport"][1, t], np.einsum("k,kij->ij", w, ir @ moved @ ir), atol=1e-10)
    rs, irs = rm.roots(G[near])
    assert np.allclose(f["A"]["none"][1, t], np.einsum("k,kij->ij", w, irs @ v @ irs), atol=1e-10)
    assert np.allclose(f["A"]["le"][1, t], np.einsum("k,kij->ij", w, airm.logm(cov[near]) - airm.logm(G[near])), atol=1e-10)
    assert not f["valid"][:4 + 1 + 6].any() and f["valid"][4 + 1 + 6:].all()
    # the preselection by log distance keeps the nearest neighbours when it is wide
    f2 = analog_features(rm.Ctx(cov, slot), "last", None, (3, 6), gap=4, pre=150)
    same = np.isclose(f2["dist_k"][1], f["dist_k"][1])
    assert same[f["valid"]].mean() > 0.95
    # commuting matrices: the three modes coincide
    rng = np.random.default_rng(0)
    cd = np.stack([np.diag(x) for x in np.exp(rng.standard_normal((80, 3)))])
    fc = analog_features(rm.Ctx(cd, np.zeros(80, int)), "ewma", 0.3, (5,), gap=2, pre=None)
    assert np.allclose(fc["A"]["transport"], fc["A"]["none"], atol=1e-10) and np.allclose(fc["A"]["transport"], fc["A"]["le"], atol=1e-10)


def test_analog_equivariance(data):
    """With transported steps the forecast commutes with S -> G S G' (base = last matrix, exact neighbours);
    without transport it does not."""
    from spdcov.riem_analog import Analog
    cov, slot, folds = data
    rng = np.random.default_rng(5)
    g = rng.standard_normal((3, 3)) + 2 * np.eye(3)
    gi = np.linalg.inv(g)
    idx = folds[0].test
    for mode, same in (("transport", True), ("none", False), ("le", False)):
        m = Analog(mode, "last", ks=(8,), pre=None, gap_days=1)
        f, _ = rm.forecast_folds(m, cov, slot, folds[:1])
        fg, _ = rm.forecast_folds(m, congr(g, cov), slot, folds[:1])
        d = airm.dist(f[idx], congr(gi, fg[idx])).max()
        assert (d < 1e-7) == same, (mode, d)


# ------------------------------------------------------------------------------------------ carrying a basis

def test_rotate_basis_is_parallel_transport_of_the_basis():
    from experiments.f3e_carry import overlap, rotate_basis
    rng = np.random.default_rng(0)
    n = 4
    d = n * (n + 1) // 2
    a, b = rand_spd(rng, n=n), rand_spd(rng, n=n)
    basis = np.linalg.qr(rng.standard_normal((d, d)))[0]
    q = rh.rotation(a, b)
    moved = rotate_basis(basis, q)
    assert np.allclose(moved.T @ moved, np.eye(d), atol=1e-10)                  # still orthonormal
    ra, ira = rm.roots(a)
    rb, irb = rm.roots(b)
    for i in (0, 3, 7):
        v = ra @ airm.unvech(basis[:, i]) @ ra                                   # the tangent vector at a
        w = irb @ airm.transport(a, b, v) @ irb                                  # transported, whitened at b
        assert np.allclose(airm.vech(w), moved[:, i], atol=1e-10)
    assert np.isclose(overlap(moved, moved, 3), 1.0) and overlap(basis, moved, 3) < 1.0
    assert np.allclose(rotate_basis(basis, np.eye(n)), basis)


# ------------------------------------------------------------------------------------------ the final list

def irregular_series():
    """Days with different numbers of windows: 40% of the days lose their last two windows, and the last slot
    exists only on a few early days and in the test period."""
    cov, slot, day = noisy_series(days=130, per_day=5, n=3, m=25, seed=11)
    rng = np.random.default_rng(5)
    short = rng.random(130) < 0.4
    keep = ~(short[day] & (slot >= 3))
    keep &= ~((slot == 4) & (day < 100) & (day % 17 != 0))
    return cov[keep], slot[keep], day[keep]


def test_slot_labels_with_rare_slots():
    cov, slot, day = irregular_series()
    ctx = rm.Ctx(cov, slot)
    train = np.flatnonzero(day < 100)
    lab = r2.make_labels_slot(20)(ctx, train)
    assert np.bincount(slot[train], minlength=5)[4] < 20
    assert set(np.unique(lab)) == {0, 1, 2, 3}
    assert np.array_equal(lab[slot < 4], slot[slot < 4]) and (lab[slot == 4] == 3).all()
    full_cov, full_slot, full_day = noisy_series(days=40, per_day=3, n=3, m=25, seed=2)
    ctx = rm.Ctx(full_cov, full_slot)
    assert np.array_equal(r2.make_labels_slot(20)(ctx, np.flatnonzero(full_day < 30)), full_slot)
    assert (r2.make_labels_slot(20)(ctx, np.arange(6)) == 0).all()


def test_final_list_on_days_of_unequal_length():
    """The final models run on a series with days of unequal length and a slot unseen in training, give positive
    definite forecasts everywhere, and do not look ahead."""
    from experiments import f1_final
    cov, slot, day = irregular_series()
    folds = [Fold(np.flatnonzero(day < d), np.flatnonzero((day >= d) & (day < d + 15))) for d in (100, 115)]
    F, info = r2.run_folds(f1_final.make, cov, slot, folds, n_jobs=1)
    assert len(F) == 6 and len(F) <= 6
    idx = np.concatenate([f.test for f in folds])
    for name, f in F.items():
        ft = f[idx]
        assert np.isfinite(ft).all(), name
        assert np.linalg.eigvalsh(ft)[:, 0].min() > 0, name
    rng = np.random.default_rng(1)
    t0 = folds[0].test[9]
    c2 = cov.copy()
    c2[t0:] = rand_spd(rng, len(cov) - t0, n=cov.shape[1], cond=50.0) * 1e-4
    F2, _ = r2.run_folds(f1_final.make, c2, slot, folds[:1], n_jobs=1)
    keep, after = folds[0].test[:10], folds[0].test[12:]
    for name in F:
        assert np.allclose(F2[name][keep], F[name][keep], rtol=1e-8, atol=0), name
        assert not np.allclose(F2[name][after], F[name][after], rtol=1e-8, atol=0), name


def test_final_designs_are_equivariant():
    """Under S -> G S G' the forecasts of the proposal's model and of the three designs of the final list map to
    G F G' (every step of theirs is intrinsic or made in coordinates whitened at the Frechet mean); the forecasts
    of the log-Euclidean and Euclidean twins do not."""
    from experiments import f1_final
    cov, slot, day = noisy_series(days=130, per_day=3, n=3, m=25, seed=4)
    folds = make_folds(day)[:1]
    idx = folds[0].test
    rng = np.random.default_rng(3)
    g = rng.standard_normal((3, 3)) + 2 * np.eye(3)
    gi = np.linalg.inv(g)
    F, _ = r2.run_folds(f1_final.make, cov, slot, folds, n_jobs=1)
    FG, _ = r2.run_folds(f1_final.make, congr(g, cov), slot, folds, n_jobs=1)
    rel = {}
    for name in F:
        back = congr(gi, FG[name][idx])
        rel[name] = float(np.mean(airm.dist(back, F[name][idx])) / np.mean(airm.dist(F[name][idx], cov[idx])))
    for name in ("fin_riem_ar", "fin_riem_ar_xs", "fin_riem_ard_xs", "fin_le_kf_xs"):
        assert rel[name] < 1e-6, (name, rel[name])
    for name in ("fin_le_ar", "fin_euc_ar"):
        assert rel[name] > 1e-4, (name, rel[name])
