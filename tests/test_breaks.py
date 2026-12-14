"""Tests of spdcov.breaks on synthetic data with known truth: the parts of the surprise, the running calibration
and the CUSUM (false-alarm rate, no lookahead), the concentration statistic and the surrogate paths, the oracle
(reference at c = inf, no lookahead, gain after a known break), the detector filter (equal to the filter of
spdcov.robust when the detector is off, no lookahead, fires after a known break and not before)."""
import numpy as np

from spdcov import breaks as bk
from spdcov import riem_round2 as r2
from spdcov import robust as rb
from spdcov.evaluate import loss_qlike
from spdcov.riem_models import Ctx


def rand_spd(rng, n, cond=8.0):
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    return (q * np.exp(rng.uniform(0, np.log(cond), n))) @ q.T


def wishart(rng, sigma, m, T):
    """T realized covariances of m Gaussian returns with covariance sigma (or sigma[t])."""
    n = sigma.shape[-1]
    ch = np.linalg.cholesky(np.broadcast_to(sigma, (T, n, n)))
    x = np.einsum("tij,tmj->tmi", ch, rng.standard_normal((T, m, n)))
    return np.einsum("tmi,tmj->tij", x, x) / m


# ---------------------------------------------------------------------------------------------- surprise

def test_surprise_parts_known_cases():
    rng = np.random.default_rng(0)
    f = rand_spd(rng, 5)
    p = bk.surprise_parts(f, 3.0 * f)                                   # level only
    assert abs(p["level"] - np.log(3.0)) < 1e-10 and p["var"] < 1e-10 and p["corr"] < 1e-7
    d = np.diag([1.0, 2.0, 0.5, 1.5, 1.0])
    p = bk.surprise_parts(f, d @ f @ d)                                 # variances only: the correlations are those of f
    assert p["corr"] < 1e-7 and p["var"] > 0.1
    assert abs(p["vlevel"] - 2 * np.log(np.diag(d)).mean()) < 1e-10
    c = np.sqrt(np.diag(f))
    r = f / np.outer(c, c)
    r2_ = 0.5 * r + 0.5 * np.eye(5)                                     # correlations only
    p = bk.surprise_parts(f, r2_ * np.outer(c, c))
    assert p["var"] < 1e-10 and p["corr"] > 0.1


def test_surprise_corr_is_invariant_to_scaling_of_assets():
    rng = np.random.default_rng(1)
    f, s = rand_spd(rng, 4), rand_spd(rng, 4)
    d = np.diag(rng.uniform(0.5, 2.0, 4))
    assert abs(bk.surprise_parts(f, s)["corr"] - bk.surprise_parts(d @ f @ d, d @ s @ d)["corr"]) < 1e-9


# ---------------------------------------------------------------------------------------------- calibration and CUSUM

def test_rank_z_is_standard_normal_and_causal():
    rng = np.random.default_rng(2)
    T, per_day = 6000, 4
    slot = np.arange(T) % per_day
    x = rng.standard_t(3, T) * (1 + slot)                               # heavy tails, a different scale per slot
    z = bk.running_rank_z(x, slot)
    ok = np.isfinite(z)
    assert not ok[: 20 * per_day].any() and ok[20 * per_day:].all()
    assert abs(z[ok].mean()) < 0.06 and abs(z[ok].std() - 1.0) < 0.06
    y = x.copy()
    y[3000:] += 100.0
    z2 = bk.running_rank_z(y, slot)
    assert np.array_equal(z[:3000][ok[:3000]], z2[:3000][ok[:3000]])    # the future does not change the past
    assert z2[3000:3004].min() > 2.0


def test_cusum_false_alarm_rate_and_onsets():
    rng = np.random.default_rng(3)
    h = bk.cusum_h(200.0)
    z = rng.standard_normal(200000)
    out = bk.cusum(z, 0.5, h)
    arl = len(z) / len(out["alarms"])
    assert 120 < arl < 330, arl                                         # Siegmund's approximation, within a factor
    assert (out["onsets"] <= out["alarms"]).all() and (out["onsets"] >= 0).all()
    z2 = z.copy()
    z2[1000:] = 0.0
    out2 = bk.cusum(z2, 0.5, h)
    assert np.array_equal(out["g"][:1000], out2["g"][:1000])
    z3 = np.concatenate([rng.standard_normal(300), rng.standard_normal(100) + 2.0])
    out3 = bk.cusum(z3, 0.5, bk.cusum_h(1000.0))
    first = out3["alarms"][out3["alarms"] >= 300]
    assert len(first) and first[0] < 310 and 295 <= out3["onsets"][np.searchsorted(out3["alarms"], first[0])] <= 302


def test_merge_onsets():
    on, al = bk.merge_onsets(np.array([10, 12, 40]), np.array([14, 15, 44]), gap=5)
    assert on.tolist() == [10, 40] and al.tolist() == [14, 44]


# ---------------------------------------------------------------------------------------------- paths

def test_path_shares_and_surrogate():
    assert abs(bk.path_shares(np.ones(100))["top10"] - 0.10) < 1e-12
    s = np.ones(100)
    s[7] = 101.0
    sh = bk.path_shares(s)
    assert abs(sh["top1"] - 101.0 / 200.0) < 1e-12 and sh["max_over_median"] == 101.0
    rng = np.random.default_rng(4)
    D, n = 60, 4
    cov = wishart(rng, rand_spd(rng, n), 50, D)
    w, q = np.linalg.eigh(cov)
    lg = (q * np.log(w)[:, None, :]) @ np.swapaxes(q, 1, 2)
    sur = bk.Surrogate(cov, bk.kernel_smooth(lg, 10.0))
    assert np.allclose(sur.draw(np.arange(D)), cov, rtol=1e-8, atol=1e-10)   # the residuals in their own order give the data
    x = sur.draw(bk.block_permutation(D, 5, rng))
    assert np.linalg.eigvalsh(x).min() > 0
    perm = bk.block_permutation(23, 5, rng)
    assert sorted(perm.tolist()) == list(range(23))
    em = bk.epoch_means(np.arange(10.0), [4])
    assert np.allclose(em[:4], 1.5) and np.allclose(em[4:], 6.5)


def test_jump_path_is_more_concentrated_than_drift():
    """The statistic of part 2 separates a path that moves in one jump from one that drifts by the same amount."""
    rng = np.random.default_rng(5)
    D, n, m = 300, 5, 2000
    a, b = np.eye(n), rand_spd(rng, n, 3.0)
    wb, qb = np.linalg.eigh(b)
    lb = (qb * np.log(wb)) @ qb.T
    t = np.linspace(0, 1, D)

    def path(weights):
        return np.stack([(qb * np.exp(w * np.log(wb))) @ qb.T for w in weights])
    drift = wishart(rng, path(t), m, D)
    jump = wishart(rng, path((t > 0.5).astype(float)), m, D)
    sd = bk.path_shares(bk.path_steps(bk.smooth_path(drift, "ewma", 3.0)[0], "corr_airm"))["top1"]
    sj = bk.path_shares(bk.path_steps(bk.smooth_path(jump, "ewma", 3.0)[0], "corr_airm"))["top1"]
    assert sj > 1.5 * sd, (sj, sd)
    assert np.isfinite(lb).all()


# ---------------------------------------------------------------------------------------------- oracle

def break_series(rng, n=5, m=60, T=400, at=250, scale=2.5):
    s0 = rand_spd(rng, n, 4.0)
    s1 = scale * rand_spd(rng, n, 4.0)
    truth = np.where((np.arange(T) >= at)[:, None, None], s1, s0)
    return truth, wishart(rng, truth, m, T), s0


def test_oracle_reference_lookahead_and_gain():
    rng = np.random.default_rng(6)
    truth, s, s0 = break_series(rng)
    T = len(s)
    f = np.broadcast_to(s0, s.shape).copy()                             # a reference that never adapts
    out = bk.oracle_losses(f, s, [250], 60)
    ref = loss_qlike(f, s)
    assert np.allclose(out["ref"], ref)
    ci = bk.ORACLE_CS.index(np.inf)
    assert np.allclose(out["loss"][ci], ref)                            # c = inf is the reference
    assert np.allclose(out["loss"][:, ~out["mask"]], ref[~out["mask"]]) and out["mask"].sum() == 60
    assert np.allclose(out["loss"][:, 250], ref[250])                   # nothing to use at the onset row
    c0 = out["loss"][0]
    assert c0[251:310].sum() < 0.3 * ref[251:310].sum()                 # the post-event mean recovers the new covariance
    s2 = s.copy()
    s2[280:] = wishart(rng, truth[280:], 60, T - 280)
    out2 = bk.oracle_losses(f, s2, [250], 60)
    assert np.allclose(out["loss"][:, :280], out2["loss"][:, :280])     # later measurements do not change earlier forecasts
    for kind in ("log", "level"):
        o = bk.oracle_losses(f, s, [250], 60, kind=kind)
        assert np.allclose(o["loss"][ci], ref) and o["loss"][0][251:310].sum() < ref[251:310].sum()
    # by hand at one row: the mean of the whitened measurements since the onset
    t = 255
    w = bk.whiten(f[250:256], s[250:256])
    assert abs(c0[t] - bk.stein_whitened(w[:5].mean(0), w[5])) < 1e-9
    assert abs(c0[t] - loss_qlike(s[250:255].mean(0), s[t])) < 1e-8     # a constant reference: the arithmetic mean itself


def test_oracle_two_onsets_cut_at_the_next():
    rng = np.random.default_rng(7)
    _, s, s0 = break_series(rng)
    f = np.broadcast_to(s0, s.shape).copy()
    out = bk.oracle_losses(f, s, [250, 270], 60)
    assert out["mask"].sum() == 80 and out["episode"][269] == 0 and out["episode"][270] == 1
    assert np.allclose(out["loss"][:, 270], out["ref"][270])


# ---------------------------------------------------------------------------------------------- detector

def test_detector_off_equals_spectral_filter():
    rng = np.random.default_rng(8)
    z = wishart(rng, rand_spd(rng, 6), 40, 300)
    a = bk.detector_filter(z, 0.3, 0.08, None)
    b = rb.spectral_filter(z, {"aL": [0.3], "aS": [0.08]}, p=0.0, psi="clip", init=np.eye(6), states=True)
    assert np.allclose(a["ell"], b["ell"][0], rtol=1e-9, atol=1e-10)
    assert np.allclose(a["sigma"], b["sigma"], rtol=1e-9, atol=1e-11)
    assert np.allclose(a["sigma_next"], b["sigma_next"], rtol=1e-9, atol=1e-11)


def det(calib, action, h, **kw):
    d = {"calib": calib, "k": 0.5, "h": h, "action": action, "win": 60, "min": 20}
    d.update(kw)
    return d


def test_detector_fires_after_a_break_and_is_causal():
    rng = np.random.default_rng(9)
    truth, z, _ = break_series(rng, n=5, m=60, T=500, at=350, scale=2.0)
    slot = np.zeros(len(z), int)
    h = bk.cusum_h(1000.0)
    fixed = bk.detector_filter(z, 0.2, 0.05, None)
    ref = (fixed["level"][50:300].mean(), fixed["level"][50:300].std(), fixed["shape"][50:300].mean(), fixed["shape"][50:300].std())
    for d in (det("rank", "gain", h, mult=3.0, hold=5), det("ref", "gain", h, mult=3.0, hold=5, ref=ref),
              det("rank", "restart", h), det("ref", "restart", h, ref=ref, rho=0.5)):
        out = bk.detector_filter(z, 0.2, 0.05, d, slot=slot)
        al = np.array([t for t, _, _ in out["alarms"]])
        assert ((al >= 350) & (al < 360)).any(), (d["calib"], d["action"], al)       # found within ten windows
        assert ((al >= 30) & (al < 350)).sum() <= 1                                   # and next to nothing before (after the start-up)
        z2 = z.copy()
        z2[400:] = z[:100]
        out2 = bk.detector_filter(z2, 0.2, 0.05, d, slot=slot)
        assert np.allclose(out["sigma"][:401], out2["sigma"][:401])                   # no lookahead
        assert [a for a in out["alarms"] if a[0] < 400] == [a for a in out2["alarms"] if a[0] < 400]
        assert np.array_equal(out["boost"][:400], out2["boost"][:400])
    # before the first alarm the detector filter is the fixed filter
    out = bk.detector_filter(z, 0.2, 0.05, det("rank", "restart", h), slot=slot)
    first = out["alarms"][0][0]
    assert np.allclose(out["sigma"][: first + 1], fixed["sigma"][: first + 1])
    assert not np.allclose(out["sigma"][first + 1], fixed["sigma"][first + 1])


def test_restart_recovers_faster_than_a_slow_fixed_filter():
    rng = np.random.default_rng(10)
    gains = []
    for rep in range(6):
        truth, z, _ = break_series(rng, n=5, m=60, T=500, at=350, scale=3.0)
        fixed = bk.detector_filter(z, 0.05, 0.05, None)
        out = bk.detector_filter(z, 0.05, 0.05, det("rank", "restart", bk.cusum_h(1000.0)), slot=np.zeros(len(z), int))
        lf = loss_qlike(fixed["sigma"][350:400], z[350:400]).sum()
        lr = loss_qlike(out["sigma"][350:400], z[350:400]).sum()
        gains.append(1 - lr / lf)
    assert np.mean(gains) > 0.15, gains


def test_level_action_changes_only_level_alarms():
    rng = np.random.default_rng(11)
    z = wishart(rng, np.eye(4), 50, 400)
    z[300:] *= 2.5
    d = det("rank", "level", bk.cusum_h(1000.0), mult=3.0, hold=4, streams=("level_up", "level_down"))
    out = bk.detector_filter(z, 0.2, 0.05, d, slot=np.zeros(400, int))
    assert all(name != "shape" for _, name, _ in out["alarms"])
    assert any(300 <= t < 310 and name == "level_up" for t, name, _ in out["alarms"])


def test_wishart_stat_moments():
    muL, sdL, muS, sdS = bk.wishart_stat_moments(6, 100, reps=3000, seed=0)
    assert -0.06 < muL < 0.0 and 0.03 < sdL < 0.09 and muS > 0 and sdS > 0
    a = bk.wishart_stat_moments(6, 100, reps=500, seed=1)
    assert a == bk.wishart_stat_moments(6, 100, reps=500, seed=1)


def test_detector_model_fixed_equals_filter_model():
    """Through the alignment and the fold interface the fixed DetectorModel is the FilterModel of the robust idea."""
    rng = np.random.default_rng(12)
    per_day, days, n = 2, 90, 4
    T = per_day * days
    slot = np.arange(T) % per_day
    base = rand_spd(rng, n, 3.0)
    sig = np.stack([(1.0 + 0.8 * s) * base for s in slot])
    cov = wishart(rng, sig, 40, T)
    cov[130:] *= 2.0
    train, test = np.arange(120), np.arange(120, T)
    grid = {"aL": (0.2, 0.5), "aS": (0.05, 0.2)}
    spec = dict(p=0.0, psi="clip")
    wrap = lambda m: r2.Aligned(m, r2.make_labels_slot(20), "frtw", stretch=True, tag="slot_min")  # noqa: E731
    a = wrap(rb.FilterModel(spec, grid, hl_days=(5, 10)))
    b = wrap(bk.DetectorModel(rb.FilterModel(spec, grid, hl_days=(5, 10)), None))
    ctx_a, ctx_b = Ctx(cov, slot), Ctx(cov, slot)
    fa = a.predict(ctx_a, a.fit(ctx_a, train), test)
    pb = b.fit(ctx_b, train)
    fb = b.predict(ctx_b, pb, test)
    assert np.allclose(fa, fb, rtol=1e-8, atol=1e-11)
    for calib in ("P", "T", "R"):
        d = {"calib": calib, "k": 0.5, "h": bk.cusum_h(200.0), "action": "gain", "mult": 3.0, "hold": 4, "win": 60, "min": 20}
        c = wrap(bk.DetectorModel(rb.FilterModel(spec, grid, hl_days=(5, 10)), d, m_eff=40, tag="gain_" + calib))
        ctx_c = Ctx(cov, slot)
        pc = c.fit(ctx_c, train)
        fc = c.predict(ctx_c, pc, test)
        assert np.isfinite(fc).all() and np.linalg.eigvalsh(fc).min() > 0
        diag = c.diagnostics(ctx_c, pc, test)
        assert "alarms" in diag and 0.0 <= diag["boost_share"] <= 1.0
        assert pc["base"]["base"]["member"] == pb["base"]["base"]["member"]            # nothing else changes
        cov2 = cov.copy()
        cov2[150:] = cov[:30]                                                           # no lookahead through the wrapper
        ctx_d = Ctx(cov2, slot)
        fd = c.predict(ctx_d, c.fit(ctx_d, train), np.arange(120, 150))
        assert np.allclose(fd, fc[:30], rtol=1e-8, atol=1e-11)
