"""Tests of spdcov.r4_ladder: causality of every factor and of the whole fold, the identity when S = F, the frozen
forecasts reproduced by `full` on the bank, what is and is not equivariant (sizes printed with -s), the directions of
part 2 and the numerical minimiser of part 3."""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import r3_rob_models as frozen
from spdcov import airm
from spdcov import r4_ladder as L
from spdcov.riem_models import Ctx

from tests.test_riem_models import congr, make_folds, noisy_series, rand_spd
from tests.test_robust import rand_gl

OUT = Path(__file__).resolve().parents[1] / "results" / "r4_ladder"
KINDS = ("scalar", "asset", "full", "full_chol", "full_corr")


def pair(seed=3, days=140, per_day=3, n=4):
    """A forecast series and a measurement series: f a smooth path, z a noisy measurement of a distorted f."""
    cov, slot, _ = noisy_series(days=days, per_day=per_day, n=n, m=30, seed=seed)
    f = np.empty_like(cov)
    f[0] = cov[0]
    for t in range(1, len(cov)):
        f[t] = 0.8 * f[t - 1] + 0.2 * cov[t - 1]
    return f, cov, slot


def maxdist(a, b):
    return float(np.max(airm.dist(a, b)))


# ------------------------------------------------------------------------------------------ the factors

@pytest.mark.parametrize("kind", KINDS)
def test_factor_is_causal(kind):
    """G[t] uses f[:t + 1] and z[:t]: changing z from t0 on and f after t0 leaves G[:t0 + 1] bit-identical."""
    f, z, slot = pair()
    t0 = 200
    rng = np.random.default_rng(1)
    z2, f2 = z.copy(), f.copy()
    z2[t0:] = rand_spd(rng, len(z) - t0, n=4) * 1e-4
    f2[t0 + 1:] = rand_spd(rng, len(z) - t0 - 1, n=4) * 1e-4
    g, k = L.FACTORS[kind](f, z, slot)
    g2, k2 = L.FACTORS[kind](f2, z2, slot)
    assert np.array_equal(g[: t0 + 1], g2[: t0 + 1]) and np.array_equal(k[: t0 + 1], k2[: t0 + 1])
    later = t0 + 3                                            # the next window of the slot of t0 has seen z[t0]
    assert not np.allclose(k[later], k2[later])
    # and the factor of a slot does not see the other slots
    z3 = z.copy()
    z3[slot != 1] *= 3.0
    f3 = f.copy()
    k3 = L.FACTORS[kind](f3, z3, slot)[1]
    assert np.array_equal(k[slot == 1], k3[slot == 1])


def test_slot_mean_weights():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(40)
    slot = np.tile(np.arange(2), 20)
    out = L.slot_mean(x, slot, 5.0, np.zeros(()), 0.0)
    assert out[0] == 0.0 and out[1] == 0.0
    t = 31
    u = np.arange(t % 2, t, 2)
    w = 0.5 ** (((t - u) // 2 - 1) / 5.0)
    assert abs(out[t] - (w * x[u]).sum() / w.sum()) < 1e-12
    out = L.slot_mean(x, slot, 5.0, np.ones(()), 10.0)
    assert abs(out[t] - (10.0 + (w * x[u]).sum()) / (10.0 + w.sum())) < 1e-12


@pytest.mark.parametrize("kind", KINDS)
def test_factor_is_the_identity_when_measurement_equals_forecast(kind):
    f, _, slot = pair()
    g, k = L.FACTORS[kind](f, f, slot)
    one = np.eye(4) if k.ndim == 3 else np.ones(k.shape[1:])
    assert np.abs(k - one).max() < 1e-10
    assert np.abs(g - f).max() < 1e-10 * np.abs(f).max()
    assert maxdist(g, f) < 1e-9


def test_full_removes_a_constant_directional_bias_and_asset_only_its_diagonal():
    """z = B f B' with a fixed B: with no prior and a long half-life, `full` in the frame in which f is constant
    recovers z; the per-asset factor recovers the variances only."""
    rng = np.random.default_rng(4)
    f = np.broadcast_to(rand_spd(rng, n=4) * 1e-4, (300, 4, 4)).copy()
    b = np.eye(4) + 0.3 * rng.standard_normal((4, 4))
    z = congr(b, f)
    slot = np.tile(np.arange(3), 100)
    g = L.factor_full(f, z, slot, 1e6, 0.0)[0]
    assert maxdist(g[3:], z[3:]) < 1e-8
    a = L.factor_asset(f, z, slot, 1e6, 0.0)[0]
    assert np.abs(np.einsum("tii->ti", a[3:]) / np.einsum("tii->ti", z[3:]) - 1).max() < 1e-10
    assert maxdist(a[3:], z[3:]) > 0.05


# ------------------------------------------------------------------------------------------ equivariance

def equivariance_sizes(seed=11) -> dict:
    """Largest affine-invariant distance between A G(f, z) A' and G(A f A', A z A') for each rung and class of A."""
    f, z, slot = pair()
    rng = np.random.default_rng(seed)
    n = 4
    mean = z[:300].mean(0)                                    # a "training mean": it turns into A M A'
    maps = {"invertible": rand_gl(rng, n, cond=30.0), "orthogonal": np.linalg.qr(rng.standard_normal((n, n)))[0],
            "diagonal": np.diag(np.exp(rng.uniform(-2, 2, n))), "lower_triangular": np.tril(rng.standard_normal((n, n))) + 2 * np.eye(n)}
    rows = np.arange(len(f))
    out = {}
    for cls, a in maps.items():
        fa, za = congr(a, f), congr(a, z)
        d = {}
        for kind in KINDS:
            d[kind] = maxdist(congr(a, L.FACTORS[kind](f, z, slot)[0]), L.FACTORS[kind](fa, za, slot)[0])
        fr, fr_a = L.Congruence(airm.invsqrtm(mean)), L.Congruence(airm.invsqrtm(congr(a, mean)))
        for kind in ("full", "full_chol"):
            d[f"{kind}@white"] = maxdist(congr(a, L.in_frame(kind, fr, f, z, slot, rows)), L.in_frame(kind, fr_a, fa, za, slot, rows))
        out[cls] = d
    return out


def test_equivariance_of_the_rungs():
    """`full` computed after whitening by the training mean (what the frozen model does through its alignment) is
    equivariant under any invertible A to 1e-8; `full` in the data's own coordinates is equivariant under
    orthogonal A only (the symmetric roots of a varying F turn by a different orthogonal matrix in each window);
    `asset` is equivariant under changes of units only and `full_chol` under lower-triangular maps only."""
    s = equivariance_sizes()
    print("\nequivariance sizes (max affine-invariant distance):")
    for cls, d in s.items():
        print(f"  {cls:17s} " + "  ".join(f"{k} {v:.2e}" for k, v in d.items()))
    if OUT.exists():
        (OUT / "equivariance.json").write_text(json.dumps(s, indent=1))
    tol = 1e-8
    assert s["invertible"]["full@white"] < tol
    assert s["invertible"]["scalar"] < tol
    assert s["orthogonal"]["full"] < tol and s["orthogonal"]["full@white"] < tol
    # not equivariant under a general invertible map
    assert s["invertible"]["asset"] > 1e-3 and s["invertible"]["full_chol"] > 1e-3 and s["invertible"]["full_chol@white"] > 1e-3
    assert s["invertible"]["full"] > 1e-3                     # the bare symmetric-root factor: see the docstring
    assert s["invertible"]["full_corr"] > 1e-3
    # ... and what each of them does respect
    assert s["diagonal"]["asset"] < tol and s["orthogonal"]["asset"] > 1e-3
    assert s["lower_triangular"]["full_chol"] < tol and s["diagonal"]["full_chol"] < tol and s["orthogonal"]["full_chol"] > 1e-3
    assert s["diagonal"]["full"] > 1e-4                       # the bare `full` depends on the units


# ------------------------------------------------------------------------------------------ the fold

@pytest.fixture(scope="module")
def data():
    cov, slot, day = noisy_series(days=130, per_day=3, n=4, m=30, seed=7)
    cov[150, 2, :] *= 20.0
    cov[150, :, 2] *= 20.0
    return cov, slot, make_folds(day)


def run(cov, slot, folds, ids=(0, 1)):
    ctx = Ctx(cov, slot)
    model = frozen.final(ctx.per_day)["r3_rob_slot"]
    out = []
    for i in ids:
        out.append(L.run_fold(cov, slot, folds[i], model, ctx=ctx))
        ctx.clear_fold()
    return out


@pytest.fixture(scope="module")
def runs(data):
    return run(*data)


def test_full_on_the_bank_is_the_frozen_model(data, runs):
    cov, slot, folds = data
    for r in runs:
        f, g = r["frozen"], r["final"]["B:full"]
        assert np.abs(f - g).max() < 1e-9 * np.abs(f).max()
        assert maxdist(f, g) < 1e-8
        assert r["kappa"]["B:full"]["hl"] == r["bank_hl"] and r["kappa"]["B:full"]["cap"] == r["bank_cap"]


def test_none_on_the_bank_is_the_frozen_bank_without_the_slot_factor(data, runs):
    """B:none against the frozen code with the slot factor switched off (kshape = 0)."""
    cov, slot, folds = data
    ctx = Ctx(cov, slot)
    m = frozen.bank(**frozen.ROB)
    for i, r in enumerate(runs):
        p = m.fit(ctx, folds[i].train)
        f = m.predict(ctx, p, folds[i].test)
        ctx.clear_fold()
        assert np.abs(f - r["final"]["B:none"]).max() < 1e-9 * np.abs(f).max()


def test_har_base_is_the_frozen_har(data, runs):
    """H:none is HarCore("matrix", "qlike") on the test rows, as base_models.run_core(scale="none") fills them."""
    from types import SimpleNamespace
    from spdcov import base_models as bm
    cov, slot, folds = data
    hctx = SimpleNamespace(cov=cov, series=SimpleNamespace(slot=slot), per_day=3, memo={})
    for i, r in enumerate(runs):
        pt, _ = bm.HarCore("matrix", "qlike").paths(hctx, folds[i].train, int(folds[i].test.max()) + 1, (None,))
        assert np.array_equal(bm.sym(pt[0][folds[i].test]), r["final"]["H:none"])


def test_every_rung_is_positive_definite_and_complete(data, runs):
    names = set(runs[0]["final"])
    for b in ("H", "B"):
        for k in L.MAIN + ("av_fc", "fv_bc", "full@raw", "full@unit", "full@white", "full_chol@raw", "scalar_all", "asset_all", "full_all"):
            assert f"{b}:{k}" in names
    assert {"Hn:none", "Hn:full", "H:full+k", "H:none+k", "H:full@hl30", "H:asset@hl240"} <= names
    for r in runs:
        for name, f in r["final"].items():
            assert np.isfinite(f).all(), name
            assert np.linalg.eigvalsh(f)[:, 0].min() > 0, name
            assert np.abs(f - np.swapaxes(f, 1, 2)).max() <= 1e-9 * np.abs(f).max(), name


def test_split_is_exact(runs):
    """av_fc has the variances of `asset` and the correlations of `full`; fv_bc the variances of `full` and the
    correlations of the base."""
    from spdcov.base_models import to_corr
    for r in runs:
        for b in ("H", "B"):
            f = r["final"]
            dg = lambda x: np.einsum("tii->ti", x)
            assert np.allclose(dg(f[f"{b}:av_fc"]), dg(f[f"{b}:asset"]), rtol=1e-12)
            assert np.allclose(to_corr(f[f"{b}:av_fc"]), to_corr(f[f"{b}:full"]), atol=1e-12)
            assert np.allclose(dg(f[f"{b}:fv_bc"]), dg(f[f"{b}:full"]), rtol=1e-12)
            assert np.allclose(to_corr(f[f"{b}:fv_bc"]), to_corr(f[f"{b}:none"]), atol=1e-12)
            assert np.allclose(to_corr(f[f"{b}:asset"]), to_corr(f[f"{b}:none"]), atol=1e-10)   # the per-asset factor keeps the correlations


def test_fold_has_no_lookahead(data, runs):
    """Replace every matrix from the middle of the second test block on: every rung's forecasts before it, and
    every choice of the two folds, are bit-identical."""
    cov, slot, folds = data
    t0 = int(folds[1].test[len(folds[1].test) // 2])
    other = cov.copy()
    other[t0:] = rand_spd(np.random.default_rng(8), len(cov) - t0, n=4) * 1e-4
    again = run(other, slot, folds)
    keep0 = np.ones(len(folds[0].test), bool)
    keep1 = folds[1].test <= t0
    for r, r2, keep in zip(runs, again, (keep0, keep1)):
        assert r["kappa"] == r2["kappa"]
        for name, f in r["final"].items():
            assert np.array_equal(f[keep], r2["final"][name][keep]), name
        for tag in ("H", "B"):
            assert np.array_equal(r["ksize"][tag][keep], r2["ksize"][tag][keep])
    last = runs[1]["final"]
    for name in ("H:scalar", "H:asset", "H:full", "B:full", "B:asset", "H:full_chol", "H:full_corr"):
        assert not np.allclose(last[name][-1], again[1]["final"][name][-1]), name


def test_whole_fold_with_full_is_equivariant_on_the_bank(data, runs):
    """B:full, B:scalar and B:none run on A S A' give A F A' (the frozen model's property); B:asset does not."""
    cov, slot, folds = data
    g = rand_gl(np.random.default_rng(21), 4, cond=30.0)
    again = run(congr(g, cov), slot, folds, ids=(0,))[0]
    f = runs[0]["final"]
    sizes = {k: maxdist(congr(g, f[k]), again["final"][k]) for k in ("B:none", "B:scalar", "B:full", "B:full_noclip", "B:asset", "B:full_chol")}
    print("\nwhole fold on the bank under a random invertible A: " + "  ".join(f"{k} {v:.2e}" for k, v in sizes.items()))
    if OUT.exists():
        (OUT / "equivariance_fold.json").write_text(json.dumps(sizes, indent=1))
    for k in ("B:none", "B:scalar", "B:full", "B:full_noclip"):
        assert sizes[k] < 1e-8, k
    assert sizes["B:asset"] > 1e-3 and sizes["B:full_chol"] > 1e-3


# ------------------------------------------------------------------------------------------ parts 2 and 3

def test_directions():
    rng = np.random.default_rng(2)
    roots = ["ES", "NQ", "GC", "SI", "ZC"]
    cov = rand_spd(rng, 50, n=5)
    u, labels, info = L.directions(cov, roots)
    m = cov.mean(0)
    assert labels[:5] == [f"eig{k}" for k in range(1, 6)] and "pair:ES-NQ" in labels and "pair:GC-SI" in labels and "pair:ZC-ZW" not in labels
    assert np.allclose((u * u).sum(0), 1.0)
    sd = np.sqrt(np.diag(m))
    v = u[:, :5] * sd[:, None]
    c = m / np.outer(sd, sd)
    lam = np.einsum("ik,ij,jk->k", v, c, v) / (v * v).sum(0)
    assert np.all(np.diff(lam) <= 1e-12) and np.allclose(lam, info["eigenvalues"])       # eigenvalues of the correlation matrix, descending
    p = u[:, labels.index("pair:ES-NQ")]
    assert abs(p @ m @ np.eye(5)[1]) < 1e-12 * np.abs(m).max() and p[0] > 0 and np.all(p[2:] == 0)
    r = u[:, labels.index("res:GC")]
    mr = m @ r
    assert np.abs(np.delete(mr, 2)).max() < 1e-10 * abs(mr[2])
    f = rand_spd(rng, 7, n=5)
    s = rand_spd(rng, 7, n=5)
    q = L.q_dir(f, s, u)
    i = labels.index("out:SI")
    ratio = s[:, 3, 3] / f[:, 3, 3]
    assert np.allclose(q[:, i], ratio - np.log(ratio) - 1) and (q >= 0).all()
    assert np.allclose(L.q_dir(f, f, u), 0.0, atol=1e-12)


def test_size_of_a_factor():
    rng = np.random.default_rng(3)
    k = rand_spd(rng, 6, n=4, cond=3.0)
    tot, lev, dg, off = L.logm_parts(k)
    assert np.allclose(tot, airm.dist(np.broadcast_to(np.eye(4), k.shape), k)) and np.allclose(tot ** 2, lev ** 2 + dg ** 2 + off ** 2)
    tot, lev, dg, off = L.logm_parts(np.broadcast_to(3.0 * np.eye(4), (2, 4, 4)))
    assert np.allclose(tot, 2 * np.log(3.0)) and np.allclose(lev, tot) and np.abs(dg).max() < 1e-7 and np.abs(off).max() < 1e-7
    f0 = rand_spd(rng, 6, n=4)
    d = np.exp(rng.uniform(-1, 1, (6, 4)))
    g = f0 * d[:, :, None] * d[:, None, :]
    t, lev, v, rest = L.correction_parts(f0, g)
    assert np.abs(rest).max() < 1e-6 and (t <= lev + v + 1e-9).all()      # a change of variances only: no third leg
    t, lev, v, rest = L.correction_parts(f0, 2.0 * f0)
    assert np.allclose(t, lev) and np.allclose(lev, 2 * np.log(2.0)) and np.abs(v).max() < 1e-6 and np.abs(rest).max() < 1e-6


def test_stein_optimal_factor_is_the_arithmetic_mean_of_the_whitened_measurements():
    from spdcov import evaluate as ev
    from spdcov import robust as rb
    f, z, _ = pair(days=60, per_day=2)
    r, ir = rb._sym_roots(f)
    nt = L.sym(ir @ z @ ir)
    nbar = nt.mean(0)
    res = L.numeric_minimiser(f, z)
    direct = float(ev.loss_qlike(L.sym(r @ nbar @ r), z).mean())
    assert abs(L.stein_mean(nbar, nbar, float(np.linalg.slogdet(nt)[1].mean())) - direct) < 1e-9
    assert res["loss"] >= direct - 1e-10 and res["loss"] - direct < 1e-8
    assert airm.dist(nbar, res["K"]) < 1e-4
    assert direct < float(ev.loss_qlike(f, z).mean())


def test_only_development_names():
    for bad in ("hold_tick_w70", "pre_w70", "pre17_tick_w35", "f1_tick_w70", "f2_w70", "w70", "wide_n36_tick_w15"):
        with pytest.raises(SystemExit):
            L.check_name(bad)
    L.check_name("tick_w70")
    L.check_name("v2_w70")
