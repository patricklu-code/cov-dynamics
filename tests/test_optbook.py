"""Tests of spdcov/optbook.py (amendment A21): the risk matrix, the hedged pairs, the two books."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spdcov import optbook as ob
from spdcov import optvar as ov

ROOTS18 = ["ES", "NQ", "RTY", "GC", "SI", "HG", "6E", "6J", "6B", "6A", "6C", "ZC", "ZS", "ZW", "CL", "NG", "BTC", "ETH"]
G2 = {"g1": ("A", "B"), "g2": ("C", "D")}
ABCD = ["A", "B", "C", "D"]


def _cov(sd, rho, groups):
    """Covariance of the returns over a window: correlation `rho` inside a group of positions, 0 between groups."""
    sd = np.asarray(sd, float)
    R = np.eye(len(sd))
    for g in groups:
        for i in g:
            for j in g:
                if i != j:
                    R[i, j] = rho
    return R * np.outer(sd, sd)


def _realised(F, m, N, seed):
    """Realised variances (N, n): sums of m squared Gaussian returns with covariance F / m each."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((N, m, len(F))) @ np.linalg.cholesky(F / m).T
    return (r ** 2).sum(1)


# ------------------------------------------------------------------ the risk matrix

def test_risk_matrix_and_hedge_ratio_by_hand():
    F = np.array([[4.0, 1.0, 0.5], [1.0, 9.0, -3.0], [0.5, -3.0, 16.0]])
    b = np.array([2.0, 3.0, 4.0])
    Q = ob.risk_matrix(F, b)
    assert Q == pytest.approx(np.array([[16 / 4, 1 / 6, 0.25 / 8], [1 / 6, 81 / 9, 9 / 12], [0.25 / 8, 9 / 12, 256 / 16]]))
    assert Q == pytest.approx(np.diag(1 / b) @ (F * F) @ np.diag(1 / b))
    assert ob.risk_matrix(F, b, [2, 0]) == pytest.approx(Q[np.ix_([2, 0], [2, 0])])
    assert ob.hedge_ratio(F, b, 0, 1) == pytest.approx(Q[0, 1] / Q[1, 1]) and ob.hedge_ratio(F, b, 0, 1) == pytest.approx(1 / 54)
    assert ob.hedge_ratio(F, b, 1, 2) == pytest.approx((3 / 16) ** 2 * 4 / 3)             # the sign of the covariance does not matter
    # a stack of windows; a missing or non-positive b
    Fs, bs = np.stack([F, 2 * F]), np.stack([b, [2.0, 0.0, np.nan]])
    Qs = ob.risk_matrix(Fs, bs)
    assert Qs.shape == (2, 3, 3) and Qs[0] == pytest.approx(Q) and Qs[1, 0, 0] == pytest.approx(64 / 4) and np.isnan(Qs[1, 1]).all() and np.isnan(Qs[1, :, 2]).all()
    h = ob.hedge_ratio(Fs, bs, 0, 1)
    assert h[0] == pytest.approx(1 / 54) and np.isnan(h[1]) and np.isnan(ob.hedge_ratio(np.full((3, 3), np.nan), b, 0, 1))
    assert ob.rv_cov(F, 14) == pytest.approx(2 * F ** 2 / 14)


def test_covariance_of_realised_variances_is_2_F2_over_m():
    """Simulated Gaussian returns: cov(RV_i, RV_j) = 2 F_ij^2 / m, whatever the sign of F_ij; so the covariance of the
    payoffs in units of b is (2 / m) Q, the regression of payoff i on payoff j has slope Q_ij / Q_jj, and the variance
    left is 1 - (squared correlation)^2 of what it was."""
    m, N = 14, 400_000
    F = _cov([1.0, 2.0, 0.5, 1.5], 0.9, [(0, 1)]) * 1e-3
    F[2, 3] = F[3, 2] = 0.6 * np.sqrt(F[2, 2] * F[3, 3])
    F[0, 1] = F[1, 0] = -F[0, 1]                                    # a negative correlation hedges the same way
    F[0, 2] = F[2, 0] = 0.3 * np.sqrt(F[0, 0] * F[2, 2])
    RV = _realised(F, m, N, 0)
    assert RV.mean(0) == pytest.approx(np.diag(F), rel=5e-3)
    S, want = np.cov(RV.T), ob.rv_cov(F, m)
    scale = np.sqrt(np.outer(np.diag(want), np.diag(want)))
    assert np.abs((S - want) / scale).max() < 0.015
    assert S[0, 1] / want[0, 1] == pytest.approx(1.0, abs=0.02) and S[2, 3] / want[2, 3] == pytest.approx(1.0, abs=0.02)
    assert abs(S[1, 3]) / scale[1, 3] < 0.01 and S[0, 2] / scale[0, 2] == pytest.approx(0.09, abs=0.01)
    b = np.array([1.3, 0.7, 1.1, 0.9]) * np.diag(F)
    P = RV / b - 1.0
    assert np.cov(P.T) == pytest.approx(2.0 / m * ob.risk_matrix(F, b), rel=0.03, abs=2e-3)
    h = ob.hedge_ratio(F, b, 0, 1)
    c = np.cov(P[:, 0], P[:, 1])
    assert c[0, 1] / c[1, 1] == pytest.approx(h, rel=0.02)
    assert np.var(P[:, 0] - h * P[:, 1]) / np.var(P[:, 0]) == pytest.approx(1 - 0.9 ** 4, abs=0.01)


def test_earlier_mean_matrix_uses_earlier_windows_of_the_slot():
    rng = np.random.default_rng(1)
    W = 200
    slot = np.arange(W) % 2
    C = rng.normal(size=(W, 2, 2))
    M = ob.earlier_mean_matrix(C, slot)
    assert np.isnan(M[:40]).all() and np.isfinite(M[40:]).all()                       # 20 earlier windows of the slot
    assert M[40] == pytest.approx(C[0:40:2].mean(0)) and M[41] == pytest.approx(C[1:41:2].mean(0))
    assert M[199] == pytest.approx(C[79:199:2].mean(0)) and M[160] == pytest.approx(C[40:160:2].mean(0))      # the latest 60
    C2 = C.copy()
    C2[150:] = 5.0
    assert np.array_equal(M[:151], ob.earlier_mean_matrix(C2, slot)[:151], equal_nan=True)     # window 150 does not see itself
    assert not np.allclose(M[152:], ob.earlier_mean_matrix(C2, slot)[152:])
    C3 = C.copy()
    C3[100, 0, 1] = np.nan                                                            # a matrix with a hole is left out
    M3 = ob.earlier_mean_matrix(C3, slot)
    assert M3[150] == pytest.approx(np.delete(C[30:150:2], 35, axis=0).mean(0)) and M3[101] == pytest.approx(M[101])
    short = ob.earlier_mean_matrix(C, slot, lookback=5, min_days=2)
    assert np.isnan(short[:4]).all() and short[4] == pytest.approx(C[[0, 2]].mean(0)) and short[50] == pytest.approx(C[40:50:2].mean(0))


def test_panel_and_pairs():
    index = pd.DataFrame({"day": ["d1", "d1", "d2"], "slot": [0, 1, 0]})
    t = pd.DataFrame({"root": ["A", "B", "A", "Z", "B"], "day": ["d1", "d1", "d2", "d1", "d9"], "slot": [0, 0, 0, 1, 0], "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
    P = ob.panel(t, "v", index, ["A", "B"])
    assert np.array_equal(P, np.array([[1.0, 2.0], [np.nan, np.nan], [3.0, np.nan]]), equal_nan=True)
    Pm = ob.panel(t, "v", index, ["B", "A"], mask=[True, True, False, True, True])
    assert np.array_equal(Pm, np.array([[2.0, 1.0], [np.nan, np.nan], [np.nan, np.nan]]), equal_nan=True)
    pairs = ob.ordered_pairs(ROOTS18)
    assert len(pairs) == 6 + 6 + 20 + 6 + 2 + 2 and len(set(pairs)) == 42
    name = lambda p: (ROOTS18[p[0]], ROOTS18[p[1]], p[2])
    assert ("ES", "NQ", "equity") in map(name, pairs) and ("NQ", "ES", "equity") in map(name, pairs) and ("NG", "CL", "energy") in map(name, pairs)
    assert not any(a == c for a, c, _ in pairs) and not any({ROOTS18[a], ROOTS18[c]} == {"ES", "GC"} for a, c, _ in pairs)
    assert [name3 for *_, name3 in ob.ordered_pairs(["ES", "GC", "NQ", "CL"])] == ["equity", "equity"]
    assert ob.ordered_pairs(["A", "B", "C"], {"g": ("A", "C")}) == [(0, 2, "g"), (2, 0, "g")]


# ------------------------------------------------------------------ measure 1

def _pair_inputs(W=40, seed=2):
    rng = np.random.default_rng(seed)
    roots = ["ES", "NQ", "GC"]
    payoff = rng.normal(size=(W, 3))
    payoff[3, 0], payoff[7, 1], payoff[9, 2] = np.nan, np.nan, np.nan
    b = np.exp(0.2 * rng.normal(size=(W, 3)))

    def mat(s):
        A = np.random.default_rng(s).normal(size=(W, 3, 3))
        return A @ A.transpose(0, 2, 1) + 0.5 * np.eye(3)

    mats = {"har_matrix": mat(10), "m2": mat(11), ob.STATIC: mat(12)}
    mats["m2"][5] = np.nan                                           # no forecast: the cell is out of every comparison with m2
    mats[ob.STATIC][:8] = np.nan                                     # no earlier days yet
    day = np.repeat(np.arange(W // 2), 2)
    return roots, payoff, b, mats, day


def _hand_ss(e_k, e_ref, days_drawn, day):
    """Sum of squares about the pair mean of both hedges on the cells where both are defined, days drawn with repeats."""
    rows = np.concatenate([np.flatnonzero(day == d) for d in days_drawn])
    a, r = e_k[rows], e_ref[rows]
    ok = np.isfinite(a) & np.isfinite(r)
    a, r = a[ok], r[ok]
    return ((a - a.mean()) ** 2).sum() if len(a) else 0.0, ((r - r.mean()) ** 2).sum() if len(r) else 0.0, int(ok.sum())


def test_pair_variance_by_hand():
    roots, payoff, b, mats, day = _pair_inputs()
    out = ob.pair_variance(payoff, b, mats, day, roots, block=5, n_boot=60, seed=3)
    want = [("m2", "har_matrix"), ("har_matrix", "none"), ("m2", "none"), ("har_matrix", "static"), ("m2", "static"), ("static", "none")]
    assert sorted(set(zip(out["hedge"], out["ref"]))) == sorted(want)
    assert set(out["group"]) == {"all", "equity"}                     # GC has no partner here
    e = {}
    for k in ("har_matrix", "m2", ob.STATIC, ob.NONE):
        for i, j in ((0, 1), (1, 0)):
            h = 0.0 if k == ob.NONE else (mats[k][:, i, j] / mats[k][:, j, j]) ** 2 * b[:, j] / b[:, i]
            e[(k, i)] = payoff[:, i] - h * payoff[:, j]
    idx = ov.block_indices([20], 5, 60, 3)
    for k, ref in want:
        row = out[(out["hedge"] == k) & (out["ref"] == ref) & (out["group"] == "all")].iloc[0]
        parts = [_hand_ss(e[(k, i)], e[(ref, i)], np.arange(20), day) for i in (0, 1)]
        cells = sum(p[2] for p in parts)
        assert row["cells"] == cells and row["pairs"] == 2
        assert row["var"] == pytest.approx(sum(p[0] for p in parts) / cells, rel=1e-10) and row["var_ref"] == pytest.approx(sum(p[1] for p in parts) / cells, rel=1e-10)
        assert row["ratio"] == pytest.approx(sum(p[0] for p in parts) / sum(p[1] for p in parts), rel=1e-10)
        boot = []
        for draw in idx:                                              # every resample by hand: days with repeats, pair means recomputed
            parts = [_hand_ss(e[(k, i)], e[(ref, i)], draw, day) for i in (0, 1)]
            boot.append(sum(p[0] for p in parts) / sum(p[1] for p in parts))
        assert (row["lo"], row["hi"]) == pytest.approx(tuple(np.quantile(boot, [0.025, 0.975])), rel=1e-8)
        same = out[(out["hedge"] == k) & (out["ref"] == ref) & (out["group"] == "equity")].iloc[0]
        assert same["ratio"] == row["ratio"] and same["cells"] == row["cells"]
    cells = out[out["group"] == "all"].set_index(["hedge", "ref"])["cells"]
    both = np.isfinite(payoff[:, 0]) & np.isfinite(payoff[:, 1])
    assert cells[("har_matrix", "none")] == 2 * both.sum() == 76 and cells[("m2", "none")] == 74 and cells[("m2", "static")] == 2 * both[8:].sum()
    # a chosen list of comparisons, other groups, no bootstrap interval without days to resample
    one = ob.pair_variance(payoff, b, mats, day, roots, {"x": ("ES", "GC"), "y": ("NQ",)}, [("m2", ob.NONE)], n_boot=20)
    assert list(one["group"]) == ["all", "x"] and one["pairs"].tolist() == [2, 2]
    none = ob.pair_variance(payoff, b, mats, day, ["ES", "GC", "CL"], n_boot=20)
    assert len(none) == 0 and list(none.columns)[:3] == ["group", "hedge", "ref"]


def test_pair_variance_on_simulated_payoffs():
    """Constant true matrix, correlation 0.9 inside a group: the true hedge leaves 1 - 0.9^4 of the variance, a matrix
    with the right variances and correlation 0.5 leaves 1 - 2 (0.25)(0.81) + 0.25^2, a diagonal matrix leaves it all."""
    m, W = 14, 6000
    sd = np.array([1.0, 2.0, 0.5, 1.5]) * 1e-2
    F = _cov(sd, 0.9, [(0, 1), (2, 3)])
    b = np.broadcast_to(np.array([1.3, 0.7, 1.1, 0.9]) * np.diag(F), (W, 4))
    payoff = _realised(F, m, W, 4) / b - 1.0
    stack = lambda A: np.broadcast_to(A, (W, 4, 4))
    mats = {"true": stack(F), "half": stack(_cov(sd, 0.5, [(0, 1), (2, 3)])), "diagonal": stack(np.diag(np.diag(F))),
            "wrong_group": stack(_cov(sd, 0.9, [(0, 2), (1, 3)]))}
    day = np.repeat(np.arange(W // 4), 4)
    cmp = [(k, ob.NONE) for k in mats] + [("true", "half")]
    out = ob.pair_variance(payoff, b, mats, day, ABCD, G2, cmp, n_boot=200)
    r = out[out["group"] == "all"].set_index(["hedge", "ref"])
    assert r.loc[("true", "none"), "ratio"] == pytest.approx(1 - 0.9 ** 4, abs=0.03) and r.loc[("true", "none"), "hi"] < 0.45
    assert r.loc[("half", "none"), "ratio"] == pytest.approx(1 - 2 * 0.25 * 0.81 + 0.25 ** 2, abs=0.03)
    assert r.loc[("diagonal", "none"), ["ratio", "lo", "hi"]].tolist() == [1.0, 1.0, 1.0]
    assert r.loc[("wrong_group", "none"), "ratio"] == 1.0            # its correlations are between groups: no pair of a group is hedged
    assert r.loc[("true", "half"), "hi"] < 1.0 and r.loc[("true", "none"), "cells"] == 4 * W and r.loc[("true", "none"), "pairs"] == 4
    assert r.loc[("true", "none"), "var_ref"] == pytest.approx(np.mean(2.0 / m * np.array([1.3, 0.7, 1.1, 0.9]) ** -2.0), rel=0.05)
    g = out[(out["hedge"] == "true") & (out["ref"] == "none")].set_index("group")
    assert set(g.index) == {"all", "g1", "g2"} and g.loc["g1", "cells"] == 2 * W and g.loc["g2", "ratio"] == pytest.approx(1 - 0.9 ** 4, abs=0.04)


# ------------------------------------------------------------------ measure 1 as changed by the A21 note

def _ss(x, mask, rows):
    v = x[rows][mask[rows]]
    return ((v - v.mean()) ** 2).sum() if len(v) else 0.0


def test_surprise():
    p, f, b = np.array([[0.5, -1.0, np.nan, 2.0, 1.0]]), np.array([[2.0, 1.0, 1.0, np.nan, 1.0]]), np.array([[1.0, 2.0, 1.0, 1.0, 0.0]])
    s = ob.surprise(p, f, b)
    assert s[0, 0] == pytest.approx(0.5 - 1.0) and s[0, 1] == pytest.approx(-1.0 + 0.5) and np.isnan(s[0, 2:]).all()
    assert np.array_equal(ob.surprise(p, b, b)[0, :2], p[0, :2])              # a forecast equal to the break-even expects nothing


def test_hedge_ratios_by_hand():
    roots, payoff, b, mats, day = _pair_inputs()
    static = mats.pop(ob.STATIC)
    rng = np.random.default_rng(5)
    f = {k: b * np.exp(0.3 * rng.normal(size=b.shape)) for k in mats}
    f["m2"][11, 0] = np.nan                                           # no forecast variance: the window is out for both pairs of m2
    out = ob.hedge_ratios(payoff, f, b, mats, day, roots, static, block=5, n_boot=60, seed=3)
    assert list(zip(out["group"], out["model"])) == [("all", "har_matrix"), ("all", "m2"), ("equity", "har_matrix"), ("equity", "m2")]
    U, E, S = {}, {}, {}
    for k in mats:
        s = payoff - (f[k] / b - 1.0)
        for i, j in ((0, 1), (1, 0)):
            h = (mats[k][:, i, j] / mats[k][:, j, j]) ** 2 * b[:, j] / b[:, i]
            hs = (static[:, i, j] / static[:, j, j]) ** 2 * b[:, j] / b[:, i]
            U[(k, i)], E[(k, i)], S[(k, i)] = s[:, i], s[:, i] - h * s[:, j], s[:, i] - hs * s[:, j]
    idx = ov.block_indices([20], 5, 60, 3)
    rows_of = lambda draw: np.concatenate([np.flatnonzero(day == d) for d in draw])
    every = np.arange(len(day))

    def ratio(num, den, mask, rows, k):
        return sum(_ss(num[(k, i)], mask[i], rows) for i in (0, 1)) / sum(_ss(den[(k, i)], mask[i], rows) for i in (0, 1))

    for k in mats:
        row = out[(out["model"] == k) & (out["group"] == "all")].iloc[0]
        ok = {i: np.isfinite(E[(k, i)]) for i in (0, 1)}
        oks = {i: ok[i] & np.isfinite(S[(k, i)]) for i in (0, 1)}
        okb = {i: ok[i] & np.isfinite(E[("har_matrix", i)]) for i in (0, 1)}
        cells = int(ok[0].sum() + ok[1].sum())
        assert row["cells"] == cells and row["pairs"] == 2 and row["cells_static"] == oks[0].sum() + oks[1].sum() and row["cells_base"] == okb[0].sum() + okb[1].sum()
        assert row["var_s"] == pytest.approx(sum(_ss(U[(k, i)], ok[i], every) for i in (0, 1)) / cells, rel=1e-10)
        want = {"ratio": lambda r: ratio(E, U, ok, r, k), "static": lambda r: ratio(S, U, oks, r, k), "ratio_s": lambda r: ratio(E, U, oks, r, k),
                "vs_static": lambda r: ratio(E, U, oks, r, k) / ratio(S, U, oks, r, k),
                "vs_base": lambda r: ratio(E, U, okb, r, k) / ratio(E, U, okb, r, "har_matrix")}
        for name, fn in want.items():
            assert row[name] == pytest.approx(fn(every), rel=1e-10), name
            boot = [fn(rows_of(draw)) for draw in idx]               # every resample by hand: days with repeats, pair means recomputed
            assert (row[name + "_lo"], row[name + "_hi"]) == pytest.approx(tuple(np.quantile(boot, [0.025, 0.975])), rel=1e-8), name
        same = out[(out["model"] == k) & (out["group"] == "equity")].iloc[0]
        assert same["ratio"] == row["ratio"] and same["cells"] == row["cells"]
    r = out[out["group"] == "all"].set_index("model")
    both = np.isfinite(payoff[:, 0]) & np.isfinite(payoff[:, 1])
    assert r.loc["har_matrix", "cells"] == 2 * both.sum() == 76 and r.loc["m2", "cells"] == 72 and r.loc["har_matrix", "cells_static"] == 2 * both[8:].sum()
    assert r.loc["m2", "cells_base"] == 72 and r.loc["har_matrix", ["vs_base", "vs_base_lo", "vs_base_hi"]].tolist() == [1.0, 1.0, 1.0]
    # without a static matrix and without the base: those columns are empty; no pair, no row
    bare = ob.hedge_ratios(payoff, {"m2": f["m2"]}, b, {"m2": mats["m2"]}, day, roots, n_boot=20)
    assert bare["ratio"].notna().all() and bare["static"].isna().all() and bare["vs_base"].isna().all() and (bare["cells_static"] == 0).all()
    none = ob.hedge_ratios(payoff, f, b, mats, day, ["ES", "GC", "CL"], static, n_boot=20)
    assert len(none) == 0 and list(none.columns)[:2] == ["group", "model"]


def test_hedge_ratios_on_simulated_payoffs():
    """Correlation 0.9 inside a group and a variance level that moves from window to window, root by root, and is
    known to the model. The true matrix leaves 1 - 0.9^4 of the variance of s; on the payoff itself (A21 as first
    written) the same hedge adds variance, because h moves with the level and the payoff has a level."""
    m, W, rho = 14, 8000, 0.9
    sd = np.array([1.0, 2.0, 0.5, 1.5]) * 1e-2
    R = _cov(np.ones(4), rho, [(0, 1), (2, 3)])
    rng = np.random.default_rng(8)
    scale = np.exp(0.4 * rng.normal(size=(W, 4)))
    v = scale * sd ** 2                                               # the true variance of each window
    rv = v * _realised(R, m, W, 4)
    b = np.broadcast_to(np.array([1.3, 0.7, 1.1, 0.9]) * sd ** 2, (W, 4))
    payoff = rv / b - 1.0
    F = R[None] * np.sqrt(v[:, :, None] * v[:, None, :])
    eye = np.eye(4, dtype=bool)
    Fd = np.where(eye[None], F, 0.0)
    Fh = np.where(eye[None], F, F * 0.5 / rho)                        # the right variances, correlation 0.5
    noisy = v * np.exp(0.5 * rng.normal(size=(W, 4)))
    f = {"true": v, "double": 2.0 * v, "half": v, "diagonal": v, "noisy": noisy}
    mats = {"true": F, "double": 2.0 * F, "half": Fh, "diagonal": Fd, "noisy": F}
    day = np.repeat(np.arange(W // 4), 4)
    static = np.broadcast_to(_cov(sd, rho, [(0, 1), (2, 3)]), (W, 4, 4))   # the right correlations at the average level
    out = ob.hedge_ratios(payoff, f, b, mats, day, ABCD, static, G2, base="true", n_boot=200)
    r = out[out["group"] == "all"].set_index("model")
    assert r.loc["true", "ratio"] == pytest.approx(1 - rho ** 4, abs=0.03) and r.loc["true", "ratio_hi"] < 0.42 and r.loc["true", "cells"] == 4 * W
    assert r.loc["half", "ratio"] == pytest.approx(1 - 2 * 0.25 * 0.81 + 0.25 ** 2, abs=0.03) and r.loc["half", "vs_base_lo"] > 1.5
    assert r.loc["diagonal", ["ratio", "ratio_lo", "ratio_hi"]].tolist() == [1.0, 1.0, 1.0]
    # The ratio is relative to the model's own s, so it does not rank forecasts of the variance. A forecast twice too
    # high with the same correlations: s carries the level v / b, which the hedge removes with the rest, and the ratio
    # is LOWER than with the true forecast (0.19 against 0.34 here). Noise in f is part of s and is not hedged: higher.
    assert r.loc["double", "ratio"] == pytest.approx(0.187, abs=0.03) and r.loc["double", "vs_base_hi"] < 1.0
    assert r.loc["noisy", "ratio"] > 1.0 and r.loc["noisy", "vs_base_lo"] > 1.0
    assert r.loc["true", "vs_base"] == 1.0 and r.loc["true", "static"] > r.loc["true", "ratio"] and r.loc["true", "vs_static_hi"] < 1.0
    g = out[out["model"] == "true"].set_index("group")
    assert set(g.index) == {"all", "g1", "g2"} and g.loc["g1", "cells"] == 2 * W and g.loc["g2", "ratio"] == pytest.approx(1 - rho ** 4, abs=0.04)
    first = ob.pair_variance(payoff, b, {"true": F}, day, ABCD, G2, [("true", ob.NONE)], n_boot=20)
    assert first[first["group"] == "all"]["ratio"].iloc[0] > 1.0      # A21 as first written, same data, same matrix


# ------------------------------------------------------------------ measure 2 (withdrawn by the A21 note; not used on real data)

def test_books_by_hand():
    F = np.array([[4.0, 1.5, 0.5], [1.5, 9.0, -3.0], [0.5, -3.0, 16.0]])
    b = np.array([2.0, 3.0, 4.0])
    z = np.array([1.0, -0.5, np.nan])
    bk = ob.books(z[None], F[None], b[None])
    assert bk["status"].tolist() == ["ok"] and bk["roots"].tolist() == [2]
    Q = np.array([[16 / 4, 2.25 / 6], [2.25 / 6, 81 / 9]])
    wd, wf = z[:2] / np.diag(Q), np.linalg.solve(Q, z[:2])
    assert bk["diag"][0, :2] == pytest.approx(wd / np.sqrt(wd @ Q @ wd)) and bk["full"][0, :2] == pytest.approx(wf / np.sqrt(wf @ Q @ wf))
    assert np.isnan(bk["diag"][0, 2]) and np.isnan(bk["full"][0, 2])
    for k in ob.BOOKS:
        assert bk[k][0, :2] @ Q @ bk[k][0, :2] == pytest.approx(1.0)
    assert z[:2] @ bk["full"][0, :2] >= z[:2] @ bk["diag"][0, :2]                    # `full` has the most z per unit of predicted risk
    # all three roots; a diagonal matrix gives the same book twice
    z3 = np.array([1.0, -0.5, 2.0])
    b3 = ob.books(z3[None], F[None], b[None])
    Q3 = ob.risk_matrix(F, b)
    assert b3["full"][0] == pytest.approx(np.linalg.solve(Q3, z3) / np.sqrt(z3 @ np.linalg.solve(Q3, z3))) and b3["roots"][0] == 3
    dg = ob.books(z3[None], np.diag(np.diag(F))[None], b[None])
    assert dg["full"][0] == pytest.approx(dg["diag"][0], rel=1e-12) and dg["diag"][0] == pytest.approx(z3 / np.diag(Q3) / np.sqrt((z3 ** 2 / np.diag(Q3)).sum()))
    # the cases without a book
    Fs = np.array([[4.0, 6.0, 0.0], [6.0, 9.0, 0.0], [0.0, 0.0, 16.0]])     # correlation 1 between the first two roots: Q is singular
    near = Fs.copy()
    near[0, 1] = near[1, 0] = 6.0 * 0.9995                           # correlation 0.9995: 0.999 in Q, smallest eigenvalue 0.001
    Fn = F.copy()
    Fn[0, 1] = np.nan
    Z = np.array([z3, z3, z3, z3, [np.nan] * 3, [0.0, 0.0, 0.0], z3, [np.nan, np.nan, 1.5], z3])
    FF = np.stack([F, Fs, near, Fn, F, F, F, Fn, Fs])
    B = np.tile(b, (9, 1))
    B[6, 1] = np.nan
    Z[8, 0] = np.nan                                                 # the singular pair is not both in the book
    out = ob.books(Z, FF, B)
    assert out["status"].tolist() == ["ok", "singular", "ok", "no_matrix", "none", "zero", "no_matrix", "ok", "ok"]
    assert np.isnan(out["full"][[1, 3, 4, 5, 6]]).all() and np.isnan(out["diag"][[1, 3, 4, 5, 6]]).all() and out["roots"].tolist() == [3, 0, 3, 0, 0, 0, 0, 1, 2]
    assert out["full"][7, 2] == pytest.approx(out["diag"][7, 2]) and out["full"][7, 2] == pytest.approx(1.0 / np.sqrt(Q3[2, 2]))    # one root: risk 1
    assert ob.books(Z, FF, B, tol=0.01)["status"].tolist()[2] == "singular"          # the tolerance is on the correlation form of Q
    assert ob.books(Z[:1], FF[:1] * 1e-6, B[:1] * 1e-6)["full"][0] == pytest.approx(out["full"][0], rel=1e-9)   # no matter the units


def _book_world(W=2400, seed=5, mu_sd=0.05):
    m = 14
    sd = np.array([1.0, 2.0, 0.5, 1.5]) * 1e-2
    F = _cov(sd, 0.9, [(0, 1), (2, 3)])
    b = np.broadcast_to(np.array([1.3, 0.7, 1.1, 0.9]) * np.diag(F), (W, 4)).copy()
    rng = np.random.default_rng(seed)
    mu = mu_sd * rng.normal(size=(W, 4))                             # the expected payoff of each straddle, known to the book
    payoff = mu + (_realised(F, m, W, seed + 1) - np.diag(F)) / b
    cost = np.full((W, 4), 0.01) * np.array([1.0, 2.0, 1.0, 3.0])
    day = np.repeat(np.arange(W // 4), 4)
    stack = lambda A: np.broadcast_to(A, (W, 4, 4))
    return m, F, b, mu, payoff, cost, day, stack


def test_book_table_full_beats_diag_with_the_true_matrix():
    m, F, b, mu, payoff, cost, day, stack = _book_world()
    z = {"true": mu, "diagonal": mu, "half": mu}
    mats = {"true": stack(F), "diagonal": stack(np.diag(np.diag(F))), "half": stack(_cov(np.sqrt(np.diag(F)), 0.5, [(0, 1), (2, 3)]))}
    stats, paired, status, daily = ob.book_table(z, payoff, cost, mats, b, day, n_boot=300)
    assert list(stats.index) == [(k, bk) for k in z for bk in ob.BOOKS] and (stats["windows"] == 2400).all() and (stats["days"] == 600).all()
    assert (stats["roots"] == 4).all() and status["ok"].tolist() == [2400] * 3
    sg = stats["sharpe_gross"]
    assert sg[("true", "full")] > 1.3 * sg[("true", "diag")] > 0 and sg[("true", "full")] > sg[("half", "full")] > sg[("half", "diag")]
    assert sg[("diagonal", "full")] == pytest.approx(sg[("diagonal", "diag")], rel=1e-9)
    p = paired.set_index(["a", "b", "stat"])
    assert list(paired["a"].unique()) == ["true full", "diagonal full", "half full"] and len(paired) == 6
    assert p.loc[("true full", "true diag", "sharpe_gross"), "lo"] > 0 and p.loc[("true full", "true diag", "sharpe_gross"), "diff"] == pytest.approx(sg[("true", "full")] - sg[("true", "diag")])
    assert abs(p.loc[("diagonal full", "diagonal diag", "sharpe_gross"), "diff"]) < 1e-9
    # the books have the predicted risk: variance of the payoff about its expected value is 2 / m for both
    bk = ob.books(mu, mats["true"], b)
    for k in ob.BOOKS:
        assert ((bk[k] * (payoff - mu)).sum(1)).var() == pytest.approx(2.0 / m, rel=0.08)
    assert ((bk["full"] * mu).sum(1) >= (bk["diag"] * mu).sum(1) - 1e-12).all()      # more expected payoff per unit of risk in every window
    # the daily sums by hand, before and after costs
    for k in ob.BOOKS:
        g = (bk[k] * payoff).sum(1)
        c = (np.abs(bk[k]) * cost).sum(1)
        assert daily[("true", k, "gross")].to_numpy() == pytest.approx(g.reshape(-1, 4).sum(1)) and daily[("true", k, "net")].to_numpy() == pytest.approx((g - c).reshape(-1, 4).sum(1))
        assert stats.loc[("true", k), "sharpe_net"] == pytest.approx(ov.sharpe((g - c).reshape(-1, 4).sum(1))) and stats.loc[("true", k), "mean_gross"] == pytest.approx(g.reshape(-1, 4).sum(1).mean())
        assert stats.loc[("true", k), "sharpe_net"] < stats.loc[("true", k), "sharpe_gross"]
    # the bootstrap of the paired difference by hand
    idx = ov.block_indices([600], ov.BLOCK, 300, ov.SEED)
    x, y = daily[("true", "full", "gross")].to_numpy(), daily[("true", "diag", "gross")].to_numpy()
    sh = lambda v: v[idx].mean(1) / v[idx].std(1) * np.sqrt(252.0)
    row = p.loc[("true full", "true diag", "sharpe_gross")]
    assert (row["lo"], row["hi"]) == pytest.approx(tuple(np.quantile(sh(x) - sh(y), [0.025, 0.975])))


def test_book_table_missing_straddles_statuses_and_default_pairs():
    m, F, b, mu, payoff, cost, day, stack = _book_world(W=400, seed=9)
    Fs = F.copy()
    Fs[0, 1] = Fs[1, 0] = np.sqrt(F[0, 0] * F[1, 1])                # a matrix with correlation 1: singular whenever both roots are in the book
    z = {"har_matrix": mu.copy(), "r3_rob_slot": mu.copy(), "sing": mu.copy()}
    z["har_matrix"][:40] = np.nan                                    # no position on the first ten days
    z["r3_rob_slot"][40:44, 0] = np.nan
    z["sing"][44:48, 1] = np.nan
    pay = payoff.copy()
    pay[48:52, 2] = np.nan                                           # no straddle: the root is out of every book of the window
    cst = cost.copy()
    cst[52, :] = np.nan                                              # no cost: no book
    bb = b.copy()
    bb[56, 3] = np.nan
    mats = {"har_matrix": stack(F), "r3_rob_slot": stack(F), "sing": stack(Fs)}
    stats, paired, status, daily = ob.book_table(z, pay, cst, mats, bb, day, n_boot=50)
    st = status.reindex(columns=["ok", "none", "no_matrix", "singular", "zero"], fill_value=0)
    assert st.loc["har_matrix"].tolist() == [358, 41, 1, 0, 0] and st.loc["r3_rob_slot"].tolist() == [398, 1, 1, 0, 0]
    assert st.loc["sing"].tolist() == [4, 1, 1, 394, 0]              # its only books: the four windows without the second root
    assert list(daily.index) == list(range(11, 100)) and (stats["days"] == 89).all()   # from the first day on which every model has a book (sing: day 11)
    assert stats.loc[("har_matrix", "full"), "windows"] == 354 and stats.loc[("sing", "full"), "windows"] == 4 and stats.loc[("sing", "full"), "roots"] == 3
    assert list(zip(paired["a"], paired["b"]))[::2] == [("har_matrix full", "har_matrix diag"), ("r3_rob_slot full", "r3_rob_slot diag"), ("sing full", "sing diag"),
                                                         ("r3_rob_slot full", "har_matrix full")]
    bk = ob.books(np.where(np.isfinite(pay) & np.isfinite(cst), z["r3_rob_slot"], np.nan), mats["r3_rob_slot"], bb)
    assert np.isnan(bk["full"][48:52, 2]).all() and np.isfinite(bk["full"][48:52, [0, 1, 3]]).all() and np.isnan(bk["full"][40:44, 0]).all()
    assert bk["status"][52] == "none" and bk["status"][56] == "no_matrix"
    g = np.where(bk["status"] == "ok", np.nansum(bk["full"] * pay, 1), 0.0).reshape(-1, 4).sum(1)
    assert daily[("r3_rob_slot", "full", "gross")].to_numpy() == pytest.approx(g[11:])
    every, *_ = ob.book_table(z, pay, cst, mats, bb, day, n_boot=10, common=False)
    assert (every["days"] == 100).all()
    own, pr, _, _ = ob.book_table({"a": mu}, pay, cst, {"a": stack(F)}, bb, day, pairs=[(("a", "diag"), ("a", "full"))], n_boot=10)
    assert pr["a"].tolist() == ["a diag", "a diag"] and pr["stat"].tolist() == ["sharpe_gross", "sharpe_net"]
