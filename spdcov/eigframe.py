"""Idea 2 of round three: a slowly moving frame with a fast univariate model for each variance in that frame.

A frame is an invertible matrix W whose columns are portfolios. In the frame a covariance matrix S has coordinates
Y = W' S W; d = diag(Y) are the realized variances of the n portfolios (honest realized variances of fixed
portfolios) and C = D^-1/2 Y D^-1/2 is their correlation matrix. The forecast is

    F = W^-T  D^^1/2  C^  D^^1/2  W^-1,

with D^ from a univariate HAR model of each portfolio variance (fitted by QLIKE, pooled over the portfolios) and
C^ the correlation matrix, in the frame, of a smooth matrix H (an EWMA, the slow mean, a matrix HAR) or the identity.
Equivalently F is H with its variances along the frame's portfolios replaced by the univariate forecasts.

Frames (after the time of day has been removed by a congruence per slot, `slot_maps`):

    asset    W = I. The classical variance / correlation split (DRD, DCC-like). Equivariant under changes of units
             and permutations only. The non-geometric control.
    eig      eigenvectors of a slow mean. Equivariant under rotations only.
    pencil   generalised eigenvectors of the pencil (slow mean, long-run mean): W = M^-1/2 V with V the eigenvectors
             of M^-1/2 B M^-1/2 (B the slow mean, M the long-run Frechet mean). W' M W = I and W' B W is diagonal:
             the principal portfolios of the slow mean relative to the long-run mean. Under S -> A S A' the frame
             becomes A^-T W, the coordinates Y do not change, and the forecast becomes A F A' (equivariant), when
             the alignment and the means are equivariant ("frt" alignment, Frechet or chart means).
    jd       W = M^-1/2 V with V the orthogonal joint diagonaliser of the persistent second moment of the tangent
             vectors logm(M^-1/2 S_t M^-1/2): the fixed frame in which the persistent deviations from the long-run
             mean are as diagonal as a fixed frame allows. Equivariant like `pencil`.

No forecast of matrix t uses anything but cov[:t] and quantities fitted on the training rows handed in.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy import optimize

from spdcov import airm
from spdcov.airm import expm, logm, sym

__all__ = ["Spec", "Prep", "slot_maps", "joint_diag", "variance_parts", "frame_matrix", "recompose", "fit_fold",
           "forecast_fold", "run_series", "har_lags", "stein", "persistent_moment", "jd_frame"]

MIN_SLOT = 20      # training matrices a slot needs for its own maps and factors
VAL_DAYS = 40      # validation block: the last 40 training days
TINY = 1e-300
TPCA_HL = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)   # half-lives in days offered to each tangent principal direction
TPCA_HL_OLS = (0.5, 2.0, 5.0, 20.0)
MOVING_FRAMES = ("eig", "eigc", "pencil", "lowdin", "hedge")   # frames built from a slow mean (or the long-run mean)


def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


def stein(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Stein loss tr(F^-1 C) - log det(F^-1 C) - n."""
    m = np.linalg.solve(f, c)
    return np.trace(m, axis1=-1, axis2=-2) - np.linalg.slogdet(m)[1] - f.shape[-1]


def har_lags(per_day: int) -> list[int]:
    """Averaging lengths in windows: 1 window, 1 day, 5 days, 22 days (duplicates removed), as the classical HAR."""
    return sorted({1, per_day, 5 * per_day, 22 * per_day})


# ---------------------------------------------------------------------------------------------- time of day

def _slot_rows(slot: np.ndarray, rows: np.ndarray, per_day: int, min_count: int = MIN_SLOT) -> list[np.ndarray]:
    """For each slot the rows used for its centre: its own if there are at least min_count, else those of the
    nearest slot that has (ties: the earlier), else all rows."""
    part = [rows[slot[rows] == k] for k in range(per_day)]
    ok = [k for k in range(per_day) if len(part[k]) >= min(min_count, max(1, len(rows) // per_day))]
    out = []
    for k in range(per_day):
        if k in ok:
            out.append(part[k])
        elif ok:
            out.append(part[min(ok, key=lambda j: (abs(j - k), j))])
        else:
            out.append(rows)
    return out


def _centre(x: np.ndarray, kind: str) -> np.ndarray:
    """Centre over axis 0 of positive values: arith, geo, wins<q> (mean after capping at the q% quantile)."""
    if kind == "arith":
        return x.mean(0)
    if kind == "geo":
        return np.exp(np.log(np.maximum(x, TINY)).mean(0))
    if kind.startswith("wins"):
        return np.minimum(x, np.quantile(x, float(kind[4:]) / 100.0, axis=0)).mean(0)
    raise ValueError(kind)


def _transport_map(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """E = (dst src^-1)^(1/2): the congruence S -> E S E' carries src to dst along the geodesic (parallel
    transport acting on points). src may be a stack."""
    w, q = np.linalg.eigh(src)
    r = (q * np.sqrt(w)[..., None, :]) @ _t(q)
    ir = (q / np.sqrt(w)[..., None, :]) @ _t(q)
    return r @ airm.sqrtm(sym(ir @ dst @ ir)) @ ir


def slot_maps(cov: np.ndarray, slot: np.ndarray, rows: np.ndarray, per_day: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(A, A^-1), each (per_day, n, n): Z = A_k S A_k' removes the time of day estimated on `rows`.

    none     identity
    frt      A_k = (M M_k^-1)^(1/2), M_k the Frechet mean of the slot and M that of all rows (equivariant)
    art      the same with arithmetic means (equivariant; not robust to single extreme windows)
    wins99, geo, arith   A_k = D_k^-1, d_k,i^2 the centre of the variances of asset i in slot k (units only)
    """
    n = cov.shape[-1]
    eye = np.broadcast_to(np.eye(n), (per_day, n, n)).copy()
    if kind == "none" or per_day == 1:
        return eye, eye.copy()
    part = _slot_rows(slot, rows, per_day)
    if kind in ("frt", "art"):
        if kind == "frt":
            m = airm.frechet_mean(cov[rows])
            mk = np.stack([airm.frechet_mean(cov[p]) for p in part])
        else:
            m = cov[rows].mean(0)
            mk = np.stack([cov[p].mean(0) for p in part])
        a = _transport_map(mk, m)
    elif kind in ("arith", "geo") or kind.startswith("wins"):
        diag = np.einsum("tii->ti", cov)
        d2 = np.stack([_centre(diag[p], kind) for p in part])
        a = eye / np.sqrt(d2)[:, :, None]
    else:
        raise ValueError(kind)
    return a, np.linalg.inv(a)


# ---------------------------------------------------------------------------------------------- frames

def joint_diag(mats: np.ndarray, v0: np.ndarray | None = None, tol: float = 1e-9, max_sweeps: int = 200) -> np.ndarray:
    """Orthogonal V maximising sum_k sum_i (V' A_k V)_ii^2 for symmetric A_k (K, n, n): Jacobi rotations
    (Cardoso and Souloumiac 1996). Started from v0 (default: the eigenvectors of sum_k A_k^2, which makes the
    result move with the matrices under a rotation of the coordinates)."""
    a = np.array(mats, float)
    n = a.shape[-1]
    if v0 is None:
        v0 = np.linalg.eigh(np.einsum("kij,kjl->il", a, a))[1][:, ::-1]
    v = np.array(v0, float)
    a = _t(v)[None] @ a @ v[None]
    for _ in range(max_sweeps):
        moved = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                g1 = a[:, p, p] - a[:, q, q]
                g2 = a[:, p, q] + a[:, q, p]
                ton = g1 @ g1 - g2 @ g2
                toff = 2.0 * (g1 @ g2)
                theta = 0.5 * np.arctan2(toff, ton + np.sqrt(ton * ton + toff * toff))
                c, s = np.cos(theta), np.sin(theta)
                if abs(s) > tol:
                    moved = True
                    ap, aq = a[:, :, p].copy(), a[:, :, q].copy()
                    a[:, :, p], a[:, :, q] = c * ap + s * aq, c * aq - s * ap
                    rp, rq = a[:, p, :].copy(), a[:, q, :].copy()
                    a[:, p, :], a[:, q, :] = c * rp + s * rq, c * rq - s * rp
                    vp, vq = v[:, p].copy(), v[:, q].copy()
                    v[:, p], v[:, q] = c * vp + s * vq, c * vq - s * vp
        if not moved:
            break
    return v


def persistent_moment(x: np.ndarray, pairs_a: np.ndarray, pairs_b: np.ndarray) -> np.ndarray:
    """Symmetrised cross second moment of the tangent vectors x (T, n, n) over the pairs (a, b), as a matrix on
    vech coordinates (off-diagonals scaled by sqrt 2). Measurement noise of different windows is independent, so
    it estimates the second moment of what persists from a to b."""
    va, vb = airm.vech(x[pairs_a]), airm.vech(x[pairs_b])
    g = va.T @ vb / len(pairs_a)
    return 0.5 * (g + g.T)


def jd_frame(x: np.ndarray, pairs_a: np.ndarray, pairs_b: np.ndarray, top: int = 30) -> np.ndarray:
    """Orthogonal V (in the coordinates of x) that maximises the diagonal share of the persistent second moment:
    joint diagonalisation of its leading eigen-matrices, weighted by the roots of their eigenvalues. Columns are
    ordered by the persistent second moment of their diagonal coordinate, largest first."""
    g = persistent_moment(x, pairs_a, pairs_b)
    lam, e = np.linalg.eigh(g)
    order = np.argsort(-lam)[:top]
    order = order[lam[order] > 0]
    mats = airm.unvech(e[:, order].T) * np.sqrt(lam[order])[:, None, None]
    v = joint_diag(mats)
    score = (np.einsum("ai,kab,bi->ki", v, mats, v) ** 2).sum(0)
    return v[:, np.argsort(-score)]


def variance_parts(x: np.ndarray, y: np.ndarray, w: np.ndarray, root: np.ndarray, iroot: np.ndarray) -> dict:
    """Split the inner product <x, y> of tangent vectors at a base point B, given in coordinates whitened with the
    symmetric root (x = logm(B^-1/2 S B^-1/2); `root`, `iroot` = B^(1/2), B^(-1/2)), by the frame W:

    level      the common scale, tr(x) tr(y) / n
    variance   the rest of the projection on the n-dimensional subspace of changes of the variances of the frame's
               portfolios at constant correlations, {W^-T (Delta Y + Y Delta) W^-1 : Delta diagonal}, Y = W' B W
    rest       everything else (changes of the correlations between the frame's portfolios)

    With p_i = B^(1/2) w_i and q_i = B^(-1/2) W^-T e_i the subspace is spanned by B_i = p_i q_i' + q_i p_i', with
    <B_i, x> = 2 p_i' x q_i and Gram matrix 2 (I + Y o Y^-1). If the frame diagonalises B the three parts are
    (tr x)^2 / n, the rest of the squared diagonal of x in the frame, and the off-diagonal part. For a direction
    drawn uniformly, level + variance has expected share 2 / (n + 1). Returns arrays over the leading axis."""
    n = x.shape[-1]
    p = root @ w
    q = iroot @ np.linalg.inv(w).T
    bx = 2.0 * np.einsum("ai,...ab,bi->...i", p, x, q)
    by = 2.0 * np.einsum("ai,...ab,bi->...i", p, y, q)
    g = 2.0 * (np.eye(n) + (p.T @ p) * (q.T @ q))
    sub = np.einsum("...i,...i->...", bx, np.linalg.solve(g, by[..., None])[..., 0])
    tot = np.einsum("...ab,...ab->...", x, y)
    lev = np.trace(x, axis1=-1, axis2=-2) * np.trace(y, axis1=-1, axis2=-2) / n
    return {"total": tot, "level": lev, "variance": sub - lev, "rest": tot - sub}


def frame_matrix(kind: str, slow: np.ndarray | None = None, long_ir: np.ndarray | None = None, n: int | None = None) -> np.ndarray:
    """W for the frame `kind` built from the matrix `slow` (a slow mean or the long-run mean).

    asset   the identity
    eig     eigenvectors of `slow` (largest eigenvalue first)
    eigc    eigenvectors of the correlation matrix of `slow`, as portfolios: D^-1/2 V (units removed first)
    pencil  M^-1/2 V, V the eigenvectors of M^-1/2 slow M^-1/2 (`long_ir` = M^-1/2)
    lowdin  slow^-1/2: the symmetric orthogonalisation of the assets, the frame orthonormal for `slow` that is
            closest to the asset frame; the frame coordinates are the matrix whitened by `slow`
    hedge   slow^-1 with columns scaled to unit weight on the own asset: each asset hedged against all the others
            (the residual of its regression on them); the frame variances are idiosyncratic variances
    """
    if kind == "asset":
        return np.eye(n if n is not None else slow.shape[-1])
    if kind == "eig":
        return np.linalg.eigh(slow)[1][:, ::-1]
    if kind == "eigc":
        sd = np.sqrt(np.diag(slow))
        return np.linalg.eigh(sym(slow / np.outer(sd, sd)))[1][:, ::-1] / sd[:, None]
    if kind == "pencil":
        return long_ir @ np.linalg.eigh(sym(long_ir @ slow @ long_ir))[1][:, ::-1]
    if kind == "lowdin":
        return airm.invsqrtm(slow)
    if kind == "hedge":
        p = np.linalg.inv(slow)
        return p / np.diag(p)
    raise ValueError(kind)


def recompose(w_inv: np.ndarray, d_hat: np.ndarray, yh: np.ndarray | None) -> np.ndarray:
    """F = W^-T R Yh R W^-1 with R = diag(sqrt(d_hat / diag(Yh))): the matrix whose frame coordinates have the
    correlations of Yh and the variances d_hat. Yh None: correlations zero. Batched over leading axes."""
    if yh is None:
        core = np.zeros(d_hat.shape + (d_hat.shape[-1],))
        i = np.arange(d_hat.shape[-1])
        core[..., i, i] = d_hat
    else:
        r = np.sqrt(d_hat / np.einsum("...ii->...i", yh))
        core = yh * r[..., :, None] * r[..., None, :]
    return sym(_t(w_inv) @ core @ w_inv)


# ---------------------------------------------------------------------------------------------- specification

@dataclass(frozen=True)
class Spec:
    """One model. Days are converted to windows with the number of windows per day."""
    align: str = "frt"            # time of day by a congruence per slot: frt | art | wins99 | geo | arith | none
    frame: str = "pencil"         # asset | eig | eigc | pencil | lowdin | hedge | jd, or "a+b": the average of the
    #                               forecasts of the models with frame a and frame b (each fitted on its own)
    slow_days: int | None = 20    # days in the slow mean that defines the frame and rest "slow";
    #                               None: all training rows (the long-run mean; pencil is then undefined)
    slow_kind: str = "logw"       # logw: mean of matrix logs in the chart at the long-run Frechet mean; arith
    refit_days: int | None = None  # the frame is refitted every so many days from the days before; None: once
    #                               per fold, from the last slow_days training days
    slotfac: str = "wins99"       # per-portfolio slot factors of the frame variances: wins<q> | arith | geo | none
    level: bool = True            # cross-sectional mean of the normalised variances as extra regressors
    coef: str = "pooled"          # pooled | coord (one set of coefficients per frame coordinate)
    form: str = "lin"             # lin: f = b0 + sum b_j mean_j ; log: f = exp(b0 + sum b_j log mean_j)
    fit: str = "qlike"            # qlike: sum of univariate QLIKE ; stein: the Stein loss of the recomposed matrix
    rest: str = "ewma"            # id | slow | ewma | logewma | rcorr | har | nest | tpca  (where the correlations come from)
    rest_hl: float = 5.0          # half-life in days of the EWMA that supplies the correlations
    rest_shrink: float = 0.0      # weight of the long-run correlations (in the frame) mixed into those of the smooth matrix
    rest_basis: str = "pca"       # rest "tpca": pca | persist  (the directions of the tangent space that get their own gain)
    rest_mode: str = "pick"       # rest "tpca": pick (one half-life per direction) | ols (combination of four)
    scale: str = "static"         # none | static | online
    scale_hl: float = 20.0        # half-life in days of the online scale factor
    clip_q: float | None = None   # targets of the variance regression capped at this quantile of x (fit only)
    jd_lag: str = "window"        # frame "jd": the lag of the cross moment that is diagonalised: window | day
    jd_top: int = 30              # frame "jd": number of leading eigen-matrices of that moment that are diagonalised
    jd_clip: float | None = None  # frame "jd": the chart logs enter that moment with their norm capped at this quantile
    #                               of the norms of the fitting rows (0: every log scaled to norm one); None: as they are
    inner: "Spec | None" = None   # rest "nest": the smooth matrix is itself the forecast of this specification
    history: str = "refit"        # when the frame moves (refit_days): refit = the lagged variances are recomputed in the
    #                               current frame from the realized matrices; carry = each lagged variance is the one
    #                               measured in the frame of its own time (the state is carried over, column by column)

    def with_(self, **kw) -> "Spec":
        return replace(self, **kw)

    def label(self) -> str:
        d = asdict(self)
        return ",".join(f"{k}={getattr(self, k).label() if k == 'inner' else d[k]}" for k in d
                        if getattr(self, k) != getattr(_DEFAULT, k)) or "default"


_DEFAULT = Spec()
_FRAME_KEYS = ("frame", "slow_days", "slow_kind", "refit_days", "slotfac", "level", "form", "history", "jd_lag", "jd_top",
               "jd_clip")


# ---------------------------------------------------------------------------------------------- prepared fold

def _vech2(z: np.ndarray) -> np.ndarray:
    """(…, n(n+1)/2) with off-diagonals doubled: _vech2(z) @ _pairs(w) = diag(w' z w)."""
    n = z.shape[-1]
    i, j = np.triu_indices(n)
    return z[..., i, j] * np.where(i == j, 1.0, 2.0)


def _pairs(w: np.ndarray) -> np.ndarray:
    n = w.shape[0]
    i, j = np.triu_indices(n)
    return w[i] * w[j]


def past_ewma(x: np.ndarray, lam: float) -> np.ndarray:
    """out[t] = sum_{s<t} lam^(t-1-s) x[s] / sum_{s<t} lam^(t-1-s) along axis 0 (out[0] is NaN): the exponentially
    weighted mean of the rows before t."""
    from scipy.signal import lfilter
    num = lfilter([0.0, 1.0], [1.0, -lam], x, axis=0)
    den = lfilter([0.0, 1.0], [1.0, -lam], np.ones(len(x)))
    out = np.full_like(np.asarray(x, float), np.nan)
    out[1:] = num[1:] / den[1:].reshape((-1,) + (1,) * (x.ndim - 1))
    return out


class Prep:
    """Everything that depends on the fitting rows and the alignment only: the aligned series, the long-run mean,
    the chart logs, and caches of the frame panels and of the smooth matrices. Only cov[:end] is ever touched."""

    def __init__(self, cov: np.ndarray, slot: np.ndarray, day: np.ndarray, rows: np.ndarray, align: str, end: int):
        self.end = int(end)
        self.rows = np.asarray(rows)
        if self.rows.max() >= self.end:
            raise ValueError("fitting rows beyond the end")
        self.slot, self.day = np.asarray(slot[: self.end]), np.asarray(day[: self.end])
        self.per_day = int(np.max(slot[self.rows])) + 1
        self.per_day = max(self.per_day, int(self.slot.max()) + 1)
        self.n = cov.shape[-1]
        self.a, self.ainv = slot_maps(cov, slot, self.rows, self.per_day, align)
        self.z = sym(self.a[self.slot] @ cov[: self.end] @ _t(self.a[self.slot]))
        self.zv = _vech2(self.z)
        self.align = align
        self._cache: dict = {}

    # -- lazily computed pieces
    def get(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    @property
    def mean_fr(self) -> np.ndarray:
        """Frechet mean of the aligned training rows (the long-run mean M)."""
        return self.get("mean_fr", lambda: airm.frechet_mean(self.z[self.rows]))

    @property
    def mean_roots(self) -> tuple[np.ndarray, np.ndarray]:
        def build():
            w, q = np.linalg.eigh(self.mean_fr)
            return (q * np.sqrt(w)) @ q.T, (q / np.sqrt(w)) @ q.T
        return self.get("mean_roots", build)

    @property
    def logs(self) -> np.ndarray:
        """L_t = logm(M^-1/2 Z_t M^-1/2): the series in the chart at the long-run mean."""
        return self.get("logs", lambda: logm(sym(self.mean_roots[1] @ self.z @ self.mean_roots[1])))

    def _cum(self, what: str) -> np.ndarray:
        def build():
            x = self.logs if what == "logs" else self.z
            return np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, 0)])
        return self.get(("cum", what), build)

    def day_range(self, d0: int, d1: int) -> tuple[int, int]:
        """Rows [i0, i1) whose day is in [d0, d1)."""
        return int(np.searchsorted(self.day, d0, "left")), int(np.searchsorted(self.day, d1, "left"))

    def slow_mean(self, i0: int, i1: int, kind: str) -> np.ndarray:
        """Mean of the aligned matrices of rows [i0, i1): arithmetic, or the mean of the chart logs mapped back."""
        if kind == "arith":
            c = self._cum("z")
            return (c[i1] - c[i0]) / (i1 - i0)
        if kind == "logw":
            c = self._cum("logs")
            r = self.mean_roots[0]
            return sym(r @ expm((c[i1] - c[i0]) / (i1 - i0)) @ r)
        raise ValueError(kind)

    def ewma(self, hl_days: float) -> np.ndarray:
        """H[t] = lam H[t-1] + (1 - lam) Z[t-1], H[1] = Z[0]; lam = 0.5^(1 / (hl_days * windows per day))."""
        def build():
            lam = 0.5 ** (1.0 / (hl_days * self.per_day))
            h = np.full_like(self.z, np.nan)
            e = self.z[0].copy()
            for t in range(1, self.end):
                if t > 1:
                    e = lam * e + (1.0 - lam) * self.z[t - 1]
                h[t] = e
            return h
        return self.get(("ewma", float(hl_days)), build)

    def log_ewma(self, hl_days: float) -> np.ndarray:
        """H[t] = M^(1/2) expm(weighted mean of the chart logs of rows < t) M^(1/2): the log-Euclidean EWMA in the
        chart at the long-run mean (an approximation of the geodesic EWMA, accurate to about 1% here)."""
        def build():
            lam = 0.5 ** (1.0 / (hl_days * self.per_day))
            r = self.mean_roots[0]
            h = np.full_like(self.z, np.nan)
            h[1:] = sym(r @ expm(past_ewma(self.logs, lam)[1:]) @ r)
            return h
        return self.get(("log_ewma", float(hl_days)), build)

    def tpca(self, basis: str = "pca", mode: str = "pick") -> np.ndarray:
        """A smooth matrix from the tangent principal components: H[t] = M^(1/2) expm(sum_k e_k s^_tk) M^(1/2).

        The chart logs (vech, off-diagonals times sqrt 2, so that the Euclidean norm is the affine-invariant norm
        at M) are centred on the fitting rows and rotated to an orthonormal basis e_k estimated on the fitting rows:
        `pca` the principal directions of their covariance, `persist` the eigenvectors of their symmetrised lag-one
        cross moment (the directions ordered by what persists from one window to the next). Each score is
        forecast on its own from exponentially weighted means of its past (half-lives TPCA_HL days):

            pick   the half-life with the smallest one-step squared error on the fitting rows, or the mean (zero)
                   if that is better: one gain per direction, as a steady-state local-level filter
            ols    a least-squares combination of the exponentially weighted means with four half-lives

        Directions outside the span of the fitting rows are held at the mean. Row t uses rows before t only."""
        def build():
            u = airm.vech(self.logs)
            rows = self.rows
            mu = u[rows].mean(0)
            x = u - mu
            if basis == "pca":
                vt = np.linalg.svd(x[rows], full_matrices=False)[2]
            elif basis == "persist":
                a = rows[np.isin(rows + 1, rows)]
                g = x[a].T @ x[a + 1] / len(a)
                lam, e = np.linalg.eigh(0.5 * (g + g.T))
                vt = e[:, np.argsort(-lam)].T
            else:
                raise ValueError(basis)
            sc = x @ vt.T                                                    # (T, r) scores
            fit = rows[rows >= 1]
            hls = TPCA_HL if mode == "pick" else TPCA_HL_OLS
            past = [past_ewma(sc, 0.5 ** (1.0 / (h * self.per_day))) for h in hls]
            for q in past:
                q[0] = 0.0
            if mode == "pick":
                sse = np.stack([(sc[fit] ** 2).sum(0)] + [((sc[fit] - q[fit]) ** 2).sum(0) for q in past])   # first: the mean
                best = sse.argmin(0)
                hat = np.zeros_like(sc)
                for j, q in enumerate(past):
                    hat[:, best == j + 1] = q[:, best == j + 1]
                self._cache[("tpca_info", basis, mode)] = {"half_life": [None if b == 0 else hls[b - 1] for b in best.tolist()]}
            elif mode == "ols":
                P = np.stack(past, -1)                                       # (T, r, J)
                G = np.einsum("tkj,tkl->kjl", P[fit], P[fit])
                G += 1e-8 * np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(len(hls)) + 1e-300 * np.eye(len(hls))
                beta = np.linalg.solve(G, np.einsum("tkj,tk->kj", P[fit], sc[fit])[..., None])[..., 0]
                hat = np.einsum("tkj,kj->tk", P, beta)
                self._cache[("tpca_info", basis, mode)] = {"beta_mean_leading": beta[:10].tolist()}
            else:
                raise ValueError(mode)
            r = self.mean_roots[0]
            h = np.full_like(self.z, np.nan)
            h[1:] = sym(r @ expm(airm.unvech(mu + hat[1:] @ vt)) @ r)
            return h
        return self.get(("tpca", basis, mode), build)

    def har_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """The classical matrix HAR on the aligned series (pooled non-negative scalars minimising the Stein loss
        on the fitting rows; regressors: the training mean and the averages over `har_lags`)."""
        def build():
            from spdcov import base_models as bm
            lags = har_lags(self.per_day)
            x = bm.har_features(self.z, lags)
            tr = self.rows[self.rows >= lags[-1]]
            mean = self.z[self.rows].mean(0)
            sd = np.sqrt(np.diag(mean))
            wgt = 1.0 / np.outer(sd, sd)
            z_tr = np.concatenate([np.broadcast_to(mean, (1, len(tr)) + mean.shape), x[:, tr]]) * wgt
            nn, _ = bm._har_ls(z_tr, self.z[tr] * wgt)
            beta = bm._har_qlike(z_tr, self.z[tr] * wgt, nn)
            h = np.full_like(self.z, np.nan)
            t = np.arange(lags[-1], self.end)
            h[t] = beta[0] * mean + np.einsum("k,ktij->tij", beta[1:], x[:, t])
            return h, beta
        return self.get("har_matrix", build)


# ---------------------------------------------------------------------------------------------- segments and frames

def _segments(prep: Prep, spec: Spec) -> list[dict]:
    """The frames in use: a list of {a, b, w, slow} meaning rows [a, b) are forecast in the frame w (slow: the
    slow mean behind it, or None). One segment per fold (refit_days None), else one per refit_days days."""
    n, K = prep.n, prep.per_day
    last_fit_day = int(prep.day[prep.rows].max())
    moving = spec.frame in MOVING_FRAMES and spec.slow_days is not None
    need_slow = moving or spec.rest == "slow"

    def slow_for(d_end: int):
        """Slow mean over the slow_days days before day d_end (None if fewer than min(slow_days, 5) days exist)."""
        if spec.slow_days is None:
            return None
        i0, i1 = prep.day_range(d_end - spec.slow_days, d_end)
        if i1 - i0 < min(spec.slow_days, 5) * K:
            return None
        return prep.slow_mean(i0, i1, spec.slow_kind)

    def frame_from(slow):
        if spec.frame == "asset":
            return np.eye(n)
        if spec.frame == "jd":
            return prep.get(("jd", spec.jd_lag, spec.jd_top, spec.jd_clip), lambda: _jd_static(prep, spec))
        if spec.frame == "pencil":
            if slow is None:
                raise ValueError("the pencil frame needs slow_days")
            return frame_matrix("pencil", slow, prep.mean_roots[1])
        if spec.frame in MOVING_FRAMES:
            return frame_matrix(spec.frame, prep.mean_fr if slow is None else slow)
        raise ValueError(spec.frame)

    if spec.refit_days is None:
        slow = slow_for(last_fit_day + 1) if need_slow else None
        if spec.slow_days is None and spec.rest == "slow":
            slow = prep.mean_fr
        if need_slow and slow is None:
            raise ValueError("not enough training days for the slow mean")
        return [{"a": 0, "b": prep.end, "w": frame_from(slow), "slow": slow}]
    out = []
    last_day = int(prep.day[prep.end - 1])
    for d0 in range(0, last_day + 1, spec.refit_days):
        a, b = prep.day_range(d0, d0 + spec.refit_days)
        if b <= a:
            continue
        slow = slow_for(d0) if need_slow else None
        if spec.slow_days is None and spec.rest == "slow":
            slow = prep.mean_fr
        if need_slow and slow is None:
            continue                                  # no frame yet: these rows get no forecast
        out.append({"a": a, "b": b, "w": frame_from(slow), "slow": slow})
    return out


def _jd_static(prep: Prep, spec: Spec) -> np.ndarray:
    """The joint-diagonaliser frame from the fitting rows: pairs are windows jd_lag apart (both fitting rows;
    jd_lag "window": consecutive windows, "day": the same window one day later)."""
    rows = prep.rows
    lag = 1 if spec.jd_lag == "window" else prep.per_day
    a = rows[np.isin(rows + lag, rows)]
    x = prep.logs
    if spec.jd_clip is not None:                      # the norm is the affine-invariant length: equivariance is kept
        nrm = np.maximum(np.sqrt(np.einsum("tij,tij->t", x, x)), TINY)
        cap = np.quantile(nrm[rows], spec.jd_clip) if spec.jd_clip > 0 else 1.0
        x = x * (np.minimum(1.0, cap / nrm) if spec.jd_clip > 0 else 1.0 / nrm)[:, None, None]
    v = jd_frame(x, a, a + lag, top=spec.jd_top)
    return prep.mean_roots[1] @ v


def _lag_means(x: np.ndarray, lags: list[int], a: int, b: int) -> np.ndarray:
    """(len(lags), b - a, n): mean of x[t - lag : t] for t in [a, b); NaN where t < lag."""
    c = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x[:b], 0)])
    t = np.arange(a, b)
    out = np.full((len(lags), b - a) + x.shape[1:], np.nan)
    for j, lag in enumerate(lags):
        ok = t >= lag
        out[j, ok] = (c[t[ok]] - c[t[ok] - lag]) / lag
    return out


def _panel(prep: Prep, spec: Spec) -> dict:
    """Frame variances, their slot factors and the HAR regressors for every row, each row in the frame of its
    segment. Cached on the fields of the specification that the frame and the regressors depend on."""
    key = ("panel",) + tuple(getattr(spec, k) for k in _FRAME_KEYS)

    def build():
        n, K, T = prep.n, prep.per_day, prep.end
        lags = har_lags(K)
        J = 1 + len(lags) * (2 if spec.level else 1)
        segs = _segments(prep, spec)
        phi = np.full((T, n, J), np.nan)
        x_all = np.full((T, n), np.nan)
        s_all = np.full((T, n), np.nan)
        yz = np.full((T, n, n), np.nan)
        seg_id = np.full(T, -1)
        part = _slot_rows(prep.slot, prep.rows, K)
        carried = None
        if spec.history == "carry" and len(segs) > 1:
            carried = np.full((T, n), np.nan)
            for sg in segs:
                carried[sg["a"]:sg["b"]] = prep.zv[sg["a"]:sg["b"]] @ _pairs(sg["w"])
            first = segs[0]["a"]                                              # rows before the first frame: in the first frame
            carried[:first] = prep.zv[:first] @ _pairs(segs[0]["w"])
        elif spec.history not in ("refit", "carry"):
            raise ValueError(spec.history)
        for k, sg in enumerate(segs):
            a, b, w = sg["a"], sg["b"], sg["w"]
            sg["w_inv"] = np.linalg.inv(w)
            d = prep.zv @ _pairs(w) if carried is None else carried           # (T, n) variances of the frame's portfolios
            if spec.slotfac == "none":                                        # one normaliser per portfolio, no slot pattern
                s = np.ones((K, n)) * _centre(d[prep.rows], "wins99")
            else:
                s = np.stack([_centre(d[p], spec.slotfac) for p in part])   # (K, n)
            x = d / s[prep.slot]
            f = _lag_means(x, lags, a, b)                                     # (L, b - a, n)
            own = np.moveaxis(f, 0, -1)                                       # (b - a, n, L)
            cols = [np.ones((b - a, n, 1)), own]
            if spec.level:
                cols.append(np.broadcast_to(own.mean(1, keepdims=True), own.shape))
            phi[a:b] = np.concatenate(cols, -1)
            x_all[a:b] = x[a:b]
            s_all[a:b] = s[prep.slot[a:b]]
            yz[a:b] = sym(w.T @ prep.z[a:b] @ w)
            seg_id[a:b] = k
        valid = np.isfinite(phi).all((1, 2)) & (seg_id >= 0)
        if spec.form == "log":
            phi = phi.copy()
            phi[..., 1:] = np.log(np.maximum(phi[..., 1:], TINY))
        return {"segs": segs, "phi": phi, "x": x_all, "s": s_all, "yz": yz, "seg": seg_id, "valid": valid, "J": J}
    return prep.get(key, build)


def _rest(prep: Prep, spec: Spec, pan: dict) -> dict:
    """The smooth matrix H in frame coordinates for every valid row: yh = W' H W (None for rest "id"), and
    kmat = C^-1 o Y with C the correlation matrix of yh and Y the realized matrix in the frame, so that the Stein
    loss of the recomposed forecast is r' kmat r - 2 sum log r + const, r = d_hat^(-1/2)."""
    key = ("rest", spec.rest, spec.rest_hl if spec.rest in ("ewma", "logewma", "rcorr") else None,
           spec.inner if spec.rest == "nest" else None,
           (spec.rest_basis, spec.rest_mode) if spec.rest == "tpca" else None, spec.rest_shrink) + tuple(getattr(spec, k) for k in _FRAME_KEYS)

    def build():
        n, T = prep.n, prep.end
        valid = pan["valid"].copy()
        if spec.rest == "id":
            kmat = np.zeros((T, n, n))
            i = np.arange(n)
            kmat[:, i, i] = np.einsum("tii->ti", pan["yz"])
            return {"yh": None, "kmat": kmat, "const": -np.linalg.slogdet(np.where(np.isfinite(pan["yz"]), pan["yz"], np.eye(n)))[1] - n,
                    "valid": valid}
        if spec.rest == "ewma":
            h = prep.ewma(spec.rest_hl)
        elif spec.rest == "logewma":
            h = prep.log_ewma(spec.rest_hl)
        elif spec.rest == "har":
            h = prep.har_matrix()[0]
        elif spec.rest == "tpca":
            h = prep.tpca(spec.rest_basis, spec.rest_mode)
        elif spec.rest == "nest":
            h = _inner_forecast(prep, spec.inner)
        elif spec.rest in ("slow", "rcorr"):
            h = None
        else:
            raise ValueError(spec.rest)
        yh = np.full((T, n, n), np.nan)
        for sg in pan["segs"]:
            a, b, w = sg["a"], sg["b"], sg["w"]
            if spec.rest == "slow":
                yh[a:b] = sym(w.T @ sg["slow"] @ w)
            elif spec.rest == "rcorr":                 # EWMA of the realized correlation matrices of the frame's portfolios
                y = sym(w.T @ prep.z[:b] @ w)
                sd = np.sqrt(np.einsum("tii->ti", y))
                lam = 0.5 ** (1.0 / (spec.rest_hl * prep.per_day))
                yh[a:b] = past_ewma(y / (sd[:, :, None] * sd[:, None, :]), lam)[a:b]
            else:
                yh[a:b] = sym(w.T @ h[a:b] @ w)
            if spec.rest_shrink > 0.0:                 # correlations shrunk towards those of the long-run mean in the frame
                tgt = _corr(sym(w.T @ prep.mean_fr @ w))
                yh[a:b] = (1.0 - spec.rest_shrink) * _corr(yh[a:b]) + spec.rest_shrink * tgt
        valid &= np.isfinite(yh).all((1, 2))
        safe = np.where(valid[:, None, None], yh, np.eye(n))
        sd = np.sqrt(np.einsum("tii->ti", safe))
        c = safe / (sd[:, :, None] * sd[:, None, :])
        yzs = np.where(valid[:, None, None], pan["yz"], np.eye(n))
        kmat = np.linalg.inv(c) * yzs
        const = np.linalg.slogdet(c)[1] - np.linalg.slogdet(yzs)[1] - n
        return {"yh": yh, "kmat": kmat, "const": const, "valid": valid}
    return prep.get(key, build)


def _corr(y: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.einsum("...ii->...i", y))
    return y / (sd[..., :, None] * sd[..., None, :])


def _inner_forecast(prep: Prep, inner: Spec) -> np.ndarray:
    """Forecasts of the inner specification for every row, in aligned coordinates (NaN where it has none). Its
    coefficients are fitted on the fitting rows of `prep`; the forecast of row t uses rows before t only."""
    if inner is None:
        raise ValueError("rest 'nest' needs an inner specification")

    def build():
        par = fit_fold(prep, inner)
        return predict_fold(prep, inner, par, np.arange(prep.end), aligned=True)
    return prep.get(("inner", inner), build)


# ---------------------------------------------------------------------------------------------- the variance model

def _f_of(phi: np.ndarray, b: np.ndarray, form: str) -> np.ndarray:
    """Normalised variance forecasts (…, n) from regressors (…, n, J) and coefficients (J,) or (n, J)."""
    lin = np.einsum("...ij,ij->...i", phi, b) if b.ndim == 2 else phi @ b
    return np.exp(lin) if form == "log" else lin


def _start(J: int, form: str, level: bool) -> np.ndarray:
    L = (J - 1) // (2 if level else 1)
    if form == "log":
        b = np.zeros(J)
        b[1:1 + L] = 1.0 / L
        return b
    b = np.zeros(J)
    b[0] = 0.05
    b[1:1 + L] = (0.95 if not level else 0.6) / L
    if level:
        b[1 + L:] = 0.35 / L
    return b


def _fit_qlike(phi: np.ndarray, x: np.ndarray, form: str, level: bool) -> np.ndarray:
    """Coefficients minimising mean(x / f + log f) over all rows and coordinates given (phi (N, J), x (N,)).
    Linear form: coefficients >= 0. Log form: free."""
    N, J = phi.shape
    b0 = _start(J, form, level)

    def fun(b):
        if form == "log":
            lf = phi @ b
            r = x * np.exp(-np.clip(lf, -700, 700))
            return float((r + lf).mean()), phi.T @ (1.0 - r) / N
        f = phi @ b
        if f.min() <= 0:
            return 1e12, np.zeros(J)
        r = x / f
        return float((r + np.log(f)).mean()), phi.T @ ((1.0 - r) / f) / N

    bounds = None if form == "log" else [(0.0, None)] * J
    res = optimize.minimize(fun, b0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    if not np.isfinite(res.x).all() or not res.fun <= fun(b0)[0]:
        return b0
    return res.x


def _fit_stein(phi: np.ndarray, s: np.ndarray, kmat: np.ndarray, b0: np.ndarray, form: str) -> np.ndarray:
    """Coefficients minimising the mean Stein loss of the recomposed forecast: mean_t [r' K r - 2 sum log r],
    r_ti = (s_ti f_ti)^(-1/2); phi (N, n, J), s (N, n), kmat (N, n, n). b0 (J,) pooled or (n, J) per coordinate."""
    N, n, J = phi.shape
    shape = b0.shape

    def fun(bf):
        b = bf.reshape(shape)
        f = _f_of(phi, b, form)
        if not np.isfinite(f).all() or f.min() <= 0:
            return 1e12, np.zeros(bf.size)
        r = 1.0 / np.sqrt(s * f)
        kr = np.einsum("tij,tj->ti", kmat, r)
        loss = float(((r * kr).sum(1) - 2.0 * np.log(r).sum(1)).mean())
        gf = -(r * kr - 1.0) / f                                    # d loss_t / d f_ti
        if form == "log":
            gf = gf * f
        g = np.einsum("ti,tij->ij", gf, phi) / N if b.ndim == 2 else np.einsum("ti,tij->j", gf, phi) / N
        return loss, g.ravel()

    bounds = None if form == "log" else [(0.0, None)] * b0.size
    f0 = fun(b0.ravel())[0]
    res = optimize.minimize(fun, b0.ravel(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    if not np.isfinite(res.x).all() or not res.fun <= f0:
        return b0
    return res.x.reshape(shape)


def _online_kappa(rho: np.ndarray, rows: np.ndarray, idx: np.ndarray, half_life: float) -> np.ndarray:
    """kappa for the targets idx (all after rows[-1]): exponentially weighted mean of rho over `rows` and over
    every window after them and before the target (half-life in windows). Windows with rho NaN are skipped."""
    lam = 0.5 ** (1.0 / half_life)
    first, last = int(rows[-1]) + 1, int(np.max(idx))
    wts = lam ** np.arange(len(rows))[::-1]
    num, den = float((wts * rho[rows]).sum()), float(wts.sum())
    m = np.empty(last + 1)
    for t in range(first, last + 1):
        m[t] = num / den
        if np.isfinite(rho[t]):
            num, den = lam * num + rho[t], lam * den + 1.0
    return m[idx]


def fit_fold(prep: Prep, spec: Spec) -> dict:
    """Fit the variance model (and the scale factor) on the fitting rows of `prep`."""
    pan = _panel(prep, spec)
    rst = _rest(prep, spec, pan)
    rows = prep.rows[rst["valid"][prep.rows]]
    if len(rows) < 50:
        raise ValueError("too few usable training rows")
    phi, x, s = pan["phi"][rows], pan["x"][rows], pan["s"][rows]
    n, J = prep.n, pan["J"]
    xt = x
    if spec.clip_q is not None:
        xt = np.minimum(x, np.quantile(x, spec.clip_q))
    if spec.coef == "pooled":
        b = _fit_qlike(phi.reshape(-1, J), xt.reshape(-1), spec.form, spec.level)
    elif spec.coef == "coord":
        b = np.stack([_fit_qlike(phi[:, i], xt[:, i], spec.form, spec.level) for i in range(n)])
    else:
        raise ValueError(spec.coef)
    b_q = b
    if spec.fit == "stein":
        b = _fit_stein(phi, s, rst["kmat"][rows], b, spec.form)
    elif spec.fit != "qlike":
        raise ValueError(spec.fit)
    f = np.maximum(_f_of(phi, b, spec.form), TINY)
    r = 1.0 / np.sqrt(s * f)
    rho = np.einsum("ti,tij,tj->t", r, rst["kmat"][rows], r) / n
    loss = rho * n - 2.0 * np.log(r).sum(1) + rst["const"][rows]
    return {"b": b, "b_qlike": b_q, "kappa": float(rho.mean()), "rows": rows, "train_stein": float(loss.mean()),
            "train_rho": float(rho.mean()), "n_rows": int(len(rows)), "n_frames": len(pan["segs"])}


def predict_fold(prep: Prep, spec: Spec, par: dict, idx: np.ndarray, aligned: bool = False) -> np.ndarray:
    """Forecasts for the rows idx (NaN where a row has no frame or too little history)."""
    idx = np.asarray(idx)
    pan = _panel(prep, spec)
    rst = _rest(prep, spec, pan)
    n = prep.n
    out = np.full((len(idx), n, n), np.nan)
    ok = rst["valid"][idx]
    f = np.maximum(_f_of(pan["phi"][idx[ok]], par["b"], spec.form), TINY)
    d_hat = pan["s"][idx[ok]] * f
    if spec.scale == "static":
        d_hat = d_hat * par["kappa"]
    elif spec.scale == "online":
        rows = par["rows"]
        t = np.arange(rows[0], int(idx.max()) + 1)
        t = t[rst["valid"][t]]
        ft = np.maximum(_f_of(pan["phi"][t], par["b"], spec.form), TINY)
        r = 1.0 / np.sqrt(pan["s"][t] * ft)
        rho = np.full(int(idx.max()) + 1, np.nan)
        rho[t] = np.einsum("ti,tij,tj->t", r, rst["kmat"][t], r) / n     # uses the realized matrix of row t only
        kap = _online_kappa(rho, rows, idx[ok], spec.scale_hl * prep.per_day)
        d_hat = d_hat * kap[:, None]
    elif spec.scale != "none":
        raise ValueError(spec.scale)
    seg = pan["seg"][idx[ok]]
    res = np.empty((int(ok.sum()), n, n))
    for k in np.unique(seg):
        sel = seg == k
        yh = None if rst["yh"] is None else rst["yh"][idx[ok][sel]]
        res[sel] = recompose(pan["segs"][k]["w_inv"], d_hat[sel], yh)
    if not aligned:
        b = prep.ainv[prep.slot[idx[ok]]]
        res = sym(b @ res @ _t(b))
    out[ok] = res
    return out


# ---------------------------------------------------------------------------------------------- folds

def split_validation(train: np.ndarray, day: np.ndarray, val_days: int = VAL_DAYS) -> tuple[np.ndarray, np.ndarray]:
    d = day[train]
    cut = d.max() + 1 - val_days
    return train[d < cut], train[d >= cut]


def forecast_fold(cov: np.ndarray, slot: np.ndarray, day: np.ndarray, train: np.ndarray, test: np.ndarray, spec: Spec,
                  grid: list[dict] | None = None, val_days: int = VAL_DAYS, cache: dict | None = None) -> tuple[np.ndarray, dict]:
    """Forecasts of one fold. With `grid` (a list of overrides of the specification) the candidate with the
    lowest mean Stein loss on the validation block (the last val_days training days; everything fitted on the days
    before it) is chosen and then refitted on all training rows. Returns (F (len(test), n, n), record).

    cache: a dictionary kept by the caller for this fold (same cov, train, test): the prepared series are stored
    in it so that several specifications share the alignment, the means, the frames and the smooth matrices."""
    train, test = np.asarray(train), np.asarray(test)
    info: dict = {}
    cache = {} if cache is None else cache
    if "+" in spec.frame:                              # the average of the forecasts of several frames
        parts = [forecast_fold(cov, slot, day, train, test, spec.with_(frame=fr), grid, val_days, cache) for fr in spec.frame.split("+")]
        f = sym(np.mean([p[0] for p in parts], 0))
        return f, {"parts": [p[1] for p in parts], "fallback": int(max(p[1]["fallback"] for p in parts)), "spec": asdict(spec)}

    def prep_for(which: str, align: str, rows: np.ndarray, end: int) -> Prep:
        if (which, align) not in cache:
            cache[(which, align)] = Prep(cov, slot, day, rows, align, end)
        return cache[(which, align)]

    if grid:
        fit_rows, val = split_validation(train, day, val_days)
        curve = []
        for g in grid:
            sp = spec.with_(**g)
            pv = prep_for("val", sp.align, fit_rows, int(val.max()) + 1)
            try:
                par = fit_fold(pv, sp)
                fv = predict_fold(pv, sp, par, val)
                ok = np.isfinite(fv).all((1, 2))
                curve.append(float(stein(fv[ok], cov[val[ok]]).mean()) if ok.mean() > 0.9 else np.inf)
            except ValueError:
                curve.append(np.inf)
        best = int(np.argmin(curve))
        spec = spec.with_(**grid[best])
        info.update({"chosen": grid[best], "val_stein": curve})
    prep = prep_for("full", spec.align, train, int(test.max()) + 1)
    par = fit_fold(prep, spec)
    f = predict_fold(prep, spec, par, test)
    bad = ~np.isfinite(f).all((1, 2))
    if bad.any():                                  # no frame or history yet: fall back on the previous matrix
        f[bad] = cov[test[bad] - 1]
    info.update({"b": np.asarray(par["b"]).tolist(), "kappa": par["kappa"], "train_stein": par["train_stein"],
                 "n_rows": par["n_rows"], "n_frames": par["n_frames"], "fallback": int(bad.sum()), "spec": asdict(spec)})
    return f, info


def run_series(cov: np.ndarray, slot: np.ndarray, day: np.ndarray, folds, spec: Spec, grid: list[dict] | None = None,
               val_days: int = VAL_DAYS) -> tuple[np.ndarray, list[dict]]:
    """F (T, n, n), NaN outside the test indices of the folds, and one record per fold."""
    F = np.full(cov.shape, np.nan)
    infos = []
    for fold in folds:
        f, info = forecast_fold(cov, slot, day, fold.train, fold.test, spec, grid, val_days)
        F[fold.test] = f
        infos.append(info)
    return F, infos
