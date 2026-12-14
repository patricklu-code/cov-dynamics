"""Geometry-regularised autoencoders (GRAE, Duque et al., arXiv 2007.07142) for SPD matrices with
the affine-invariant Riemannian metric (AIRM).

Representation. A chart is fitted on training matrices: M is their Frechet mean (one mean, or one
per slot of the day), and a matrix S is represented by

    x = vech(logm(M^(-1/2) S M^(-1/2)))          (off-diagonals scaled by sqrt(2))

so that ||x|| is the AIRM norm of Log_M(S) and ||x|| = d(M, S). The decoder outputs a vector of the
same kind, mapped back with expm and M^(1/2); every output is SPD by construction.

Loss.  mean_i [ rec(x_i, dec(enc(x_i))) + lambda * || enc(x_i)[:k] - e_i ||^2 ]

rec is either the squared Euclidean error in x (tangent space at the mean; this is the
log-Euclidean distance of the whitened matrices, a lower bound of the AIRM distance) or the true
squared AIRM distance between input and reconstruction. e_i is a precomputed embedding of the
training matrices (PHATE on AIRM distances), scaled to AIRM units; k = all latent coordinates, or
the leading ones only (split latent: the others are free).

Everything here is fitted from the rows it is given. Callers pass training rows only.
"""
from __future__ import annotations

import copy
import functools
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from spdcov import airm

__all__ = [
    "Chart", "sym_expm", "sym_logm", "t_vech", "t_unvech", "airm_dist2_t", "airm_dist2_tangent",
    "AESpec", "SPDAutoencoder", "fit_autoencoder", "TangentPCA", "EuclidPCA", "Identity",
    "phate_embedding", "scale_to_distances", "metric_distances", "fold_targets", "fit_fold", "kernel_extend", "knn_decode", "KNNDecoder", "procrustes_fit",
    "dist_corr", "neighbour_scores", "path_stats", "market_features", "lag_autocorr", "linear_r2",
    "ewma_forecast", "har_design", "fold_forecasts",
    "LinearCode", "interleave_pairs", "cross_pca", "reduced_rank", "select_ridge", "frame_matrix", "apply_frame", "span_project",
    "trailing_means", "product_features", "curvature_r2",
]


# ----------------------------------------------------------------------------- chart

@dataclass
class Chart:
    """Whitening by the Frechet mean of the training matrices (one mean, or one per slot of the day)."""
    mean: np.ndarray   # (K, n, n)
    root: np.ndarray   # (K, n, n) M^(1/2)
    iroot: np.ndarray  # (K, n, n) M^(-1/2)
    by_slot: bool

    @classmethod
    def fit(cls, cov: np.ndarray, slot: np.ndarray | None = None, by_slot: bool = False) -> "Chart":
        if by_slot:
            mean = np.stack([airm.frechet_mean(cov[slot == k]) for k in range(int(slot.max()) + 1)])
        else:
            mean = airm.frechet_mean(cov)[None]
        w, q = np.linalg.eigh(mean)
        qt = np.swapaxes(q, -1, -2)
        r = np.sqrt(w)[..., None, :]
        return cls(mean, (q * r) @ qt, (q / r) @ qt, by_slot)

    def _k(self, n: int, slot) -> np.ndarray:
        if not self.by_slot:
            return np.zeros(n, int)
        if slot is None:
            raise ValueError("a chart fitted by slot needs the slot of every matrix")
        return np.asarray(slot, int)

    def whiten(self, cov: np.ndarray, slot=None) -> np.ndarray:
        ir = self.iroot[self._k(len(cov), slot)]
        return airm.sym(ir @ cov @ ir)

    def unwhiten(self, w: np.ndarray, slot=None) -> np.ndarray:
        r = self.root[self._k(len(w), slot)]
        return airm.sym(r @ w @ r)

    def to_x(self, cov: np.ndarray, slot=None) -> np.ndarray:
        return airm.vech(airm.logm(self.whiten(cov, slot)))

    def from_x(self, x: np.ndarray, slot=None) -> np.ndarray:
        return self.unwhiten(airm.expm(airm.unvech(x)), slot)


# ----------------------------------------------------------------------------- torch geometry

@functools.lru_cache(maxsize=None)
def _tri(n: int):
    i, j = np.triu_indices(n)
    return torch.as_tensor(i), torch.as_tensor(j), torch.as_tensor(np.where(i == j, 1.0, math.sqrt(2.0)))


def t_vech(v: torch.Tensor) -> torch.Tensor:
    i, j, s = _tri(v.shape[-1])
    return v[..., i, j] * s.to(v.dtype)


def t_unvech(x: torch.Tensor) -> torch.Tensor:
    n = int((math.sqrt(8 * x.shape[-1] + 1) - 1) / 2)
    i, j, s = _tri(n)
    vals = x / s.to(x.dtype)
    out = x.new_zeros(x.shape[:-1] + (n, n))
    out[..., i, j] = vals
    out[..., j, i] = vals
    return out


class _SymFunction(torch.autograd.Function):
    """f(A) for symmetric A through an eigendecomposition, with the Daleckii-Krein derivative

        d f(A)[H] = Q (L o (Q' H Q)) Q',   L_ij = (f(w_i) - f(w_j)) / (w_i - w_j),  L_ii = f'(w_i).

    Differentiating through torch.linalg.eigh instead divides by w_i - w_j and returns nan or inf
    when eigenvalues repeat (for instance at A = 0, the centre of the chart). Here close pairs use
    f' at the midpoint, so the gradient is finite and correct everywhere.
    """

    @staticmethod
    def forward(ctx, a, kind):
        w, q = torch.linalg.eigh(a)
        f = torch.exp(w) if kind == "exp" else torch.log(w)
        ctx.kind = kind
        ctx.save_for_backward(w, q, f)
        return (q * f[..., None, :]) @ q.mT

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        w, q, f = ctx.saved_tensors
        dw = w[..., :, None] - w[..., None, :]
        mid = 0.5 * (w[..., :, None] + w[..., None, :])
        close = dw.abs() < 1e-5 * (1.0 + mid.abs())
        deriv = torch.exp(mid) if ctx.kind == "exp" else 1.0 / mid
        loewner = torch.where(close, deriv, (f[..., :, None] - f[..., None, :]) / torch.where(close, torch.ones_like(dw), dw))
        gs = 0.5 * (g + g.mT)
        return q @ (loewner * (q.mT @ gs @ q)) @ q.mT, None


def sym_expm(a: torch.Tensor) -> torch.Tensor:
    """Matrix exponential of the symmetric part of a (gradient safe at repeated eigenvalues)."""
    return _SymFunction.apply(0.5 * (a + a.mT), "exp")


def sym_logm(a: torch.Tensor) -> torch.Tensor:
    """Matrix logarithm of the symmetric part of a, which must be positive definite."""
    return _SymFunction.apply(0.5 * (a + a.mT), "log")


def _log2_eig(c: torch.Tensor) -> torch.Tensor:
    # Only eigenvalues are used: their gradient is Q diag(g) Q', with no division by eigenvalue gaps.
    w = torch.linalg.eigvalsh(0.5 * (c + c.mT))
    return (torch.log(w.clamp_min(1e-300)) ** 2).sum(-1)


def airm_dist2_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared AIRM distance sum_i log^2 lambda_i(A^-1 B) between SPD matrices, differentiable in both."""
    l = torch.linalg.cholesky(0.5 * (a + a.mT))
    y = torch.linalg.solve_triangular(l, 0.5 * (b + b.mT), upper=False)
    return _log2_eig(torch.linalg.solve_triangular(l, y.mT, upper=False))  # L^-1 B L^-T


def airm_dist2_tangent(a_ihalf: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Squared AIRM distance between expm(X) and expm(unvech(y)), given a_ihalf = expm(-X / 2).

    By affine invariance this is the distance between the original matrix and its reconstruction.
    """
    return _log2_eig(a_ihalf @ sym_expm(t_unvech(y)) @ a_ihalf)


# ----------------------------------------------------------------------------- model

@dataclass(frozen=True)
class AESpec:
    latent: int = 2
    lam: float = 0.0               # weight of the geometric term
    schedule: str = "const"        # "const", or "relax": lambda_max early, relaxed to 0 (GRAE eq. 4)
    n_reg: int | None = None       # leading latent coordinates tied to the embedding (None = all)
    recon: str = "tangent"         # "tangent" (squared error in x) or "airm" (true squared distance)
    hidden: tuple = (128, 128)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 128
    max_steps: int = 3000
    eval_every: int = 10
    patience: int = 30             # evaluations without improvement before stopping
    val_frac: float = 0.15         # last rows of the training block, used for early stopping
    refit: bool = True             # retrain on all rows for the selected number of steps
    linear_skip: bool = False      # linear paths around encoder and decoder
    pca_init: bool = False         # with linear_skip: start exactly at tangent PCA (or at `init`, see fit_autoencoder)
    dropout: float = 0.0           # after every hidden activation (training only)
    skip_lr_scale: float = 1.0     # learning rate of the linear paths relative to lr (0 = frozen at their start)

    @property
    def k_reg(self) -> int:
        return self.latent if self.n_reg is None else self.n_reg


def _mlp(sizes, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ELU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class SPDAutoencoder(nn.Module):
    """MLP autoencoder on chart coordinates. Input is standardised per coordinate, output is scaled
    by one number, so the loss is computed in AIRM units."""

    def __init__(self, p: int, latent: int, hidden=(128, 128), linear_skip: bool = False, dropout: float = 0.0):
        super().__init__()
        self.enc = _mlp([p, *hidden, latent], dropout)
        self.dec = _mlp([latent, *hidden[::-1], p], dropout)
        self.enc_lin = nn.Linear(p, latent, bias=False) if linear_skip else None
        self.dec_lin = nn.Linear(latent, p, bias=False) if linear_skip else None
        self.register_buffer("in_scale", torch.ones(p))
        self.register_buffer("out_scale", torch.ones(()))

    def encode_t(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(x / self.in_scale)
        return z + self.enc_lin(x) if self.enc_lin is not None else z

    def decode_t(self, z: torch.Tensor) -> torch.Tensor:
        y = self.out_scale * self.dec(z)
        return y + self.dec_lin(z) if self.dec_lin is not None else y

    def encode(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.encode_t(torch.as_tensor(np.asarray(x, float))).numpy()

    def decode(self, z: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.decode_t(torch.as_tensor(np.asarray(z, float))).numpy()


def _lam_at(spec: AESpec, step: int) -> float:
    if spec.schedule == "const":
        return spec.lam
    u = (step - spec.max_steps / 2) * (40.0 / spec.max_steps)  # alpha * N = 0.2 * 200 epochs in the paper
    return spec.lam * (1.0 - 1.0 / (1.0 + math.exp(-u)))


def _train(x_fit, e_fit, x_val, e_val, spec: AESpec, seed: int, steps: int | None, y_fit=None, y_val=None, init=None):
    """One training run. steps = None: early stopping on (x_val, e_val), returns the best state.
    steps = k: exactly k optimiser steps, no validation. y_fit / y_val: reconstruction targets when
    they differ from the inputs (noise2noise). init = (enc (p, d), dec (d, p)[, offset (p,)]): start of the
    linear paths and, when given, the constant of the map (put in the last bias of the decoder). Without the
    offset the network starts at x -> x enc dec, a map through the origin of the chart."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n_fit, p = x_fit.shape
    y_fit = x_fit if y_fit is None else y_fit
    y_val = x_val if y_val is None else y_val
    model = SPDAutoencoder(p, spec.latent, spec.hidden, spec.linear_skip, spec.dropout).double()
    with torch.no_grad():
        model.in_scale.copy_(torch.as_tensor(np.maximum(x_fit.std(0), 1e-8)))
        model.out_scale.fill_(float(np.sqrt((y_fit ** 2).mean())))
        if spec.pca_init:
            if init is None:
                comp = TangentPCA.fit(x_fit, spec.latent).comp  # (latent, p)
                init = (comp.T, comp)
            elif callable(init):
                init = init(x_fit, y_fit)
            model.enc_lin.weight.copy_(torch.as_tensor(np.ascontiguousarray(init[0].T)))
            model.dec_lin.weight.copy_(torch.as_tensor(np.ascontiguousarray(init[1].T)))
            for net in (model.enc, model.dec):
                net[-1].weight.zero_()
                net[-1].bias.zero_()
            if len(init) > 2:  # the constant of the linear map, so that step 0 is that map exactly (linear_start)
                model.dec[-1].bias.copy_(torch.as_tensor(np.asarray(init[2], float)) / model.out_scale)
    skip = [q for m in (model.enc_lin, model.dec_lin) if m is not None for q in m.parameters()]
    rest = [q for m in (model.enc, model.dec) for q in m.parameters()]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": spec.weight_decay}, {"params": skip, "weight_decay": 0.0, "lr": spec.lr * spec.skip_lr_scale}], lr=spec.lr)
    k = spec.k_reg
    use_geo = e_fit is not None and spec.lam > 0

    def tensors(x, e, y):
        xt, yt = torch.as_tensor(x), torch.as_tensor(y)
        at = torch.as_tensor(airm.expm(-0.5 * airm.unvech(y))) if spec.recon == "airm" else None
        et = torch.as_tensor(np.asarray(e, float)[:, :k]) if e is not None else None
        return xt, at, et, yt

    def parts(xb, ab, eb, yb):
        z = model.encode_t(xb)
        y = model.decode_t(z)
        rec = (airm_dist2_tangent(ab, y) if spec.recon == "airm" else ((yb - y) ** 2).sum(-1)).mean()
        geo = ((z[:, :k] - eb) ** 2).sum(-1).mean() if eb is not None else torch.zeros((), dtype=xb.dtype)
        return rec, geo

    xt, at, et, yt = tensors(x_fit, e_fit, y_fit)
    relax = spec.schedule == "relax"
    best = {"score": math.inf, "step": 0, "state": copy.deepcopy(model.state_dict()), "rec": math.nan, "geo": math.nan}

    def validate(step):
        model.eval()
        with torch.no_grad():
            rec, geo = parts(*val)
        model.train()
        score = float(rec) if (relax or not use_geo) else float(rec) + spec.lam * float(geo)
        if relax and step < 0.75 * spec.max_steps:
            return True  # the weight is still moving: do not select yet
        if score < best["score"] - 1e-9:
            best.update(score=score, step=step, state=copy.deepcopy(model.state_dict()), rec=float(rec), geo=float(geo))
        return (step - best["step"]) < spec.patience * spec.eval_every

    model.train()
    if steps is None:
        val = tensors(x_val, e_val, y_val)
        validate(0)
    batch = min(spec.batch, n_fit)
    limit = spec.max_steps if steps is None else steps
    step = 0
    while step < limit:
        perm = torch.randperm(n_fit, generator=gen)
        for s in range(0, n_fit - batch + 1, batch):
            if step >= limit:
                break
            idx = perm[s:s + batch]
            rec, geo = parts(xt[idx], None if at is None else at[idx], None if et is None else et[idx], yt[idx])
            loss = rec + _lam_at(spec, step) * geo if use_geo else rec
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if steps is None and step % spec.eval_every == 0 and not validate(step):
                limit = step
    if steps is None:
        model.load_state_dict(best["state"])
        return model, {"best_step": best["step"], "steps_run": step, "val_rec": best["rec"], "val_geo": best["geo"]}
    return model, {"steps_run": step}


def fit_autoencoder(x: np.ndarray, e: np.ndarray | None, spec: AESpec, seed: int = 0, y: np.ndarray | None = None, init=None):
    """Fit on training rows x (N, p) in time order with embedding targets e (N, >= k_reg) or None.

    The last val_frac of the rows is the validation block for early stopping. With spec.refit the
    network is then retrained from the same initialisation on all rows for the selected number of
    steps. Returns (model, info).

    y (N, p): reconstruction targets when they are not the inputs (noise2noise: x and y are two
    estimates of the same matrix with independent noise; see interleave_pairs). init, with
    spec.pca_init: a function (x_rows, y_rows) -> (enc (p, d), dec (d, p)) giving the start of the
    linear paths instead of tangent PCA; it is called on the rows of each training run, so the
    early-stopping run never sees the validation block.
    """
    x = np.ascontiguousarray(x, float)
    y = None if y is None else np.ascontiguousarray(y, float)
    n = len(x)
    n_val = max(int(round(spec.val_frac * n)), 1)
    cut = n - n_val
    part = lambda v, a, b: None if v is None else v[a:b]
    model, info = _train(x[:cut], part(e, 0, cut), x[cut:], part(e, cut, n), spec, seed, None, part(y, 0, cut), part(y, cut, n), init)
    if spec.refit:
        model, _ = _train(x, e, None, None, spec, seed, info["best_step"], y, None, init)
    model.eval()
    return model, info


# ----------------------------------------------------------------------------- closed-form baselines

@dataclass
class TangentPCA:
    """PCA of the chart coordinates: principal geodesic directions at the Frechet mean, linearised."""
    mu: np.ndarray
    comp: np.ndarray   # (d, p), orthonormal rows
    var: np.ndarray    # (d,) variance along each component

    @classmethod
    def fit(cls, x: np.ndarray, d: int) -> "TangentPCA":
        mu = x.mean(0)
        _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
        return cls(mu, vt[:d].copy(), s[:d] ** 2 / len(x))

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) @ self.comp.T

    def decode(self, z: np.ndarray) -> np.ndarray:
        return self.mu + z @ self.comp


class EuclidPCA(TangentPCA):
    """The same object fitted on vech(S) of the raw matrices (Frobenius geometry). Its reconstructions
    are symmetric but not necessarily positive definite."""


class Identity:
    def encode(self, x):
        return np.asarray(x)

    def decode(self, z):
        return np.asarray(z)


# ----------------------------------------------------------------------------- embedding targets

def phate_embedding(dist: np.ndarray, dims=(2,), knn: int = 5, decay: float = 40.0, seed: int = 0) -> dict[int, np.ndarray]:
    """PHATE coordinates from a precomputed distance matrix, for each embedding dimension in dims.
    The diffusion potential is computed once; metric MDS (SMACOF, deterministic) is rerun per dimension."""
    import phate
    op = phate.PHATE(n_components=dims[0], knn=knn, decay=decay, knn_dist="precomputed_distance", mds_solver="smacof",
                     n_landmark=None, n_jobs=1, random_state=seed, verbose=0)
    out = {}
    for d in dims:
        op.set_params(n_components=d)
        out[d] = np.asarray(op.fit_transform(dist), float)
    return out


def _pdist_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0.0))


def scale_to_distances(e: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre e and multiply by the one number c that makes its pairwise distances fit dist best
    (least squares through the origin). Returns (scaled embedding, c)."""
    e = e - e.mean(0)
    iu = np.triu_indices(len(e), 1)
    l = _pdist_rows(e, e)[iu]
    c = float((dist[iu] * l).sum() / (l * l).sum())
    return e * c, c


def kernel_extend(d_new: np.ndarray, e_ref: np.ndarray, knn: int = 5, decay: float = 40.0) -> np.ndarray:
    """Out-of-sample extension the way PHATE / graphtools do it for new points: the alpha-decay kernel
    from each new point to the reference points (bandwidth = distance to its knn-th nearest reference
    point), row-normalised, applied to the reference embedding. d_new is (new, reference)."""
    eps = np.sort(d_new, axis=1)[:, knn - 1:knn]
    w = np.exp(-(d_new / eps) ** decay)
    w[w < 1e-4] = 0.0
    return (w / w.sum(1, keepdims=True)) @ e_ref


def knn_decode(z: np.ndarray, z_ref: np.ndarray, x_ref: np.ndarray, k: int = 5) -> np.ndarray:
    """Inverse-distance weighted average of the chart coordinates of the k nearest reference codes."""
    d = _pdist_rows(z, z_ref)
    idx = np.argpartition(d, min(k, d.shape[1] - 1), axis=1)[:, :k] if k < d.shape[1] else np.tile(np.arange(d.shape[1]), (len(z), 1))
    w = 1.0 / (np.take_along_axis(d, idx, 1) + 1e-12)
    w /= w.sum(1, keepdims=True)
    return np.einsum("qk,qkp->qp", w, x_ref[idx])


@dataclass
class KNNDecoder:
    """An embedding with a nearest-neighbour decoder; encode is not defined (codes come from kernel_extend)."""
    z_ref: np.ndarray
    x_ref: np.ndarray
    k: int

    def decode(self, z: np.ndarray) -> np.ndarray:
        return knn_decode(z, self.z_ref, self.x_ref, self.k)


def procrustes_fit(src: np.ndarray, dst: np.ndarray):
    """Similarity transform (rotation or reflection, one scale, translation) taking src onto dst in
    least squares. Returns a function applying it."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(a.T @ b)
    r = u @ vt
    c = s.sum() / (a * a).sum()
    return lambda y: c * (y - ms) @ r + md


def metric_distances(w: np.ndarray, raw: np.ndarray, metric: str, by_slot: bool = False, n_jobs: int = 1) -> np.ndarray:
    """Pairwise distances between training matrices under one of three geometries.

    airm       affine-invariant (the same for the raw and the whitened matrices)
    logeuclid  ||logm(S_i) - logm(S_j)||_F of the raw matrices (no whitening: this metric is not
               affine invariant, and the point is to ask what one gets without the AIRM)
    euclid     ||S_i - S_j||_F of the raw matrices
    With a chart by slot the last two use the deseasonalised matrices w instead of the raw ones.
    """
    if metric == "airm":
        d = airm.pairwise_dist(w, n_jobs=n_jobs)
    elif metric == "logeuclid":
        d = airm.log_euclid_dist(w if by_slot else raw)
    elif metric == "euclid":
        v = (w if by_slot else raw).reshape(len(w), -1)
        d = _pdist_rows(v, v)
    else:
        raise ValueError(metric)
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    return d


def fold_targets(cov: np.ndarray, slot: np.ndarray, train: np.ndarray, dims=(), by_slot: bool = False,
                 metric: str = "airm", n_jobs: int = 1, seed: int = 0) -> dict:
    """The chart (Frechet mean), the chart coordinates of the training matrices and the PHATE targets
    (on `metric` distances between training matrices, scaled to AIRM units), from cov[train] only."""
    ct, st = cov[train], slot[train]
    chart = Chart.fit(ct, st, by_slot)
    w = chart.whiten(ct, st)
    targets = {}
    if len(dims):
        d_airm = metric_distances(w, ct, "airm", by_slot, n_jobs)
        d_met = d_airm if metric == "airm" else metric_distances(w, ct, metric, by_slot, n_jobs)
        emb = phate_embedding(d_met, tuple(dims), seed=seed)
        targets = {d: scale_to_distances(emb[d], d_airm)[0] for d in dims}
    return {"chart": chart, "x": airm.vech(airm.logm(w)), "targets": targets}


def fit_fold(cov: np.ndarray, slot: np.ndarray, train: np.ndarray, specs: dict, seed: int = 0, by_slot: bool = False,
             metric: str = "airm", n_jobs: int = 1, prepared: dict | None = None) -> dict:
    """Everything fitted for one fold, from cov[train] only: fold_targets (or `prepared`, its result)
    and one network per entry of specs (name -> AESpec). Rows of `cov` outside `train` are never read."""
    dims = sorted({s.k_reg for s in specs.values() if s.lam > 0})
    out = dict(prepared) if prepared is not None else fold_targets(cov, slot, train, dims, by_slot, metric, n_jobs, seed)
    out["models"], out["info"] = {}, {}
    for name, spec in specs.items():
        out["models"][name], out["info"][name] = fit_autoencoder(out["x"], out["targets"][spec.k_reg] if spec.lam > 0 else None, spec, seed)
    return out


# ----------------------------------------------------------------------------- evaluation helpers

def dist_corr(d_in: np.ndarray, z: np.ndarray) -> dict:
    """Pearson and Spearman correlation of pairwise latent distances with the given distances (square)."""
    from scipy.stats import spearmanr
    iu = np.triu_indices(len(z), 1)
    a, b = d_in[iu], _pdist_rows(z, z)[iu]
    return {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b)[0])}


def _ranks(d: np.ndarray) -> np.ndarray:
    return d.argsort(1).argsort(1) + 1


def neighbour_scores(d_in: np.ndarray, d_lat: np.ndarray, k: int = 10) -> dict:
    """Trustworthiness, continuity and k-nearest-neighbour overlap of query points (rows) against a
    reference set (columns): d_in are the true distances, d_lat the latent ones. 1 is perfect; a
    random latent gives about 0.5, 0.5 and k / m."""
    q, m = d_in.shape
    r_in, r_lat = _ranks(d_in), _ranks(d_lat)
    norm = 2.0 / (q * k * (2 * m - 3 * k + 1))
    trust = 1.0 - norm * np.where((r_lat <= k) & (r_in > k), r_in - k, 0).sum()
    cont = 1.0 - norm * np.where((r_in <= k) & (r_lat > k), r_lat - k, 0).sum()
    overlap = ((r_in <= k) & (r_lat <= k)).sum(1).mean() / k
    return {"trust": float(trust), "cont": float(cont), "knn_overlap": float(overlap)}


def path_stats(decode, z_a: np.ndarray, z_b: np.ndarray, k: int = 32) -> dict:
    """Decode the straight latent segment from z_a to z_b (pairs in rows) at k + 1 points. Returns per
    pair the AIRM length of the decoded path divided by the geodesic distance between its endpoints
    (1 = the decoded segment is a geodesic) and the coefficient of variation of the step lengths
    (0 = constant speed). Works in whitened coordinates; AIRM distances do not depend on the whitening."""
    t = np.linspace(0.0, 1.0, k + 1)[None, :, None]
    z = z_a[:, None, :] * (1 - t) + z_b[:, None, :] * t
    w = airm.expm(airm.unvech(decode(z.reshape(-1, z.shape[-1]))))
    w = w.reshape(len(z_a), k + 1, *w.shape[-2:])
    steps = airm.dist(w[:, :-1], w[:, 1:])
    return {"ratio": steps.sum(1) / airm.dist(w[:, 0], w[:, -1]), "speed_cv": steps.std(1) / steps.mean(1)}


def market_features(cov: np.ndarray) -> dict[str, np.ndarray]:
    """Scalar descriptions of a covariance matrix: level = mean log variance, avg_corr = mean
    off-diagonal correlation, top_share = largest eigenvalue of the correlation matrix / n."""
    n = cov.shape[-1]
    var = np.diagonal(cov, axis1=-2, axis2=-1)
    s = np.sqrt(var)
    corr = cov / (s[..., :, None] * s[..., None, :])
    return {"level": np.log(var).mean(-1), "avg_corr": (corr.sum((-1, -2)) - n) / (n * (n - 1)),
            "top_share": np.linalg.eigvalsh(corr)[..., -1] / n}


def lag_autocorr(z: np.ndarray, lag: int = 1) -> float:
    """Variance-weighted autocorrelation of a vector series: does not depend on the rotation of z."""
    zc = z - z.mean(0)
    if len(zc) <= lag:
        return float("nan")
    return float((zc[lag:] * zc[:-lag]).sum() / (zc * zc).sum())


def linear_r2(z_fit: np.ndarray, y_fit: np.ndarray, z_new: np.ndarray, y_new: np.ndarray) -> float:
    """R^2 on new points of the least-squares regression of y on (1, z) fitted on the fit points."""
    a = np.column_stack([np.ones(len(z_fit)), z_fit])
    beta = np.linalg.lstsq(a, y_fit, rcond=None)[0]
    res = y_new - np.column_stack([np.ones(len(z_new)), z_new]) @ beta
    return float(1.0 - (res ** 2).sum() / ((y_new - y_new.mean(0)) ** 2).sum())


# ----------------------------------------------------------------------------- forecasting through the latent space

def ewma_forecast(v: np.ndarray, alpha: float) -> np.ndarray:
    """out[t] = exponentially weighted average of v[:t] (out[0] is NaN, out[1] = v[0])."""
    out = np.full_like(v, np.nan, dtype=float)
    if len(v) > 1:
        out[1] = v[0]
        for t in range(2, len(v)):
            out[t] = (1 - alpha) * out[t - 1] + alpha * v[t - 1]
    return out


def har_design(z: np.ndarray, lags=(1, 5, 22)) -> np.ndarray:
    """Regressors for z[t] from z[:t]: the mean of the last L rows for each L in lags, side by side.
    Rows with fewer than max(lags) predecessors are NaN."""
    t, d = z.shape
    c = np.concatenate([np.zeros((1, d)), np.cumsum(z, 0)])
    out = np.full((t, d * len(lags)), np.nan)
    for j, l in enumerate(lags):
        out[l:, j * d:(j + 1) * d] = (c[l:t] - c[:t - l]) / l
    out[:max(lags)] = np.nan
    return out


def _ridge(a: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    a1 = np.column_stack([np.ones(len(a)), a])
    pen = lam * len(a) * np.eye(a1.shape[1])
    pen[0, 0] = 0.0
    return np.linalg.solve(a1.T @ a1 + pen, a1.T @ y)


def _qlike(f: np.ndarray, c: np.ndarray) -> float:
    m = np.linalg.solve(f, c)
    return float((np.trace(m, axis1=-1, axis2=-2) - np.linalg.slogdet(m)[1] - f.shape[-1]).mean())


def _level_factor(f: np.ndarray, c: np.ndarray) -> float:
    """The scalar k minimising the mean Stein / QLIKE loss of k * F against C: mean tr(F^-1 C) / n."""
    return float(np.trace(np.linalg.solve(f, c), axis1=-1, axis2=-2).mean() / f.shape[-1])


def fold_forecasts(cov: np.ndarray, slot: np.ndarray, train: np.ndarray, test: np.ndarray, chart: Chart,
                   encoders: dict, alphas=(0.03, 0.06, 0.1, 0.2, 0.3, 0.5, 0.7), ridges=(1e-3, 1e-2, 1e-1, 1.0),
                   val_frac: float = 0.15, per_day: int = 1, transport: tuple = ()) -> tuple[dict, dict]:
    """One-step forecasts on the test indices of a fold, through each encoder (objects with encode /
    decode on chart coordinates, fitted on cov[train] only).

    For every encoder, with z = encode(x), r = x - decode(z):
      <enc>_pers_dec   decode(z[t-1])                    (the denoised last observation)
      <enc>_ewma_dec   decode(EWMA_a(z)[t])
      <enc>_ar_dec     decode(ridge regression of z[t] on the means of the last 1 / 5 / 22 codes)
      <enc>_<m>_res    the same plus EWMA_b of the past residuals r (the part the latent does not carry)
      <enc>_<m>_resb   _res times one number k: averaging logs underestimates the level (Jensen), and
                       k = mean tr(F^-1 C) / n on the validation block is the QLIKE-optimal correction
      <enc>_ewma_tr    (encoders named in `transport`) Exp at S[t-1] of the decoded step
                       Log_{decode(z[t-1])}(decode(zhat[t])) transported to S[t-1]
    An Identity encoder ("full": the chart coordinates themselves) gives _dec and _decb only. The
    baselines are persistence, ewma_euclid (EWMA of the raw matrices) and, with a chart by slot,
    ewma_euclid_ds (EWMA of the deseasonalised matrices, put back with the slot mean of t). a, b,
    the ridge penalty and the EWMA weights are chosen on the validation block (the last val_frac of
    the training indices) by Stein / QLIKE loss of the forecast. F[t] depends on cov[:t] and on
    cov[train] only. Returns ({name: F (T, n, n), NaN off the test indices}, {name: chosen values}).
    """
    hi = int(test.max()) + 1
    c, sl = cov[:hi], slot[:hi]
    n_val = max(int(round(val_frac * len(train))), 1)
    val, fit = train[-n_val:], train[:-n_val]
    x = chart.to_x(c, sl)
    lags = (1, 5, 22) if per_day == 1 else (1, per_day, 5 * per_day)

    def mats(xh, idx):
        return chart.from_x(xh[idx], sl[idx])

    def pick(cands: dict):
        """cands: key -> (T, p) chart-coordinate forecasts. Returns the key with the lowest validation QLIKE."""
        scores = {k: _qlike(mats(v, val), c[val]) for k, v in cands.items()}
        return min(scores, key=scores.get)

    out, meta = {}, {}

    def put(name, f_test, **info):
        f = np.full(cov.shape, np.nan)
        f[test] = f_test
        out[name] = f
        meta[name] = info

    def put_scaled(name, xh, **info):
        k = _level_factor(mats(xh, val), c[val])
        put(name, k * mats(xh, test), **info, level_factor=k)

    put("persistence", c[test - 1])
    ew = {a: ewma_forecast(c.reshape(hi, -1), a).reshape(c.shape) for a in alphas}
    a_e = min(alphas, key=lambda a: _qlike(ew[a][val], c[val]))
    put("ewma_euclid", ew[a_e][test], alpha=a_e)
    del ew
    if chart.by_slot:
        w = chart.whiten(c, sl)
        ew = {a: ewma_forecast(w.reshape(hi, -1), a).reshape(c.shape) for a in alphas}
        a_e = min(alphas, key=lambda a: _qlike(chart.unwhiten(ew[a][val], sl[val]), c[val]))
        put("ewma_euclid_ds", chart.unwhiten(ew[a_e][test], sl[test]), alpha=a_e)
        del ew, w

    for name, enc in encoders.items():
        full = isinstance(enc, Identity)
        z = enc.encode(x)
        r = x - enc.decode(z)
        zh = {"pers": np.concatenate([np.full((1, z.shape[1]), np.nan), z[:-1]])}
        info = {}
        cand = {a: ewma_forecast(z, a) for a in alphas}
        a_z = pick({a: enc.decode(v) for a, v in cand.items()})
        zh["ewma"], info["ewma"] = cand[a_z], {"alpha": a_z}
        h = har_design(z, lags)
        ok = np.isfinite(h).all(1)
        rows_fit, rows_all = fit[ok[fit]], train[ok[train]]
        h1 = np.column_stack([np.ones(hi), np.nan_to_num(h)])
        lam = pick({k: enc.decode(h1 @ _ridge(h[rows_fit], z[rows_fit], k)) for k in ridges})
        zh["ar"] = h1 @ _ridge(h[rows_all], z[rows_all], lam)
        info["ar"] = {"ridge": lam, "lags": lags}
        res = {b: ewma_forecast(r, b) for b in alphas}
        for m, zhat in zh.items():
            xd = np.full_like(x, np.nan)
            good = np.isfinite(zhat).all(1)
            xd[good] = enc.decode(zhat[good])
            put(f"{name}_{m}_dec", mats(xd, test), **info.get(m, {}))
            if full:
                put_scaled(f"{name}_{m}_decb", xd, **info.get(m, {}))
                continue
            b = pick({b: xd + v for b, v in res.items()})
            put(f"{name}_{m}_res", mats(xd + res[b], test), **info.get(m, {}), beta=b)
            put_scaled(f"{name}_{m}_resb", xd + res[b], **info.get(m, {}), beta=b)
            if m == "ewma" and name in transport:
                d_t = mats(xd, test)                                     # decoded forecast
                s_hat = chart.from_x(enc.decode(z[test - 1]), sl[test - 1])  # reconstruction of the last observation
                step = airm.transport(s_hat, c[test - 1], airm.log(s_hat, d_t))
                put(f"{name}_ewma_tr", airm.exp(c[test - 1], step), **info["ewma"])
    return out, meta


# ----------------------------------------------------------------------------- round 2: clean targets (noise2noise)

@dataclass
class LinearCode:
    """A linear code z = (x - mu) enc, xhat = mu_out + z dec (mu_out = mu unless given). Tangent PCA is
    enc = dec' = the components."""
    mu: np.ndarray
    enc: np.ndarray   # (p, d)
    dec: np.ndarray   # (d, p)
    mu_out: np.ndarray | None = None

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) @ self.enc

    def decode(self, z: np.ndarray) -> np.ndarray:
        return (self.mu if self.mu_out is None else self.mu_out) + z @ self.dec

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(x))


def linear_start(code: "LinearCode") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(enc, dec, offset) with code(x) = x enc dec + offset: the `init` of fit_autoencoder / _train that starts
    a network with linear paths exactly at the linear code, constant included.

    The constant matters for early stopping. The chart is centred on all training rows, the early-stopping run
    is fitted on the rows before the validation block. A start through the origin of the chart therefore
    carries the level of the validation block, which the fit rows do not have; the first thing training does
    is to learn the level of the fit rows, the validation error rises by the drift between the two blocks, and
    step 0 is selected whatever else the network could learn (round2/SUMMARY.md, item 1)."""
    return code.enc, code.dec, (code.mu if code.mu_out is None else code.mu_out) - code.mu @ code.enc @ code.dec


def interleave_pairs(xa: np.ndarray, xb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inputs and targets for noise2noise training in both directions, in time order: rows 2i and
    2i + 1 are (A_i -> B_i) and (B_i -> A_i), so the last rows are the last windows."""
    x = np.empty((2 * len(xa), xa.shape[1]))
    y = np.empty_like(x)
    x[0::2], x[1::2] = xa, xb
    y[0::2], y[1::2] = xb, xa
    return x, y


def cross_pca(xa: np.ndarray, xb: np.ndarray, d: int, gain: bool = False) -> LinearCode:
    """Principal directions of the symmetrised cross-covariance of two noisy copies of the same
    signal, C = (Xa' Xb + Xb' Xa) / 2N. If the two noises are independent, C estimates the covariance
    of the signal alone, so its eigenvectors are not pulled toward directions of large noise.

    gain False: projection onto the d leading directions. gain True: each score is also multiplied by
    the Wiener factor (signal variance) / (signal + noise variance) of its direction, the best linear
    estimate of the signal along it.
    """
    mu = 0.5 * (xa.mean(0) + xb.mean(0))
    a, b = xa - mu, xb - mu
    n = len(a)
    c = (a.T @ b + b.T @ a) / (2 * n)
    w, v = np.linalg.eigh(c)
    order = np.argsort(-w)[:d]
    v, w = v[:, order], w[order]
    if not gain:
        return LinearCode(mu, v, v.T.copy())
    total = 0.5 * (((a @ v) ** 2).mean(0) + ((b @ v) ** 2).mean(0))
    g = np.clip(w / total, 0.0, 1.0)
    return LinearCode(mu, v, (v * g).T.copy())


def reduced_rank(x: np.ndarray, y: np.ndarray, d: int | None, ridge: float = 0.0) -> LinearCode:
    """Reduced-rank ridge regression of y on x: the matrix W of rank <= d minimising
    ||Y - X W||^2 + ridge * N * s * ||W||^2 (s = mean variance of a coordinate of x; both centred).
    With W0 the full-rank ridge solution, W = W0 V V' where V holds the d leading eigenvectors of
    W0' (X'X + penalty) W0 (the Gram matrix of the fitted values of the augmented problem). d = None:
    full rank. For noise2noise pass the output of interleave_pairs."""
    mu_x, mu_y = x.mean(0), y.mean(0)
    xc, yc = x - mu_x, y - mu_y
    n, p = xc.shape
    g = xc.T @ xc
    pen = ridge * n * (np.trace(g) / (n * p))
    w0 = np.linalg.solve(g + pen * np.eye(p), xc.T @ yc)
    if d is None or d >= p:
        enc, dec = w0, np.eye(yc.shape[1])
    else:
        m = w0.T @ (g + pen * np.eye(p)) @ w0
        ev, v = np.linalg.eigh(0.5 * (m + m.T))
        v = v[:, np.argsort(-ev)[:d]]
        enc, dec = w0 @ v, v.T.copy()
    return LinearCode(mu_x, enc, dec, mu_y)


def select_ridge(x: np.ndarray, y: np.ndarray, d: int | None, ridges=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), val_frac: float = 0.15) -> tuple[LinearCode, float]:
    """reduced_rank with the penalty chosen on the last val_frac of the rows, then refitted on all rows."""
    n_val = max(int(round(val_frac * len(x))), 1)
    cut = len(x) - n_val
    err = {}
    for r in ridges:
        f = reduced_rank(x[:cut], y[:cut], d, r)
        err[r] = float(((f(x[cut:]) - y[cut:]) ** 2).sum(1).mean())
    best = min(err, key=err.get)
    return reduced_rank(x, y, d, best), best


# ----------------------------------------------------------------------------- round 2: moving the base point

def frame_matrix(m_old: np.ndarray, m_new: np.ndarray, mode: str) -> np.ndarray:
    """The matrix A that takes whitened tangent coordinates u at the new base point M_new,
    u = logm(M_new^(-1/2) S M_new^(-1/2)), to the coordinates A u A' in which a model fitted at M_old
    (in its own whitened coordinates) is used.

    reuse      A = I: the model's coordinates are reused as they are in the new whitened frame. This is
               what refitting only the chart does. It moves each direction R_old U R_old at M_old to
               R_new U R_new at M_new (R = M^(1/2)), an isometry but not the parallel transport.
    ambient    A = R_old^-1 R_new: the tangent vector at M_new, as a symmetric matrix, is treated as the
               same symmetric matrix at M_old (no transport at all; not an isometry).
    transport  A = O', O = R_new^-1 E R_old with E = (M_new M_old^-1)^(1/2): parallel transport along the
               geodesic from M_new back to M_old (an isometry; O is orthogonal and equals I when the
               two means commute).
    """
    n = m_old.shape[-1]
    if mode == "reuse":
        return np.eye(n)
    r_old, ir_old = airm.sqrtm(m_old), airm.invsqrtm(m_old)
    r_new, ir_new = airm.sqrtm(m_new), airm.invsqrtm(m_new)
    if mode == "ambient":
        return ir_old @ r_new
    if mode == "transport":
        e = r_old @ airm.sqrtm(airm.sym(ir_old @ m_new @ ir_old)) @ ir_old
        return (ir_new @ e @ r_old).T
    raise ValueError(mode)


def apply_frame(x: np.ndarray, a: np.ndarray, inverse: bool = False) -> np.ndarray:
    """vech(A unvech(x) A') for rows of x (inverse: with A^-1)."""
    if inverse:
        a = np.linalg.inv(a)
    return airm.vech(airm.sym(a @ airm.unvech(x) @ a.T))


def span_project(x: np.ndarray, comp: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Orthogonal projection (in the metric at the new base point) of the rows of x onto the span of
    the model's directions comp (d, p) carried to the new frame by A^-1. For an isometric frame this
    is apply_frame(model(apply_frame(x, A)), A, inverse=True)."""
    q, _ = np.linalg.qr(apply_frame(comp, a, inverse=True).T)
    return (x @ q) @ q.T


def trailing_means(cov: np.ndarray, day: np.ndarray, n_days: int, min_days: int = 5, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Frechet mean of the matrices of the n_days days before each day (never the day itself or
    later). Returns (means (D, n, n), ok (D,)): ok is False for days with fewer than min_days
    earlier days, whose mean is NaN. every = k: recomputed every k-th day and held in between."""
    days = int(day.max()) + 1
    n = cov.shape[-1]
    out = np.full((days, n, n), np.nan)
    ok = np.zeros(days, bool)
    last = None
    for d in range(days):
        if d < min_days:
            continue
        if last is None or (d - min_days) % every == 0:
            rows = np.flatnonzero((day >= d - n_days) & (day < d))
            last = airm.frechet_mean(cov[rows])
        out[d], ok[d] = last, True
    return out, ok


# ----------------------------------------------------------------------------- round 2: what a linear code misses

def product_features(z: np.ndarray) -> np.ndarray:
    """All products z_i z_j, i <= j, of the columns of z."""
    i, j = np.triu_indices(z.shape[1])
    return z[:, i] * z[:, j]


def curvature_r2(z_fit: np.ndarray, r_fit: np.ndarray, z_new: np.ndarray, r_new: np.ndarray, ridge: float = 1e-3) -> dict:
    """Is the residual r of a linear code a function of products of its scores z (a curved family in
    the tangent space)? Ridge regression of r on (1, z, z_i z_j) fitted on the fit rows; returns the
    share of the residual sum of squares removed on the fit rows and on the new rows, the same for
    the linear terms alone (zero in sample by construction for PCA), and the fitted predictor."""
    def design(z, quad):
        cols = [z] + ([product_features(z)] if quad else [])
        return np.column_stack(cols)
    out = {}
    for name, quad in (("linear", False), ("quadratic", True)):
        a, b = design(z_fit, quad), design(z_new, quad)
        mu, sd = a.mean(0), np.maximum(a.std(0), 1e-12)
        beta = _ridge((a - mu) / sd, r_fit, ridge)
        pred = lambda m, _b=beta, _mu=mu, _sd=sd: np.column_stack([np.ones(len(m)), (m - _mu) / _sd]) @ _b
        out[f"{name}_fit"] = float(1.0 - ((r_fit - pred(a)) ** 2).sum() / (r_fit ** 2).sum())
        out[f"{name}_new"] = float(1.0 - ((r_new - pred(b)) ** 2).sum() / (r_new ** 2).sum())
        if quad:
            out["predict"] = lambda z, _p=pred: _p(design(z, True))
    return out
