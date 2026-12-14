"""Embeddings of a cloud of SPD matrices from precomputed distances, clustering, and the tests used to
decide whether clusters are real and whether they are regimes.

Everything here works from a distance matrix, so the three geometries (affine-invariant "airm",
"logeuclid", "euclid") go through identical code. Sections:

  transforms    level, unit_det, slot_means, remove_slot, transform, descriptors
  distances     euclid_dist, distance_matrix, cross_distance
  embeddings    diffusion_map (+ Nystrom extension), classical_mds (+ Gower extension), phate_embed,
                kernel_interpolate (out-of-sample for PHATE or any embedding)
  clustering    kmedoids, geo_kmeans (Frechet k-means under the AIRM), hierarchical, spectral, silhouette
  nulls         tangent_gaussian_null (Gaussian or heavy-tailed scale mixture), fit_mixture_tau, wishart_cloud,
                match_wishart_nu, euclid_gaussian_null
  persistence   run_lengths, transition_counts, persistence_stats, shuffle_labels, block_bootstrap_days
  comparison    knn_indices, knn_overlap, trust_cont, procrustes, dist_corr

Facts used (and tested in tests/test_embed.py):
  d_AIRM(A, B)^2 = d_AIRM(A/det(A)^(1/n), B/det(B)^(1/n))^2 + n (level(A) - level(B))^2,  level = log det / n,
  so the overall level is an exactly orthogonal direction of the AIRM and "removing the determinant" removes
  exactly that term. Whitening by a slot mean, S -> M^(-1/2) S M^(-1/2), is an isometry of the AIRM, so it
  changes distances only between matrices of different slots.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from spdcov import airm
from spdcov.rcov import to_corr

GEOMETRIES = ("airm", "logeuclid", "euclid")
TRANSFORMS = ("raw", "deslot", "unitdet", "deslot_unitdet", "corr")   # plus "euclid_native" for Euclidean distances only

# --------------------------------------------------------------------------------------------- transforms


def level(x: np.ndarray) -> np.ndarray:
    """log det / n: the mean log eigenvalue (mean log variance along the principal axes)."""
    return np.linalg.slogdet(x)[1] / x.shape[-1]


def unit_det(x: np.ndarray) -> np.ndarray:
    """S / det(S)^(1/n): the shape of the matrix with the overall level removed."""
    return x / np.exp(level(x))[..., None, None]


def whiten(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Congruence M^(-1/2) S M^(-1/2); m broadcasts against x."""
    ir = airm.invsqrtm(m)
    return airm.sym(ir @ x @ ir)


def frechet_mean_safe(x: np.ndarray) -> np.ndarray:
    """Frechet mean; when the unit-step iteration of spdcov.airm does not converge (a few widely spread
    matrices, as in some null draws), a half-step iteration from the log-Euclidean mean is used instead."""
    try:
        return airm.frechet_mean(x, tol=1e-8, max_iter=500)
    except RuntimeError:
        m = airm.expm(airm.logm(x).mean(0))
        for _ in range(2000):
            g = airm.logm(whiten(x, m)).mean(0)
            r = airm.sqrtm(m)
            m = airm.sym(r @ airm.expm(0.5 * g) @ r)
            if np.sqrt((g * g).sum()) < 1e-8:
                break
        return m


def slot_means(x: np.ndarray, slot: np.ndarray, fit: np.ndarray | None = None) -> np.ndarray:
    """Frechet mean (AIRM) of the matrices of each slot of the day, from the indices `fit` only."""
    idx = np.arange(len(x)) if fit is None else np.asarray(fit)
    return np.stack([airm.frechet_mean(x[idx[slot[idx] == k]]) for k in range(int(slot.max()) + 1)])


def remove_slot(x: np.ndarray, slot: np.ndarray, fit: np.ndarray | None = None, means: np.ndarray | None = None):
    """S -> M_slot^(-1/2) S M_slot^(-1/2). Returns (whitened matrices, slot means)."""
    means = slot_means(x, slot, fit) if means is None else means
    return whiten(x, means[slot]), means


def transform(x: np.ndarray, slot: np.ndarray, kind: str, fit: np.ndarray | None = None) -> np.ndarray:
    """One of TRANSFORMS. `fit` are the indices the slot means are estimated on (default: all)."""
    if kind == "raw":
        return x
    if kind == "corr":
        return to_corr(x)
    if kind == "unitdet":
        return unit_det(x)
    if kind == "deslot":
        return remove_slot(x, slot, fit)[0]
    if kind == "deslot_unitdet":
        return unit_det(remove_slot(x, slot, fit)[0])
    if kind == "euclid_native":
        return euclid_native_removal(x, slot, fit)
    raise ValueError(kind)


def euclid_native_removal(x: np.ndarray, slot: np.ndarray, fit: np.ndarray | None = None) -> np.ndarray:
    """What removing level and time of day means without the SPD geometry: divide each matrix by its mean
    variance (trace / n), then subtract the arithmetic mean of its slot and add back the overall mean. The
    result is symmetric but need not be positive definite; it is only meant for Euclidean distances."""
    n = x.shape[-1]
    t = x / (np.trace(x, axis1=-2, axis2=-1) / n)[..., None, None]
    idx = np.arange(len(x)) if fit is None else np.asarray(fit)
    means = np.stack([t[idx[slot[idx] == k]].mean(0) for k in range(int(slot.max()) + 1)])
    return t - means[slot] + t[idx].mean(0)


def descriptors(x: np.ndarray, roots: list[str], groups: dict[str, list[str]] | None = None) -> dict[str, np.ndarray]:
    """Scalar summaries of each matrix used to colour embeddings and to describe clusters."""
    n = x.shape[-1]
    c = to_corr(x)
    iu = np.triu_indices(n, 1)
    var = np.diagonal(x, axis1=-2, axis2=-1)
    w = np.linalg.eigvalsh(x)
    wc = np.linalg.eigvalsh(c)
    out = {
        "level": level(x),
        "log_trace": np.log(var.sum(-1)),
        "mean_log_var": np.log(var).mean(-1),
        "avg_corr": c[..., iu[0], iu[1]].mean(-1),
        "avg_abs_corr": np.abs(c[..., iu[0], iu[1]]).mean(-1),
        "eig1_share": w[..., -1] / w.sum(-1),
        "eig1_share_corr": wc[..., -1] / n,
        "log_cond": np.log(w[..., -1] / w[..., 0]),
    }
    for i, r in enumerate(roots):
        out[f"logvar_{r}"] = np.log(var[..., i])
    if groups:
        members = {g: [roots.index(r) for r in rs if r in roots] for g, rs in groups.items()}
        members = {g: m for g, m in members.items() if m}
        names = list(members)
        for a, ga in enumerate(names):
            ia = members[ga]
            out[f"logvar_g_{ga}"] = np.log(var[..., ia]).mean(-1)
            if len(ia) > 1:
                sub = c[..., ia, :][..., :, ia]
                ju = np.triu_indices(len(ia), 1)
                out[f"corr_{ga}_{ga}"] = sub[..., ju[0], ju[1]].mean(-1)
            for gb in names[a + 1:]:
                out[f"corr_{ga}_{gb}"] = c[..., ia, :][..., :, members[gb]].mean((-1, -2))
        within = [k for k in out if k.startswith("corr_") and k.split("_")[1] == k.split("_")[2]]
        cross = [k for k in out if k.startswith("corr_") and k.split("_")[1] != k.split("_")[2]]
        if within:
            out["corr_within_groups"] = np.mean([out[k] for k in within], axis=0)
        if cross:
            out["corr_cross_groups"] = np.mean([out[k] for k in cross], axis=0)
    return out


# ---------------------------------------------------------------------------------------------- distances


def euclid_dist(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """Matrix of Frobenius distances between x (N, n, n) and y (M, n, n)."""
    fx = x.reshape(len(x), -1)
    fy = fx if y is None else y.reshape(len(y), -1)
    d2 = (fx ** 2).sum(1)[:, None] + (fy ** 2).sum(1)[None] - 2 * fx @ fy.T
    if y is None:
        np.fill_diagonal(d2, 0.0)
        d2 = 0.5 * (d2 + d2.T)
    return np.sqrt(np.maximum(d2, 0.0))


def distance_matrix(x: np.ndarray, geometry: str, n_jobs: int = 8) -> np.ndarray:
    """Symmetric (N, N) distance matrix with an exactly zero diagonal."""
    if geometry == "airm":
        d = airm.pairwise_dist(x, n_jobs=n_jobs)
        d = 0.5 * (d + d.T)
    elif geometry == "logeuclid":
        d = airm.log_euclid_dist(x)
        d = 0.5 * (d + d.T)
    elif geometry == "euclid":
        d = euclid_dist(x)
    else:
        raise ValueError(geometry)
    np.fill_diagonal(d, 0.0)
    return d


def cross_distance(x: np.ndarray, y: np.ndarray, geometry: str, n_jobs: int = 1) -> np.ndarray:
    """(len(x), len(y)) distances from the points x to the points y."""
    if geometry == "airm":
        return airm.pairwise_dist(x, y, n_jobs=n_jobs)
    if geometry == "logeuclid":
        return airm.log_euclid_dist(x, y)
    if geometry == "euclid":
        return euclid_dist(x, y)
    raise ValueError(geometry)


# --------------------------------------------------------------------------------------------- embeddings


def _knn_radius(d: np.ndarray, knn: int, self_included: bool) -> np.ndarray:
    """Distance to the knn-th nearest neighbour for each row (not counting the point itself)."""
    k = knn if self_included else knn - 1
    return np.maximum(np.partition(d, k, axis=1)[:, k], 1e-300)


def alpha_decay_kernel(d: np.ndarray, knn: int = 10, decay: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """K_ij = (exp(-(d_ij/eps_i)^decay) + exp(-(d_ij/eps_j)^decay)) / 2 with eps_i the distance from i to
    its knn-th neighbour (the adaptive kernel of PHATE; decay = 2 is a locally scaled Gaussian).
    Returns (K, eps)."""
    eps = _knn_radius(d, knn, self_included=True)
    a = np.exp(-(d / eps[:, None]) ** decay)
    return 0.5 * (a + a.T), eps


@dataclass
class DiffusionMap:
    """Diffusion map of N points. coords[:, j] = lambda_j^t psi_j, j = 1..m (the constant psi_0 is dropped)."""
    coords: np.ndarray   # (N, m)
    evals: np.ndarray    # (m,) eigenvalues of the Markov matrix, 1 > lambda_1 >= lambda_2 ...
    psi: np.ndarray      # (N, m) right eigenvectors of the Markov matrix, scaled so that psi_0 = 1
    eps: np.ndarray      # (N,) kernel bandwidths
    q: np.ndarray        # (N,) kernel row sums (density estimate)
    knn: int
    decay: float
    alpha: float
    t: float

    def transition_rows(self, d_new: np.ndarray, self_included: bool = False) -> np.ndarray:
        """Markov transition probabilities from new points to the fitted points, from the distances
        d_new (M, N). self_included: the rows are fitted points themselves (their own zero distance is
        in the row), which reproduces the fitted operator exactly."""
        eps_new = _knn_radius(d_new, self.knn, self_included)
        k = 0.5 * (np.exp(-(d_new / eps_new[:, None]) ** self.decay) + np.exp(-(d_new / self.eps[None]) ** self.decay))
        k = k / (k.sum(1, keepdims=True) ** self.alpha * self.q[None] ** self.alpha)
        return k / k.sum(1, keepdims=True)

    def extend(self, d_new: np.ndarray, self_included: bool = False) -> np.ndarray:
        """Nystrom extension: psi(x) = (1/lambda) sum_y p(x, y) psi(y)."""
        p = self.transition_rows(d_new, self_included)
        return (p @ self.psi) / self.evals[None] * self.evals[None] ** self.t


def diffusion_map(d: np.ndarray, n_components: int = 10, knn: int = 10, decay: float = 2.0, alpha: float = 1.0,
                  t: float = 1.0) -> DiffusionMap:
    """Diffusion map (Coifman and Lafon 2006) from a distance matrix.

    Kernel: alpha-decay with adaptive bandwidth. alpha is the density normalisation K <- K / (q_i q_j)^alpha
    (1: Laplace-Beltrami, the embedding does not depend on the sampling density; 0: graph Laplacian).
    """
    n = len(d)
    k, eps = alpha_decay_kernel(d, knn, decay)
    q = k.sum(1)
    k = k / np.outer(q, q) ** alpha
    deg = k.sum(1)
    s = k / np.sqrt(np.outer(deg, deg))   # symmetric conjugate of the Markov matrix
    s = 0.5 * (s + s.T)
    m = n_components + 1
    if n <= 600 or m >= n - 1:
        w, v = np.linalg.eigh(s)
    else:
        from scipy.sparse.linalg import eigsh
        w, v = eigsh(s, k=m, which="LA", v0=np.sqrt(deg / deg.sum()), tol=1e-10)
    order = np.argsort(-w)[:m]
    w, v = w[order], v[:, order]
    psi = v / v[:, [0]]                    # right eigenvectors of P; psi_0 = 1
    psi, w = psi[:, 1:], w[1:]
    # orthonormal in L2(stationary distribution), sign fixed by the skewness so that reruns agree
    pi = deg / deg.sum()
    psi = psi / np.sqrt((pi[:, None] * psi ** 2).sum(0))
    sgn = np.sign((psi ** 3).sum(0))
    sgn[sgn == 0] = 1.0
    psi = psi * sgn
    return DiffusionMap(psi * w[None] ** t, w, psi, eps, q, knn, decay, alpha, t)


@dataclass
class ClassicalMDS:
    coords: np.ndarray       # (N, m)
    evals: np.ndarray        # (m,) leading eigenvalues of the double-centred matrix
    all_evals: np.ndarray    # every eigenvalue (negative ones show that the metric is not Euclidean)
    vecs: np.ndarray
    col_mean: np.ndarray
    grand_mean: float

    @property
    def explained(self) -> np.ndarray:
        """Share of the positive eigenvalue mass carried by each kept coordinate."""
        return self.evals / self.all_evals[self.all_evals > 0].sum()

    def extend(self, d_new: np.ndarray) -> np.ndarray:
        """Gower's out-of-sample formula from distances d_new (M, N) to the fitted points."""
        d2 = d_new ** 2
        b = -0.5 * (d2 - d2.mean(1, keepdims=True) - self.col_mean[None] + self.grand_mean)
        return b @ self.vecs / np.sqrt(self.evals)[None]


def classical_mds(d: np.ndarray, n_components: int = 3) -> ClassicalMDS:
    """Classical (Torgerson) scaling: principal coordinates of the double-centred squared distances."""
    d2 = d ** 2
    col = d2.mean(0)
    grand = float(d2.mean())
    b = -0.5 * (d2 - col[None] - col[:, None] + grand)
    w, v = np.linalg.eigh(0.5 * (b + b.T))
    order = np.argsort(-w)
    w, v = w[order], v[:, order]
    sgn = np.sign((v[:, :n_components] ** 3).sum(0))
    sgn[sgn == 0] = 1.0
    vk = v[:, :n_components] * sgn
    wk = np.maximum(w[:n_components], 1e-300)
    return ClassicalMDS(vk * np.sqrt(wk)[None], wk, w, vk, col, grand)


def phate_embed(d: np.ndarray, n_components: int = 2, knn: int = 5, decay: float = 40.0, t="auto", seed: int = 0,
                mds_solver: str = "smacof", n_landmark: int | None = None, gamma: float = 1.0):
    """PHATE (Moon et al. 2019) from a precomputed distance matrix. Returns (coords, fitted operator).

    n_landmark None = exact (no landmark compression), which is affordable for a few thousand points.
    """
    import phate
    op = phate.PHATE(n_components=n_components, knn=knn, decay=decay, t=t, gamma=gamma, knn_dist="precomputed_distance",
                     mds_solver=mds_solver, n_landmark=n_landmark, random_state=seed, n_jobs=1, verbose=0)
    y = op.fit_transform(d)
    return np.asarray(y), op


def kernel_interpolate(d_new: np.ndarray, d_fit: np.ndarray, y_fit: np.ndarray, knn: int = 5, decay: float = 40.0,
                       self_included: bool = False) -> np.ndarray:
    """Out-of-sample extension of any embedding y_fit of fitted points by kernel-weighted interpolation:
    y(x) = sum_j p(x, j) y_j with p the row-normalised alpha-decay kernel from the new point to the fitted
    points. This is what PHATE's own `transform` does (it is refused there for precomputed distances).

    d_new (M, N) distances new -> fitted; d_fit (N, N) distances among the fitted points.
    """
    eps_fit = _knn_radius(d_fit, knn, self_included=True)
    eps_new = _knn_radius(d_new, knn, self_included)
    k = 0.5 * (np.exp(-(d_new / eps_new[:, None]) ** decay) + np.exp(-(d_new / eps_fit[None]) ** decay))
    k[k < 1e-4] = 0.0
    return (k / k.sum(1, keepdims=True)) @ y_fit


# --------------------------------------------------------------------------------------------- clustering


def _kpp_init(d: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    med = [int(rng.integers(len(d)))]
    for _ in range(1, k):
        p = d[:, med].min(1) ** 2
        p[med] = 0.0
        med.append(int(rng.choice(len(d), p=p / p.sum())) if p.sum() > 0 else int(rng.integers(len(d))))
    return np.array(med)


def kmedoids(d: np.ndarray, k: int, n_init: int = 8, max_iter: int = 100, seed: int = 0):
    """k-medoids by alternating assignment / medoid update from k-medoids++ starts.
    Returns (labels, medoid indices, cost = sum of distances to the assigned medoid)."""
    rng = np.random.default_rng(seed)
    rows = np.arange(len(d))
    best = None
    for _ in range(n_init):
        med = _kpp_init(d, k, rng)
        for _ in range(max_iter):
            lab = d[:, med].argmin(1)
            new = med.copy()
            for c in range(k):
                idx = np.flatnonzero(lab == c)
                if len(idx):
                    new[c] = idx[d[np.ix_(idx, idx)].sum(0).argmin()]
            if np.array_equal(new, med):
                break
            med = new
        lab = d[:, med].argmin(1)
        cost = float(d[rows, med[lab]].sum())
        if best is None or cost < best[2]:
            best = (lab, med, cost)
    return best


def geo_kmeans(x: np.ndarray, k: int, geometry: str = "airm", n_init: int = 4, max_iter: int = 60, seed: int = 0,
               d: np.ndarray | None = None, tol: float = 1e-8):
    """k-means with the mean of the geometry: Frechet mean under the AIRM, mean of matrix logarithms for
    log-Euclidean, arithmetic mean for Euclidean. Returns (labels, centres (k, n, n), within-cluster sum of
    squared distances). d (optional) is the distance matrix, used only for the k-means++ starts."""
    rng = np.random.default_rng(seed)
    if geometry in ("logeuclid", "euclid"):
        from sklearn.cluster import KMeans
        z = airm.vech(airm.logm(x)) if geometry == "logeuclid" else airm.vech(x)
        km = KMeans(k, n_init=n_init, random_state=int(rng.integers(2 ** 31))).fit(z)
        cen = airm.unvech(km.cluster_centers_)
        return km.labels_, (airm.expm(cen) if geometry == "logeuclid" else cen), float(km.inertia_)
    best = None
    for _ in range(n_init):
        start = _kpp_init(d, k, rng) if d is not None else rng.choice(len(x), k, replace=False)
        cen = x[start].copy()
        lab = None
        for _ in range(max_iter):
            dc = airm.pairwise_dist(cen, x)            # (k, N)
            new = dc.argmin(0)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for c in range(k):
                if (lab == c).any():
                    cen[c] = airm.frechet_mean(x[lab == c], tol=tol)
        dc = airm.pairwise_dist(cen, x)
        lab = dc.argmin(0)
        cost = float((dc.min(0) ** 2).sum())
        if best is None or cost < best[2]:
            best = (lab, cen.copy(), cost)
    return best


def hierarchical(d: np.ndarray, k: int, method: str = "average") -> np.ndarray:
    """Agglomerative clustering on the distance matrix cut at k clusters (labels 0..k-1). method 'ward' runs
    the Lance-Williams recursion on the given distances (exact only for Euclidean ones)."""
    z = hierarchy.linkage(squareform(d, checks=False), method=method)
    return hierarchy.fcluster(z, k, criterion="maxclust") - 1


def spectral(coords: np.ndarray, k: int, seed: int = 0, n_init: int = 10) -> np.ndarray:
    """k-means on the first k - 1 diffusion coordinates."""
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=n_init, random_state=seed).fit(coords[:, :max(k - 1, 1)]).labels_


def silhouette(d: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette width under the given distance matrix (nan with fewer than two clusters)."""
    from sklearn.metrics import silhouette_score
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(silhouette_score(d, labels, metric="precomputed"))


def relabel_by(labels: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Rename clusters 0..k-1 in increasing order of the mean of `key` (e.g. the level)."""
    ids = np.unique(labels)
    order = ids[np.argsort([key[labels == c].mean() for c in ids])]
    out = np.empty_like(labels)
    for new, old in enumerate(order):
        out[labels == old] = new
    return out


def cluster(d: np.ndarray, k: int, method: str = "kmedoids", x: np.ndarray | None = None, geometry: str | None = None,
            coords: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Labels from one of the clustering methods, all driven by the same distance matrix."""
    if method == "kmedoids":
        return kmedoids(d, k, seed=seed)[0]
    if method == "average":
        return hierarchical(d, k, "average")
    if method == "ward":
        return hierarchical(d, k, "ward")
    if method == "kmeans":
        return geo_kmeans(x, k, geometry, seed=seed, d=d)[0]
    if method == "spectral":
        coords = diffusion_map(d, n_components=max(k, 2)).coords if coords is None else coords
        return spectral(coords, k, seed=seed)
    raise ValueError(method)


# -------------------------------------------------------------------------------------------------- nulls


def tangent_gaussian_null(x: np.ndarray, rng: np.random.Generator, size: int | None = None,
                          mean: np.ndarray | None = None, tau: float = 0.0) -> np.ndarray:
    """Matrices with no cluster structure and the same second moments as x in the tangent space at its
    Frechet mean M: S = M^(1/2) expm(W) M^(1/2) with vech(W) Gaussian, mean zero, covariance equal to the
    sample covariance of vech(logm(M^(-1/2) x_i M^(-1/2))). One elongated cloud, unimodal by construction.

    tau > 0 gives a heavy-tailed version: each draw is multiplied by an independent lognormal scale s with
    E[s^2] = 1 (a scale mixture of Gaussians: still one unimodal cloud with the same second moments, but
    with outlying points, as a sample with a few crisis days has). Choose tau with fit_mixture_tau."""
    m = airm.frechet_mean(x) if mean is None else mean
    w = airm.vech(airm.logm(whiten(x, m)))
    w = w - w.mean(0)
    size = len(x) if size is None else size
    z = rng.standard_normal((size, len(w))) @ w / np.sqrt(len(w))   # exact N(0, sample covariance)
    if tau > 0:
        z = z * np.exp(tau * rng.standard_normal(size) - tau ** 2)[:, None]
    r = airm.sqrtm(m)
    return airm.sym(r @ airm.expm(airm.unvech(z)) @ r)


def fit_mixture_tau(x: np.ndarray, mean: np.ndarray | None = None, seed: int = 0, size: int = 20000) -> float:
    """tau for which the scale-mixture null has the same coefficient of variation of the squared distance
    to the Frechet mean as the data (0 if the data are no more dispersed in radius than the Gaussian null)."""
    m = airm.frechet_mean(x) if mean is None else mean
    w = airm.vech(airm.logm(whiten(x, m)))
    w = w - w.mean(0)
    d2 = (w ** 2).sum(1)
    target = d2.std() / d2.mean()
    rng = np.random.default_rng(seed)
    g2 = ((rng.standard_normal((size, len(w))) @ w / np.sqrt(len(w))) ** 2).sum(1)
    e = rng.standard_normal(size)

    def cv(tau):
        v = g2 * np.exp(2 * (tau * e - tau ** 2))
        return v.std() / v.mean()

    if cv(0.0) >= target:
        return 0.0
    lo, hi = 0.0, 1.5
    if cv(hi) < target:
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cv(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def euclid_gaussian_null(x: np.ndarray, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    """Gaussian in the space of symmetric matrices with the mean and covariance of x (the Euclidean
    counterpart of the tangent Gaussian; the draws need not be positive definite)."""
    v = airm.vech(x)
    mu = v.mean(0)
    size = len(x) if size is None else size
    z = rng.standard_normal((size, len(v))) @ (v - mu) / np.sqrt(len(v))
    return airm.unvech(mu + z)


def wishart_mean_level(n: int, nu: float) -> float:
    """E[log det(W / nu)] / n for W ~ Wishart_n(nu, I): the level of the Frechet mean of the Wishart cloud."""
    from scipy.special import digamma
    return float((digamma((nu - np.arange(n)) / 2).sum() + n * np.log(2.0)) / n - np.log(nu))


def wishart_cloud(m: np.ndarray, nu: float, size: int, rng: np.random.Generator, centre: bool = True) -> np.ndarray:
    """M^(1/2) (W / nu) M^(1/2) with W ~ Wishart_n(nu, I), nu > n - 1 real (Bartlett decomposition): the
    sampling distribution of a realized covariance of nu Gaussian returns around a fixed matrix.
    centre=True rescales the cloud so that its Frechet mean (not its arithmetic mean) is M."""
    n = m.shape[-1]
    a = np.tril(rng.standard_normal((size, n, n)), -1)
    i = np.arange(n)
    a[:, i, i] = np.sqrt(rng.chisquare(nu - i, (size, n)))
    w = a @ np.swapaxes(a, -1, -2) / nu
    if centre:
        w = w / np.exp(wishart_mean_level(n, nu))
    r = airm.sqrtm(m)
    return airm.sym(r @ w @ r)


def wishart_dispersion(n: int, nu: float, size: int = 4000, seed: int = 0) -> float:
    """Mean squared AIRM distance of the (centred) Wishart cloud to its Frechet mean; does not depend on M."""
    s = wishart_cloud(np.eye(n), nu, size, np.random.default_rng(seed))
    return float((np.log(np.linalg.eigvalsh(s)) ** 2).sum(-1).mean())


def match_wishart_nu(n: int, dispersion: float, seed: int = 0) -> float:
    """Degrees of freedom nu for which the Wishart cloud has the given mean squared AIRM distance to its
    Frechet mean (bisection on a Monte Carlo estimate with a fixed seed)."""
    lo, hi = n - 1 + 1e-3, 1e5
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if wishart_dispersion(n, mid, seed=seed) > dispersion:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


# -------------------------------------------------------------------------------------------- persistence


def run_lengths(labels: np.ndarray) -> np.ndarray:
    """Lengths of the maximal runs of equal consecutive labels."""
    labels = np.asarray(labels)
    cuts = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    return np.diff(np.concatenate([[0], cuts, [len(labels)]]))


def transition_counts(labels: np.ndarray, k: int, valid: np.ndarray | None = None) -> np.ndarray:
    """Counts of transitions labels[t] -> labels[t+1]; valid (T-1,) bool masks transitions that are not
    real consecutive steps (e.g. joins between bootstrap blocks)."""
    a, b = labels[:-1], labels[1:]
    if valid is not None:
        a, b = a[valid], b[valid]
    c = np.zeros((k, k))
    np.add.at(c, (a, b), 1.0)
    return c


def persistence_stats(labels: np.ndarray, k: int, valid: np.ndarray | None = None) -> dict:
    """Share of steps that stay in the same cluster, the same in excess of independence (sum of squared
    shares), mean run length, and the mutual information of consecutive labels (nats)."""
    c = transition_counts(labels, k, valid)
    p = c / c.sum()
    stay = float(np.trace(p))
    pa, pb = p.sum(1), p.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = float(np.nansum(np.where(p > 0, p * np.log(p / np.outer(pa, pb)), 0.0)))
    return {"stay": stay, "stay_excess": stay - float(pa @ pb), "mean_run": float(run_lengths(labels).mean()),
            "mutual_info": mi}


def row_normalise(c: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / c.sum(1, keepdims=True)


def shuffle_labels(labels: np.ndarray, day: np.ndarray, slot: np.ndarray, how: str, rng: np.random.Generator) -> np.ndarray:
    """Time-shuffled copies of a label sequence.

    'all'          every label permuted (destroys all time structure, including the time-of-day pattern)
    'days'         the order of the days permuted, each day kept intact (keeps the within-day pattern and
                   within-day persistence, destroys persistence across days)
    'within_slot'  for each slot of the day separately, labels permuted across days (keeps how often each
                   cluster occurs at each time of day, destroys persistence within and across days)
    """
    labels = np.asarray(labels)
    if how == "all":
        return rng.permutation(labels)
    per_day = int(slot.max()) + 1
    grid = labels.reshape(-1, per_day)
    if how == "days":
        return grid[rng.permutation(len(grid))].reshape(-1)
    if how == "within_slot":
        out = grid.copy()
        for s in range(per_day):
            out[:, s] = grid[rng.permutation(len(grid)), s]
        return out.reshape(-1)
    raise ValueError(how)


def permutation_persistence(labels: np.ndarray, k: int, day: np.ndarray, slot: np.ndarray, how: str = "all",
                            n_perm: int = 2000, seed: int = 0) -> dict:
    """Permutation test of persistence_stats against a time-shuffled null. One-sided p-values
    (1 + #{null >= observed}) / (n_perm + 1)."""
    rng = np.random.default_rng(seed)
    obs = persistence_stats(labels, k)
    null = {key: np.empty(n_perm) for key in obs}
    for b in range(n_perm):
        st = persistence_stats(shuffle_labels(labels, day, slot, how, rng), k)
        for key in obs:
            null[key][b] = st[key]
    out = {"how": how, "n_perm": n_perm}
    for key in obs:
        out[key] = {"obs": obs[key], "null_mean": float(null[key].mean()), "null_q95": float(np.quantile(null[key], 0.95)),
                    "null_q99": float(np.quantile(null[key], 0.99)), "p": float((1 + (null[key] >= obs[key]).sum()) / (n_perm + 1))}
    return out


def block_bootstrap_days(n_days: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap of day indices: (n_boot, n_days) arrays of days drawn in blocks."""
    nb = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, (n_boot, nb))
    return ((starts[:, :, None] + np.arange(block)[None, None]) % n_days).reshape(n_boot, -1)[:, :n_days]


def bootstrap_regime_stats(labels: np.ndarray, k: int, per_day: int, block_days: int = 20, n_boot: int = 2000,
                           seed: int = 0) -> dict:
    """Block-bootstrap intervals (95%) for the regime shares and the transition matrix. Whole days are
    resampled in blocks of block_days; transitions across the joins between blocks are not counted."""
    rng = np.random.default_rng(seed)
    grid = np.asarray(labels).reshape(-1, per_day)
    n_days = len(grid)
    days = block_bootstrap_days(n_days, block_days, n_boot, rng)
    shares = np.empty((n_boot, k))
    trans = np.empty((n_boot, k, k))
    for b in range(n_boot):
        dd = days[b]
        lab = grid[dd].reshape(-1)
        valid = np.ones(len(lab) - 1, bool)
        valid[per_day - 1::per_day] = (dd[1:] - dd[:-1]) == 1          # last slot of a day -> next real day
        shares[b] = np.bincount(lab, minlength=k) / len(lab)
        trans[b] = row_normalise(transition_counts(lab, k, valid))
    q = lambda a: np.nanquantile(a, [0.025, 0.975], axis=0)
    return {"share": (np.bincount(labels, minlength=k) / len(labels)).tolist(), "share_ci": q(shares).tolist(),
            "transition": row_normalise(transition_counts(labels, k)).tolist(), "transition_ci": q(trans).tolist(),
            "block_days": block_days, "n_boot": n_boot}


# --------------------------------------------------------------------------------------------- comparison


def knn_indices(d: np.ndarray, k: int) -> np.ndarray:
    """(N, k) indices of the k nearest neighbours of each point (the point itself excluded)."""
    dd = d.copy()
    np.fill_diagonal(dd, -np.inf)
    return np.argsort(dd, axis=1, kind="stable")[:, 1:k + 1]


def knn_overlap(d1: np.ndarray, d2: np.ndarray, k: int) -> np.ndarray:
    """Per point: the share of its k nearest neighbours under d1 that are also among the k nearest under d2."""
    a, b = knn_indices(d1, k), knn_indices(d2, k)
    n = len(d1)
    ma = np.zeros((n, n), bool)
    ma[np.arange(n)[:, None], a] = True
    return ma[np.arange(n)[:, None], b].mean(1)


def _rank_matrix(d: np.ndarray) -> np.ndarray:
    """rank[i, j] = position of j in the ordering of the other points by distance from i (1 = nearest)."""
    dd = d.copy()
    np.fill_diagonal(dd, -np.inf)
    order = np.argsort(dd, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(len(d))[:, None], order] = np.arange(len(d))[None]
    return rank


def trust_cont(d_high: np.ndarray, d_low: np.ndarray, k: int) -> tuple[float, float]:
    """Trustworthiness (neighbours in the embedding are neighbours in the original space) and continuity
    (original neighbours stay neighbours in the embedding), Venna and Kaski 2001. Both in [0, 1]."""
    n = len(d_high)
    rh, rl = _rank_matrix(d_high), _rank_matrix(d_low)
    norm = 2.0 / (n * k * (2 * n - 3 * k - 1))
    in_low, in_high = (rl >= 1) & (rl <= k), (rh >= 1) & (rh <= k)
    trust = 1.0 - norm * np.maximum(rh - k, 0)[in_low].sum()
    cont = 1.0 - norm * np.maximum(rl - k, 0)[in_high].sum()
    return float(trust), float(cont)


def coords_dist(y: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix of embedding coordinates."""
    g = y @ y.T
    sq = np.diag(g)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * g, 0.0))
    np.fill_diagonal(d, 0.0)
    return d


def procrustes(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Disparity in [0, 1] (0 = identical up to translation, scale, rotation / reflection) between two
    embeddings of the same points, and b mapped onto a. 1 - disparity is the squared Procrustes correlation."""
    a0 = a - a.mean(0)
    b0 = b - b.mean(0)
    na, nb = np.linalg.norm(a0), np.linalg.norm(b0)
    u, s, vt = np.linalg.svd((b0 / nb).T @ (a0 / na))
    r = u @ vt
    return float(1.0 - s.sum() ** 2), (b0 / nb) @ r * s.sum() * na + a.mean(0)


def procrustes_fit(a: np.ndarray, b: np.ndarray):
    """Similarity map f with f(b) ~ a in least squares (rotation / reflection, scale, translation),
    fitted on paired rows; returns a function to apply to other points given in b's coordinates."""
    ma, mb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((b - mb).T @ (a - ma))
    r = u @ vt
    scale = s.sum() / ((b - mb) ** 2).sum()
    return lambda y: (y - mb) @ r * scale + ma


def dist_corr(d1: np.ndarray, d2: np.ndarray, max_pairs: int = 400_000, seed: int = 0) -> dict:
    """Pearson and Spearman correlation between two distance matrices over the pairs i < j."""
    from scipy.stats import spearmanr
    iu = np.triu_indices(len(d1), 1)
    a, b = d1[iu], d2[iu]
    if len(a) > max_pairs:
        sub = np.random.default_rng(seed).choice(len(a), max_pairs, replace=False)
        a, b = a[sub], b[sub]
    return {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b)[0])}


# --------------------------------------------------------------------- regime labels as predictors (no lookahead)


def regime_forecasts(cov: np.ndarray, day: np.ndarray, slot: np.ndarray, folds, k: int = 3, geometry: str = "airm",
                     on: str = "shape", rolling_days: int = 20, min_cell: int = 10, seed: int = 0, n_jobs: int = 1) -> dict:
    """Walk-forward check of what a regime label says about the next window, beyond the current level.

    For each fold everything is fitted on fold.train only: the slot Frechet means M_slot, the k-medoids
    clustering (on the deslotted unit-determinant matrices when on='shape', on the raw matrices when
    on='raw'), the AR(1) of the level and the cell means. A window t is labelled by its nearest medoid, which
    uses cov[t] and the training fit only. The forecast of cov[t] uses cov[:t] only.

    Decomposition used by every forecast: in deslotted coordinates W_t = M_slot^(-1/2) S_t M_slot^(-1/2),
    level l_t = log det(W_t) / n and shape U_t = W_t / exp(l_t). The level forecast is the same for all
    models, l^_t = a + b l_(t-1) (fitted on training pairs). The models differ in the shape forecast only:
        none      mean shape of all training targets
        regime    mean shape of the training targets whose predecessor has the same label as t-1
        levelbin  the same with k quantile bins of the predecessor's level instead of the regime label
        rolling   mean shape of the windows of the previous `rolling_days` days (no label, just the recent past)
    and F_t = M_slot^(1/2) exp(l^_t) U^_t M_slot^(1/2), every U^ renormalised to determinant one.

    Scalar targets (level, average correlation, step size d_AIRM(S_(t-1), S_t), the same for the shapes) are
    predicted by least squares on [1, l_(t-1), y_(t-1), slot of t] with and without dummies of the label of t-1.

    Returns {'F': {model: (T, n, n)}, 'label': (T,) label of t-1 used for the forecast of t (-1 if none),
             'scalar': {target: {'y', 'base', 'regime'} each (T,)}, 'test': test indices that received forecasts}.
    """
    t_all, n = len(cov), cov.shape[-1]
    per_day = int(slot.max()) + 1
    models = ("none", "regime", "levelbin", "rolling")
    f = {m: np.full_like(cov, np.nan) for m in models}
    label_used = np.full(t_all, -1)
    targets = ("level", "avg_corr", "step", "shape_step")
    scalar = {q: {key: np.full(t_all, np.nan) for key in ("y", "base", "regime")} for q in targets}
    c = to_corr(cov)
    iu = np.triu_indices(n, 1)
    avg_corr = c[:, iu[0], iu[1]].mean(-1)
    step = np.r_[np.nan, airm.dist(cov[:-1], cov[1:])]
    shape_all = unit_det(cov)
    shape_step = np.r_[np.nan, airm.dist(shape_all[:-1], shape_all[1:])]
    done = []
    for fold in folds:
        train, test = np.asarray(fold.train), np.asarray(fold.test)
        test = test[test >= 2]
        means = slot_means(cov, slot, train)
        root = airm.sqrtm(means)
        w = whiten(cov, means[slot])              # row t depends on cov[t] and the training fit only
        lev = level(w)
        u = w / np.exp(lev)[:, None, None]
        z = u if on == "shape" else cov
        d_train = distance_matrix(z[train], geometry, n_jobs=n_jobs)
        lab_train, med, _ = kmedoids(d_train, k, seed=seed)
        centres = z[train[med]]
        lab = np.full(t_all, -1)
        lab[train] = lab_train
        cond = test - 1                            # the window whose label and level are used for target t
        lab[cond] = np.where(lab[cond] >= 0, lab[cond], cross_distance(z[cond], centres, geometry).argmin(1))
        # training pairs (s, s+1) with both ends in the training set
        in_train = np.zeros(t_all, bool)
        in_train[train] = True
        s = train[:-1][in_train[train[:-1] + 1]]
        b1, b0 = np.polyfit(lev[s], lev[s + 1], 1)
        lev_hat = b0 + b1 * lev[cond]
        cuts = np.quantile(lev[s], np.arange(1, k) / k)
        bins = np.searchsorted(cuts, lev, side="right")
        u_none = unit_det(u[s + 1].mean(0))
        u_reg = np.stack([unit_det(u[s + 1][lab[s] == j].mean(0)) if (lab[s] == j).sum() >= min_cell else u_none for j in range(k)])
        u_bin = np.stack([unit_det(u[s + 1][bins[s] == j].mean(0)) if (bins[s] == j).sum() >= min_cell else u_none for j in range(k)])
        m = rolling_days * per_day
        csum = np.concatenate([np.zeros((1, n, n)), np.cumsum(u, axis=0)])   # prefix sums; csum[t] uses u[:t] only
        lo = np.maximum(test - m, 0)
        u_roll = unit_det((csum[test] - csum[lo]) / (test - lo)[:, None, None])
        r = root[slot[test]]
        scale = np.exp(lev_hat)[:, None, None]
        for name, shape in (("none", u_none[None]), ("regime", u_reg[lab[cond]]), ("levelbin", u_bin[bins[cond]]), ("rolling", u_roll)):
            f[name][test] = airm.sym(r @ (scale * shape) @ r)
        label_used[test] = lab[cond]
        # scalar targets: least squares on training targets, with and without the label dummies
        ys = {"level": lev, "avg_corr": avg_corr, "step": step, "shape_step": shape_step}
        tr_t = s + 1
        tr_t = tr_t[tr_t >= 2]
        tr_t = tr_t[in_train[tr_t - 2]]
        slot_d = np.eye(per_day)[slot][:, 1:]
        dummies = np.eye(k)[np.maximum(lab, 0)][:, 1:]
        for q, y in ys.items():
            def design(t, with_label):
                cols = [np.ones(len(t)), lev[t - 1], y[t - 1], slot_d[t]]
                if with_label:
                    cols.append(dummies[t - 1])
                return np.column_stack(cols)
            for key, with_label in (("base", False), ("regime", True)):
                beta = np.linalg.lstsq(design(tr_t, with_label), y[tr_t], rcond=None)[0]
                scalar[q][key][test] = design(test, with_label) @ beta
            scalar[q]["y"][test] = y[test]
        done.append(test)
    return {"F": f, "label": label_used, "scalar": scalar, "test": np.concatenate(done)}


# ------------------------------------------------------------------------------- distance-based analysis of variance


def within_ss(d2: np.ndarray, groups: np.ndarray) -> float:
    """Sum over groups of (1 / n_g) sum_{i<j in g} d_ij^2: the within-group sum of squares written with
    distances only (equal to the sum of squared distances to the group means when the metric is Euclidean)."""
    ss = 0.0
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        ss += d2[np.ix_(idx, idx)].sum() / (2 * len(idx))
    return float(ss)


def permanova(d: np.ndarray, groups: np.ndarray, n_perm: int = 999, seed: int = 0, blocks: np.ndarray | None = None,
              units: np.ndarray | None = None) -> dict:
    """Distance-based analysis of variance (Anderson 2001). R2 = share of the total sum of squared distances
    that lies between the groups; pseudo-F; permutation p-value. With `blocks` the group labels are permuted
    only inside each block (e.g. weekday labels inside each week), which keeps any slow drift under the null.
    With `units` (e.g. the day of each intraday window) the label is constant inside a unit and whole units are
    permuted, so that the similarity of the points of one unit is kept under the null."""
    groups = np.asarray(groups)
    if units is not None:
        _, first, inv = np.unique(units, return_index=True, return_inverse=True)
        ug, ub = groups[first], None if blocks is None else np.asarray(blocks)[first]
        assert np.array_equal(ug[inv], groups), "labels must be constant inside a unit"
    d2 = d ** 2
    n, k = len(d), len(np.unique(groups))
    total = d2.sum() / (2 * n)

    def stat(gr):
        w = within_ss(d2, gr)
        return (total - w) / (k - 1) / (w / (n - k)), 1 - w / total

    f_obs, r2 = stat(groups)
    rng = np.random.default_rng(seed)
    f_null = np.empty(n_perm)
    for b in range(n_perm):
        src, blk_of = (groups, blocks) if units is None else (ug, ub)
        if blk_of is None:
            perm = rng.permutation(src)
        else:
            perm = src.copy()
            for blk in np.unique(blk_of):
                idx = np.flatnonzero(blk_of == blk)
                perm[idx] = src[rng.permutation(idx)]
        if units is not None:
            perm = perm[inv]
        f_null[b] = stat(perm)[0]
    return {"r2": float(r2), "pseudo_f": float(f_obs), "p": float((1 + (f_null >= f_obs).sum()) / (n_perm + 1)),
            "null_r2_mean": float(np.mean(1 - 1 / (1 + f_null * (k - 1) / (n - k)))), "n_perm": n_perm, "groups": int(k)}


def best_segmentation(w: np.ndarray, n_breaks: int, min_len: int = 10) -> tuple[list[int], float]:
    """Least-squares piecewise-constant fit of the rows of w (T, p) in time order with n_breaks change points
    (dynamic programming over all positions). Returns (break indices = first row of each new segment, residual
    sum of squares)."""
    t = len(w)
    c1 = np.concatenate([np.zeros((1, w.shape[1])), np.cumsum(w, 0)])
    c2 = np.concatenate([[0.0], np.cumsum((w ** 2).sum(1))])
    # cost[a, b] = residual sum of squares of the segment a..b-1 around its mean
    sq = (c1 ** 2).sum(1)
    seg2 = sq[None, :] + sq[:, None] - 2 * c1 @ c1.T            # squared norm of the sum over a..b-1
    length = np.arange(t + 1)[None, :] - np.arange(t + 1)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = (c2[None, :] - c2[:, None]) - seg2 / length
    cost[length < min_len] = np.inf
    best = cost[0].copy()                                       # best[b]: rows 0..b-1 in one segment
    back = []
    for _ in range(n_breaks):
        cand = best[:, None] + cost                             # last segment a..b-1 after an optimal prefix 0..a-1
        back.append(cand.argmin(0))
        best = cand.min(0)
    breaks, b = [], t
    for arg in reversed(back):
        b = int(arg[b])
        breaks.append(b)
    return sorted(breaks), float(best[t])


# ----------------------------------------------------- recurrence, epochs, returns, sequential detection (round 2)

def step_fit(w: np.ndarray, breaks: list[int]) -> np.ndarray:
    """Piecewise-constant fit of the rows of w with the given break indices (first row of each new segment)."""
    edges = [0] + list(breaks) + [len(w)]
    fit = np.empty_like(w)
    for a, b in zip(edges[:-1], edges[1:]):
        fit[a:b] = w[a:b].mean(0)
    return fit


def epoch_labels(breaks: list[int], n: int) -> np.ndarray:
    """Segment number of each of n rows, given the break indices."""
    return np.searchsorted(np.asarray(breaks), np.arange(n), side="right")


def recurrence_shares(d: np.ndarray, day: np.ndarray, bins, q: float = 0.10) -> dict:
    """Share of the pairs in each lag bin (lo, hi), lag = difference of day numbers, that are among the closest
    q of all pairs with lag > 0. A value near q is what exchangeable days give; a path that never returns gives
    values near 0 at long lags."""
    iu = np.triu_indices(len(d), 1)
    lag = np.abs(day[iu[0]] - day[iu[1]])
    v = d[iu]
    keep = lag > 0
    thr = np.quantile(v[keep], q)
    return {f"{lo}_{hi}": float((v[(lag >= lo) & (lag <= hi)] <= thr).mean()) if ((lag >= lo) & (lag <= hi)).any() else float("nan")
            for lo, hi in bins}


def recurrence_bootstrap(d: np.ndarray, day: np.ndarray, bins, q: float = 0.10, n_boot: int = 500, block: int = 20,
                         seed: int = 0) -> dict:
    """Recurrence shares with a 90% interval from a circular block bootstrap of days. Pairs of copies of the same
    day (lag 0) are left out; the lag of a resampled pair is the lag of the original days."""
    day = np.asarray(day)
    n_days = int(day.max()) + 1
    rows = [np.flatnonzero(day == k) for k in range(n_days)]
    rng = np.random.default_rng(seed)
    draws = block_bootstrap_days(n_days, block, n_boot, rng)
    out = {k: [] for k in recurrence_shares(d, day, bins, q)}
    for dd in draws:
        idx = np.concatenate([rows[k] for k in dd])
        r = recurrence_shares(d[np.ix_(idx, idx)], day[idx], bins, q)
        for k, v in r.items():
            out[k].append(v)
    obs = recurrence_shares(d, day, bins, q)
    return {k: {"share": obs[k], "q05": float(np.nanquantile(out[k], 0.05)), "q95": float(np.nanquantile(out[k], 0.95)),
                "boot": np.asarray(out[k])} for k in obs}


def variogram(d2: np.ndarray, per_day: int, lags) -> dict:
    """Per lag (in days): the vector over start days of the mean squared distance between windows of the same
    slot that many days apart."""
    n = len(d2)
    out = {}
    for h in lags:
        m = n - h * per_day
        if m <= 0:
            continue
        v = d2[np.arange(m), np.arange(h * per_day, n)]
        out[int(h)] = v.reshape(-1, per_day).mean(1)
    return out


def ratio_interval(a: np.ndarray, b: np.ndarray, n_boot: int = 500, block: int = 20, seed: int = 0) -> dict:
    """mean(a) / mean(b) with a 90% interval; a and b are series over start days, resampled in blocks
    (independently, since their lengths differ)."""
    rng = np.random.default_rng(seed)
    ia = block_bootstrap_days(len(a), min(block, len(a)), n_boot, rng)
    ib = block_bootstrap_days(len(b), min(block, len(b)), n_boot, rng)
    r = a[ia].mean(1) / b[ib].mean(1)
    return {"ratio": float(a.mean() / b.mean()), "q05": float(np.quantile(r, 0.05)), "q95": float(np.quantile(r, 0.95)),
            "n_start_days": [int(len(a)), int(len(b))]}


def bootstrap_breaks(w: np.ndarray, n_breaks: int, n_boot: int = 500, block: int = 20, seed: int = 0,
                     min_len: int = 10) -> dict:
    """Least-squares breaks of the rows of w with intervals from a residual block bootstrap: the fitted step
    function plus its residuals resampled in blocks, breaks re-estimated each time (matched by order).
    Conditional on the number of breaks."""
    breaks, _ = best_segmentation(w, n_breaks, min_len)
    fit = step_fit(w, breaks)
    resid = w - fit
    rng = np.random.default_rng(seed)
    idx = block_bootstrap_days(len(w), block, n_boot, rng)
    boot = np.array([best_segmentation(fit + resid[i], n_breaks, min_len)[0] for i in idx])
    return {"breaks": breaks, "q05": np.quantile(boot, 0.05, axis=0), "q95": np.quantile(boot, 0.95, axis=0),
            "median": np.median(boot, axis=0), "share_within_5": (np.abs(boot - np.asarray(breaks)[None]) <= 5).mean(0),
            "boot": boot}


def change_statistic(d2: np.ndarray, ref: np.ndarray, win: np.ndarray) -> float:
    """Estimated squared distance between the means of two groups of points, from squared distances only
    (mean between-group d^2 minus half the mean within-group d^2 of each group; unbiased for Euclidean
    points), in units of the dispersion of the reference group (half its mean within-group d^2)."""
    def within(i):
        s = d2[np.ix_(i, i)]
        return s.sum() / (len(i) * (len(i) - 1))          # the diagonal is zero
    wr, ww = within(ref), within(win)
    return float((d2[np.ix_(ref, win)].mean() - 0.5 * wr - 0.5 * ww) / (0.5 * wr))


def sequential_detector(d: np.ndarray, w: int, h: float, max_ref: int = 60, min_ref: int = 20) -> tuple[list[int], np.ndarray]:
    """Change detector that uses only the points up to the current one. At point t the trailing window is the
    last w points and the reference is the up to max_ref points before it, starting no earlier than the first
    point of the window that raised the last alarm (at least min_ref reference points are needed). An alarm is
    raised when change_statistic exceeds h; the detector then restarts. Returns (alarm indices, statistic)."""
    d2 = np.asarray(d) ** 2
    n = len(d2)
    stat = np.full(n, np.nan)
    alarms, start = [], 0
    for t in range(n):
        w0 = t - w + 1
        r0 = max(start, w0 - max_ref)
        if w0 - r0 < min_ref:
            continue
        stat[t] = change_statistic(d2, np.arange(r0, w0), np.arange(w0, t + 1))
        if stat[t] > h:
            alarms.append(t)
            start = w0
    return alarms, stat


def score_alarms(alarms, breaks, before: int = 5, after: int = 40, intervals=None) -> dict:
    """Match alarms to breaks: a break is detected by the first unused alarm between `before` points before and
    `after` points after it (or inside its interval (lo, hi) if given). Delay = alarm - break. Alarms that match
    no break are counted as false."""
    alarms = list(alarms)
    used, delays = set(), []
    for i, b in enumerate(breaks):
        lo, hi = b - before, b + after
        if intervals is not None:
            lo, hi = min(lo, int(np.floor(intervals[i][0]))), max(hi, int(np.ceil(intervals[i][1])))
        hit = [a for a in alarms if lo <= a <= hi and a not in used]
        if hit:
            used.add(hit[0])
            delays.append(int(hit[0] - b))
        else:
            delays.append(None)
    return {"delays": delays, "detected": int(sum(v is not None for v in delays)),
            "false_alarms": [int(a) for a in alarms if a not in used]}


def _moving_block_draw(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    return block_bootstrap_days(n, min(block, n), 1, rng)[0]


def epoch_return_test(x: np.ndarray, breaks_early: list[int], breaks_late: list[int], n_early: int,
                      n_boot: int = 500, n_perm: int = 500, boot_block: int = 10, perm_block: int = 20,
                      seed: int = 0, n_jobs: int = 1) -> dict:
    """Is a later epoch a return to an earlier one?

    x (T, n, n): one SPD matrix per day in time order; days 0..n_early-1 are the earlier period with break
    indices breaks_early, the rest the later period with break indices breaks_late (relative to n_early).
    D = AIRM distances between the Frechet means of the epochs. For each later epoch j:
      rho = D(Lj, nearest earlier epoch that is not its neighbour in time) / mean D(Lj, neighbouring epochs)
      (the last earlier epoch is the neighbour of the first later one);
      same_state = the distance expected between the means of the two epochs if they had the same centre,
      from the distance s between the odd-day and even-day means of each: sqrt((s_a^2 + s_b^2) / 4);
      interval of rho: days resampled in blocks inside each epoch, breaks fixed;
      p: the earlier days are permuted in blocks and cut into pseudo-epochs of the same lengths; share of
      permutations whose nearest pseudo-epoch is at least as close to Lj as the nearest real earlier epoch.
    """
    from joblib import Parallel, delayed

    t = len(x)
    lab_e = epoch_labels(breaks_early, n_early)
    lab_l = epoch_labels(breaks_late, t - n_early)
    ke, kl = int(lab_e.max()) + 1, int(lab_l.max()) + 1
    groups = [np.flatnonzero(lab_e == i) for i in range(ke)] + [n_early + np.flatnonzero(lab_l == j) for j in range(kl)]

    def means_of(idx_list):
        return np.stack([frechet_mean_safe(x[i]) for i in idx_list])

    def rho_of(dm):
        out = []
        for j in range(kl):
            cand = [i for i in range(ke) if not (j == 0 and i == ke - 1)]
            nb = [ke + j - 1] + ([ke + j + 1] if j + 1 < kl else [])       # for j = 0 the first neighbour is the last earlier epoch
            i_star = cand[int(np.argmin(dm[ke + j, cand]))]
            out.append((i_star, dm[ke + j, i_star], float(np.mean(dm[ke + j, nb]))))
        return out

    m = means_of(groups)
    dm = airm.pairwise_dist(m)
    obs = rho_of(dm)
    split = np.array([float(airm.dist(frechet_mean_safe(x[g[0::2]]), frechet_mean_safe(x[g[1::2]]))) for g in groups])

    def boot_job(s):
        rng = np.random.default_rng(s)
        mb = means_of([g[_moving_block_draw(len(g), boot_block, rng)] for g in groups])
        return [r[1] / r[2] for r in rho_of(airm.pairwise_dist(mb))]

    def perm_job(s):
        rng = np.random.default_rng(s)
        nb = int(np.ceil(n_early / perm_block))
        order = rng.permutation(nb)
        days = np.concatenate([np.arange(b * perm_block, min((b + 1) * perm_block, n_early)) for b in order])
        pm = means_of([days[lab_e == i] for i in range(ke)])
        dc = airm.pairwise_dist(m[ke:], pm)                                  # (later epochs, pseudo-epochs)
        return [float(dc[j, [i for i in range(ke) if not (j == 0 and i == ke - 1)]].min()) for j in range(kl)]

    boot = np.array(Parallel(n_jobs=n_jobs)(delayed(boot_job)(seed + 1 + b) for b in range(n_boot)))
    perm = np.array(Parallel(n_jobs=n_jobs)(delayed(perm_job)(seed + 100003 + b) for b in range(n_perm)))
    res = []
    for j, (i_star, d_near, d_nb) in enumerate(obs):
        rho = d_near / d_nb
        lo, hi = np.quantile(boot[:, j], [0.05, 0.95])
        p = float((1 + (perm[:, j] <= d_near).sum()) / (n_perm + 1))
        # rule fixed in advance: a return needs the whole interval of rho below 1 and a specific earlier epoch
        # (small p); rho < 1 with an interval that includes 1 is a possible partial return. rho < 1 alone is not
        # enough: among unrelated states the nearest of several earlier ones is often closer than the neighbours.
        verdict = "return" if (hi < 1 and p <= 0.05 / kl) else "possible partial return" if (rho < 1 <= hi) else "no return"
        res.append({"later_epoch": j, "nearest_earlier_epoch": int(i_star), "d_nearest_earlier": float(d_near),
                    "d_neighbours": float(d_nb), "rho": float(rho), "rho_q05": float(lo), "rho_q95": float(hi),
                    "same_state_distance": float(np.sqrt((split[ke + j] ** 2 + split[i_star] ** 2) / 4)),
                    "d_nearest_over_same_state": float(d_near / np.sqrt((split[ke + j] ** 2 + split[i_star] ** 2) / 4)),
                    "perm_null_mean": float(perm[:, j].mean()), "p_perm": p, "verdict": verdict})
    return {"epoch_mean_distances": dm, "odd_even_split": split, "sizes": [int(len(g)) for g in groups],
            "n_early_epochs": ke, "n_late_epochs": kl, "later": res}
