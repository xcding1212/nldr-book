"""Swiss-roll simulation and the ten fits from Figures 14.1 and 14.2."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

RANK_RTOL = 1e-10
SEED = 20261022
METHODS = ("PCA", "CMDS", "Isomap", "LLE", "LE", "t-SNE", "UMAP", "DM", "LTSA", "HLLE")


def simulate_roll(n=600, seed=SEED, noise=0., ambient=3, density="uniform"):
    """Sample arc length and height, embed isometrically in R^p, then add noise."""
    if ambient < 3 or noise < 0 or density not in ("uniform", "uneven"):
        raise ValueError("Invalid simulation configuration.")
    rng = np.random.default_rng(seed)
    grid = np.linspace(1.5 * np.pi, 3.5 * np.pi, 20000)
    arc = 0.5 * (grid * np.sqrt(1 + grid**2) + np.arcsinh(grid))
    u = rng.uniform(size=(n, 2))
    if density == "uneven":
        concentrated = rng.random(n) < 0.65
        u[concentrated, 0] = rng.beta(2, 5, concentrated.sum())
    s, h = (arc[-1] - arc[0]) * u[:, 0], 30 * (u[:, 1] - 0.5)
    t = np.interp(s + arc[0], arc, grid)
    clean = np.column_stack((t * np.cos(t), h, t * np.sin(t)))
    basis = np.linalg.qr(np.random.default_rng(seed + 100000).normal(size=(ambient, 3)))[0]
    x = clean @ basis.T + noise * np.random.default_rng(seed + 200000).normal(size=(n, ambient))
    return {"x": x, "truth": np.column_stack((s, h)), "t": t}


def classical_mds(distances: np.ndarray, dimension: int = 2) -> np.ndarray:
    """Double-center squared distances and retain positive eigenpairs."""
    distances = np.asarray(distances, dtype=float)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("Distances must be a square matrix.")
    if not np.isfinite(distances).all():
        raise ValueError("MDS requires finite distances; check graph connectivity.")
    if np.any(distances < 0) or not np.allclose(distances, distances.T):
        raise ValueError("Distances must be nonnegative and symmetric.")
    if not np.allclose(np.diag(distances), 0):
        raise ValueError("Distance diagonals must be zero.")
    n = len(distances)
    if not 1 <= dimension < n:
        raise ValueError("Output dimension must lie between 1 and n-1.")
    squared = distances**2
    row_means = squared.mean(axis=1, keepdims=True)
    gram = -0.5 * (squared - row_means - row_means.T + squared.mean())
    eigenvalues, eigenvectors = eigh(
        gram, subset_by_index=(n - dimension, n - 1), driver="evr"
    )
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    tolerance = np.finfo(float).eps * n * max(1.0, np.abs(eigenvalues).max())
    eigenvalues = np.where(eigenvalues > tolerance, eigenvalues, 0.0)
    return eigenvectors * np.sqrt(eigenvalues)


def centered_basis(n: int) -> np.ndarray:
    """An orthonormal basis of 1-perp, via a deterministic Householder map."""
    if n < 2:
        raise ValueError("At least two observations are required.")
    direction = np.ones(n) / np.sqrt(n)
    direction[0] += 1
    direction /= np.linalg.norm(direction)
    return np.eye(n)[:, 1:] - 2 * direction[:, None] * direction[1:][None, :]


def reconstruction_weights(
    points: np.ndarray, k: int, alpha: float = 1e-3
) -> tuple[csr_matrix, np.ndarray]:
    """Solve each constrained ridge problem with rho_i=alpha*trace(C_i)."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Input must be a finite n by p matrix with n >= 3.")
    n = len(points)
    if not isinstance(k, (int, np.integer)) or not 1 <= k < n:
        raise ValueError("k must be an integer between 1 and n-1.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be strictly positive.")
    distances = squareform(pdist(points))
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]
    weights = np.empty((n, k))
    for i in range(n):
        offsets = (points[neighbors[i]] - points[i]).T
        gram = offsets.T @ offsets
        scale = np.trace(gram)
        if scale <= 0:
            raise ValueError("A neighborhood has zero spread; consolidate duplicate points.")
        regularized = gram + alpha * scale * np.eye(k)
        unnormalized = solve(regularized, np.ones(k), assume_a="pos")
        weights[i] = unnormalized / unnormalized.sum()
    matrix = csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(n), k), neighbors.ravel())),
        shape=(n, n),
    )
    return matrix, neighbors


def embedding_from_weights(weights: csr_matrix, dimension: int = 2) -> dict:
    """Minimize the LLE loss in 1-perp, keeping any additional zero modes."""
    weights = csr_matrix(weights, dtype=float)
    n = weights.shape[0]
    if weights.shape != (n, n) or not 1 <= dimension < n:
        raise ValueError("Weights must be square and 1 <= dimension < n.")
    if not np.isfinite(weights.data).all():
        raise ValueError("Weights must be finite.")
    if not np.allclose(np.asarray(weights.sum(axis=1)).ravel(), 1, atol=1e-10):
        raise ValueError("Each weight row must sum to one.")
    basis = centered_basis(n)
    residual = eye(n, format="csr") - weights
    reduced_residual = residual @ basis
    reduced = reduced_residual.T @ reduced_residual
    reduced = (reduced + reduced.T) / 2
    count = min(n - 1, dimension + 3)
    values, vectors = eigh(reduced, subset_by_index=(0, count - 1), driver="evr")
    coordinates = np.sqrt(n) * (basis @ vectors[:, :dimension])
    loss = float(np.linalg.norm(residual @ coordinates, "fro")**2 / (n * dimension))
    scale = float(np.linalg.norm(reduced, np.inf))
    numerical_tolerance = 100 * np.finfo(float).eps * max(scale, 1)
    if values.min() < -numerical_tolerance:
        raise ArithmeticError("Negative eigenvalue exceeds roundoff tolerance.")
    return {
        "coordinates": coordinates,
        "centered_eigenvalues": np.maximum(values, 0),
        "loss_per_coordinate": loss,
        "eigenvalue_tolerance": numerical_tolerance,
    }


def reference_bandwidth(points: np.ndarray, neighbor: int = 7) -> float:
    """Median nonself neighbor radius at the specified rank, divided by sqrt(2)."""
    x = np.asarray(points, float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 1 <= neighbor < len(x):
        raise ValueError("Use finite observations and a feasible nonself neighbor rank.")
    distances = squareform(pdist(x))
    np.fill_diagonal(distances, np.inf)
    radius = np.sort(distances, axis=1)[:, neighbor - 1]
    bandwidth = float(np.median(radius) / np.sqrt(2))
    if bandwidth <= 0:
        raise ValueError("Bandwidth reference is zero; inspect duplicated observations.")
    return bandwidth


def fit_affinities(affinities: csr_matrix, dimension: int = 2) -> dict:
    """Solve LE with Y' D Y=vol(G) I and Y' D 1=0 on a connected graph."""
    affinities = csr_matrix(affinities, dtype=float)
    n = affinities.shape[0]
    if affinities.shape != (n, n) or not 1 <= dimension < n:
        raise ValueError("Affinities must be square and 1 <= dimension < n.")
    if not np.isfinite(affinities.data).all() or np.any(affinities.data < 0):
        raise ValueError("Affinities must be finite and nonnegative.")
    if np.any(affinities.diagonal() != 0):
        raise ValueError("Use a zero diagonal; self-affinities change normalization.")
    difference = affinities - affinities.T
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
        raise ValueError("Affinity matrix must be symmetric.")
    affinities = (affinities + affinities.T) * 0.5
    affinities.eliminate_zeros()
    degrees = np.asarray(affinities.sum(axis=1)).ravel()
    if np.any(degrees <= 0):
        raise ValueError("Graph has isolated vertices; inverse degrees are undefined.")
    count = connected_components(affinities, directed=False, return_labels=False)
    if count != 1:
        raise ValueError(f"Graph has {count} components; joint placement is not identified.")
    volume = degrees.sum()
    probabilities = degrees / volume
    inverse_root = degrees**-0.5
    normalized = np.eye(n) - inverse_root[:, None] * affinities.toarray() * inverse_root
    # Householder columns span the orthogonal complement of sqrt(degrees).
    direction = np.sqrt(probabilities)
    direction[0] += 1
    direction /= np.linalg.norm(direction)
    basis = np.eye(n)[:, 1:] - 2 * direction[:, None] * direction[1:][None, :]
    reduced = basis.T @ normalized @ basis
    reduced = (reduced + reduced.T) / 2
    count = min(n - 1, dimension + 3)
    values, vectors = eigh(reduced, subset_by_index=(0, count - 1), driver="evr")
    if values.min() < -1e-10 or values.max() > 2 + 1e-10:
        raise ArithmeticError("Normalized Laplacian spectrum is outside [0,2].")
    values = np.maximum(values, 0)
    coordinates = np.sqrt(volume) * inverse_root[:, None] * (basis @ vectors[:, :dimension])
    laplacian_y = degrees[:, None] * coordinates - affinities @ coordinates
    energy = float(np.sum(coordinates * laplacian_y) / (volume * dimension))
    return {
        "coordinates": coordinates, "degrees": degrees, "probabilities": probabilities,
        "affinities": affinities, "eigenvalues": values,
        "metrics": {
            "n": n, "dimension": dimension, "components": 1,
            "edges": affinities.nnz // 2,
            "degree_min": float(degrees.min()), "degree_max": float(degrees.max()),
            "degree_ratio": float(degrees.max() / degrees.min()),
            "smallest_affinity": float(affinities.data.min()),
            "eigenvalues": values.tolist(), "energy_per_coordinate": energy,
            "weighted_mean_norm": float(np.linalg.norm(probabilities @ coordinates)),
            "weighted_covariance_error": float(np.linalg.norm(
                coordinates.T @ (probabilities[:, None] * coordinates) - np.eye(dimension)
            )),
            "generalized_eigen_residual": float(np.linalg.norm(
                laplacian_y - degrees[:, None] * coordinates * values[:dimension]
            )),
        },
    }


def first_five(x, q=24):
    """Fit the five methods to observed coordinates only."""
    from sklearn.decomposition import PCA

    distances = squareform(pdist(x))
    selection = distances.copy()
    np.fill_diagonal(selection, np.inf)
    idx = np.argsort(selection, axis=1, kind="stable")[:, :q]
    support = np.zeros_like(distances, dtype=bool)
    support[np.arange(len(x))[:, None], idx] = True
    support |= support.T
    graph = csr_matrix(np.where(support, distances, 0))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected union graph; no graph repair.")
    paths = shortest_path(graph, directed=False, method="D")
    weights, _ = reconstruction_weights(x, q, 1e-3)
    sigma = reference_bandwidth(x, q)
    rows, cols = np.where(support)
    gaussian = np.exp(-0.5 * (distances[support] / sigma)**2)
    affinities = csr_matrix((gaussian, (rows, cols)), shape=distances.shape)
    return {
        "PCA": PCA(n_components=2, svd_solver="full").fit_transform(x),
        "CMDS": classical_mds(distances),
        "Isomap": classical_mds((paths + paths.T) / 2),
        "LLE": embedding_from_weights(weights)["coordinates"],
        "LE": fit_affinities(affinities)["coordinates"],
    }


def gaussian_kernel(points: np.ndarray, bandwidth: float) -> np.ndarray:
    x = np.asarray(points, float)
    if x.ndim != 2 or len(x) < 3 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("Use finite n by p observations with n >= 3, p >= 1.")
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Gaussian bandwidth must be finite and positive.")
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-squareform(pdist(x, metric="sqeuclidean")) / (2 * bandwidth**2))
    if not np.isfinite(weights).all() or np.any(weights == 0):
        raise ValueError("Gaussian underflow/overflow: choose a numerically resolved bandwidth.")
    return weights


def diffusion_operator(kernel: np.ndarray, alpha: float = 1.0) -> dict:
    """Reversible random walk from a symmetric nonnegative connected affinity.

    General graph inputs may have negative eigenvalues; order by magnitude.
    Only roundoff-sized eigenvalues are set to zero. The constant stationary
    mode is removed explicitly via an orthogonal complement, not by blind index.
    """
    k = np.asarray(kernel, float)
    if k.ndim != 2 or len(k) < 3 or k.shape[0] != k.shape[1]:
        raise ValueError("Affinity must be an n by n matrix with n >= 3.")
    if not np.isfinite(k).all() or np.any(k < 0) or not np.allclose(k, k.T, atol=1e-13, rtol=1e-13):
        raise ValueError("Affinity must be finite, symmetric, and nonnegative.")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("These experiments use 0 <= alpha <= 1.")
    k = 0.5 * (k + k.T)
    raw_degree = k.sum(axis=1)
    if np.any(raw_degree <= 0):
        raise ValueError("An isolated observation has zero degree.")
    if connected_components(csr_matrix(k > 0), directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected affinity: fit components separately or reconsider the graph.")
    normalizer = raw_degree**alpha
    w = k / normalizer[:, None] / normalizer[None, :]
    if not np.isfinite(w).all() or np.any((k > 0) & (w == 0)):
        raise ValueError("Normalization overflow/underflow changed affinity support.")
    degrees = w.sum(axis=1)
    pi = degrees / degrees.sum()
    p = w / degrees[:, None]
    symmetric = w / np.sqrt(degrees[:, None] * degrees[None, :])
    root_pi = np.sqrt(pi)
    # Stable Householder complement: H maps root_pi to -e_1.
    v = root_pi.copy()
    v[0] += 1
    householder = np.eye(len(k)) - 2 * np.outer(v, v) / (v @ v)
    basis = householder[:, 1:]
    with threadpool_limits(limits=1):
        reduced = basis.T @ symmetric @ basis
        values, vectors = eigh(0.5 * (reduced + reduced.T), driver="evr")
        order = np.argsort(-np.abs(values), kind="stable")
        values, vectors = values[order], basis @ vectors[:, order]
        tolerance = 100 * np.finfo(float).eps * len(k)
        if np.any(np.abs(values) > 1 + tolerance):
            raise ArithmeticError("Invalid transition spectrum.")
        values[np.abs(values) < tolerance] = 0
        signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(len(values))])
        vectors *= signs
        psi = vectors / root_pi[:, None]
        residual = p @ psi - psi * values
        orthogonality = psi.T @ (pi[:, None] * psi)
    checks = dict(
        row_sum_max_error=float(np.max(np.abs(p.sum(axis=1) - 1))),
        stationarity_max_error=float(np.max(np.abs(pi @ p - pi))),
        detailed_balance_max_error=float(np.max(np.abs(pi[:, None] * p - (pi[:, None] * p).T))),
        eigenpair_max_error=float(np.max(np.abs(residual))),
        weighted_orthogonality_max_error=float(np.max(np.abs(orthogonality - np.eye(len(values))))),
        weighted_centroid_max_error=float(np.max(np.abs(pi @ psi))),
        constant_mode_max_error=float(np.max(np.abs(symmetric @ root_pi - root_pi))),
        eigenvalue_zero_tolerance=float(tolerance),
        eigenvalues_rounded_to_zero=int(np.count_nonzero(values == 0)),
    )
    if max(checks[key] for key in checks if key.endswith("max_error")) > 1e-9:
        raise ArithmeticError(f"Spectral normalization check failed: {checks}")
    return dict(P=p, S=symmetric, weights=w, raw_degree=raw_degree, degrees=degrees,
                pi=pi, eigenvalues=values, eigenvectors=psi, alpha=float(alpha), checks=checks)


def diffusion_coordinates(model: dict, time: int = 1, dimension: int = 2) -> np.ndarray:
    if isinstance(time, bool) or not isinstance(time, (int, np.integer)) or time < 1:
        raise ValueError("Diffusion time is a positive integer number of steps.")
    if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)) or not 1 <= dimension < len(model["pi"]):
        raise ValueError("Require integer 1 <= embedding dimension < n.")
    return model["eigenvectors"][:, :dimension] * model["eigenvalues"][:dimension]**time


def exact_neighbors(points: np.ndarray, k: int) -> tuple:
    """k slots include self first; other slots use distance then index order."""
    x = np.asarray(points, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < 1 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("Use finite n by p observations with n >= 4, p >= 1.")
    if not isinstance(k, (int, np.integer)) or not 3 <= k < len(x):
        raise ValueError("Require integer 3 <= k < n (including the self slot).")
    distances = squareform(pdist(x)).astype(np.float32)
    np.fill_diagonal(distances, np.inf)
    if np.any(distances == 0):
        raise ValueError("Deduplicate first; this experiment excludes coincident inputs.")
    order = np.argsort(distances, axis=1, kind="stable")[:, :k - 1]
    indices = np.column_stack((np.arange(len(x)), order)).astype(np.int32)
    selected = np.column_stack((np.zeros(len(x)), np.take_along_axis(distances, order, 1)))
    return indices, selected.astype(np.float32)


def membership_graph(points: np.ndarray, k: int) -> dict:
    """Independent graph assembly with the package's bounded scale search."""
    from umap.umap_ import smooth_knn_dist

    indices, distances = exact_neighbors(points, k)
    sigmas, rhos = smooth_knn_dist(distances, float(k), local_connectivity=1.0)
    if not np.isfinite(sigmas).all() or np.any(sigmas <= 0):
        raise ArithmeticError("Invalid local scales; check UMAP/Numba compatibility.")
    weights = np.exp(-np.maximum(distances[:, 1:] - rhos[:, None], 0) / sigmas[:, None])
    rows = np.repeat(np.arange(len(points)), k - 1)
    directed = csr_matrix((weights.ravel(), (rows, indices[:, 1:].ravel())),
                          shape=(len(points), len(points)))
    product = directed.multiply(directed.T)
    graph = (directed + directed.T - product).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    count = connected_components(graph, directed=False, return_labels=False)
    return dict(indices=indices, distances=distances, sigmas=sigmas, rhos=rhos,
                directed=directed, graph=graph, components=int(count),
                mass_error=float(np.max(np.abs(weights.sum(axis=1) - np.log2(k)))))


def pca_initialization(points: np.ndarray, dimension: int = 2) -> np.ndarray:
    """One deterministic PCA array reused across the main parameter settings."""
    x = np.asarray(points, float)
    centered = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    if not 1 <= dimension <= min(x.shape) or s[dimension - 1] <= 0:
        raise ValueError("Requested PCA dimension must have positive singular values.")
    signs = np.sign(vt[np.arange(dimension), np.argmax(np.abs(vt[:dimension]), axis=1)])
    y = u[:, :dimension] * s[:dimension] * signs
    y *= 10 / np.max(np.abs(y))
    return y.astype(np.float32)


def _integer(value, lower, upper, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")
    if not lower <= value <= upper:
        raise ValueError(f"{name} must lie between {lower} and {upper}.")


def quadratic_columns(tangent: np.ndarray) -> np.ndarray:
    """All unordered products, including squares, in lexicographic order."""
    tangent = np.asarray(tangent, dtype=float)
    if tangent.ndim != 2 or tangent.shape[1] < 1 or not np.isfinite(tangent).all():
        raise ValueError("Tangent coordinates must be a finite matrix.")
    d = tangent.shape[1]
    return np.column_stack([tangent[:, a] * tangent[:, b]
                            for a in range(d) for b in range(a, d)])


def local_constraints(patch: np.ndarray, tangent_dimension: int = 2,
                      rank_rtol: float = RANK_RTOL) -> dict:
    """Build both patch penalties, rejecting rank-deficient quadratic designs.

    U contains the orthonormal left singular vectors of the centered patch.
    H spans the residualized quadratic columns; H H' is independent of the
    chosen orthonormal basis of that subspace. It is not an unscaled Hessian.
    """
    patch = np.asarray(patch, dtype=float)
    if patch.ndim != 2 or not np.isfinite(patch).all():
        raise ValueError("Patch must be a finite matrix.")
    m, p = patch.shape
    _integer(tangent_dimension, 1, min(p, m - 2), "tangent_dimension")
    if not np.isfinite(rank_rtol) or not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must lie in (0,1).")
    d = tangent_dimension
    s = d * (d + 1) // 2
    q = 1 + d + s
    centered = patch - patch.mean(axis=0)
    u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular[0] == 0 or singular[d - 1] <= rank_rtol * singular[0]:
        raise ValueError("Local tangent rank is insufficient.")
    tangent = u[:, :d]
    affine = np.column_stack((np.ones(m) / np.sqrt(m), tangent))
    residual = np.eye(m) - affine @ affine.T
    residual = (residual + residual.T) / 2
    products = quadratic_columns(tangent)
    quadratic = residual @ products
    h, r = np.linalg.qr(quadratic, mode="reduced")
    design = np.column_stack((affine, products))
    design_singular = np.linalg.svd(design, compute_uv=False)
    full_quadratic_rank = m >= q and design_singular[-1] > rank_rtol * design_singular[0]
    if full_quadratic_rank:
        h = h[:, :s]
        hessian = h @ h.T
    else:
        h, r, hessian = None, None, None
    tail = float(np.sum(singular[d:]**2) / np.sum(singular**2))
    ratio = float(singular[d - 1] / singular[0])
    next_ratio = float(singular[d] / singular[d - 1]) if d < len(singular) else 0.0
    return dict(
        tangent=tangent, physical_coordinates=tangent * singular[:d],
        ambient_basis=vt[:d].T, affine=affine, ltsa=residual,
        h=h, r=r, hessian=hessian, quadratic=quadratic,
        design=design, full_quadratic_rank=bool(full_quadratic_rank),
        diagnostics=dict(tangent_ratio=ratio, next_singular_ratio=next_ratio,
                         tangent_tail_fraction=tail,
                         quadratic_design_ratio=float(design_singular[-1] / design_singular[0])
                         if m >= q else 0.0),
    )


def assemble_operators(points: np.ndarray, k: int = 24, tangent_dimension: int = 2,
                       rank_rtol: float = RANK_RTOL) -> dict:
    """Use identical center-including patches, with deterministic distance ties."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("Input must be a finite n by p matrix with n >= 4.")
    n, p = points.shape
    _integer(k, 1, n - 1, "k")
    _integer(tangent_dimension, 1, min(p, k - 1), "tangent_dimension")
    distances = squareform(pdist(points))
    if np.any(distances[np.triu_indices(n, 1)] == 0):
        raise ValueError("Duplicate observations require an explicit handling rule.")
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]
    patches = np.column_stack((np.arange(n), neighbors))
    graph = csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), neighbors.ravel())),
                       shape=(n, n))
    components = int(connected_components(graph, directed=False, return_labels=False))
    if components != 1:
        raise ValueError(f"Graph has {components} components; no joint fit or graph repair.")
    matrices = {method: np.zeros((n, n)) for method in ("ltsa", "hessian")}
    diagnostics, invalid = [], []
    local_checks = dict(affine_orthogonality=0.0, hessian_orthogonality=0.0)
    for i, indices in enumerate(patches):
        try:
            local = local_constraints(points[indices], tangent_dimension, rank_rtol)
        except ValueError as error:
            raise ValueError(f"Patch {i}: {error}") from error
        diagnostics.append(local["diagnostics"])
        matrices["ltsa"][np.ix_(indices, indices)] += local["ltsa"]
        local_checks["affine_orthogonality"] = max(local_checks["affine_orthogonality"],
            float(np.linalg.norm(local["affine"].T @ local["affine"] - np.eye(tangent_dimension + 1))))
        if local["hessian"] is None:
            invalid.append(i)
        else:
            matrices["hessian"][np.ix_(indices, indices)] += local["hessian"]
            local_checks["hessian_orthogonality"] = max(local_checks["hessian_orthogonality"],
                float(np.linalg.norm(local["affine"].T @ local["h"])))
    if invalid:
        matrices["hessian"] = None
    summaries = {key: dict(min=float(np.min([a[key] for a in diagnostics])),
                           median=float(np.median([a[key] for a in diagnostics])),
                           max=float(np.max([a[key] for a in diagnostics])))
                 for key in diagnostics[0]}
    return dict(matrices=matrices, patches=patches, diagnostics=summaries,
                quadratic_invalid_patches=invalid, local_checks=local_checks,
                n=n, k=k, tangent_dimension=tangent_dimension, components=components,
                rank_rtol=rank_rtol)


def spectral_embedding(matrix: np.ndarray, dimension: int = 2) -> dict:
    """Minimize tr(Y'MY), Y'1=0, Y'Y/n=I, keeping extra zero modes."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Penalty must be finite and square.")
    n = len(matrix)
    _integer(dimension, 1, n - 1, "dimension")
    scale = max(float(np.linalg.norm(matrix, np.inf)), 1)
    tolerance = 100 * np.finfo(float).eps * n * scale
    if np.linalg.norm(matrix - matrix.T, np.inf) > tolerance:
        raise ValueError("Penalty must be symmetric.")
    if np.linalg.norm(matrix @ np.ones(n), np.inf) > tolerance:
        raise ValueError("Penalty must annihilate constants.")
    basis = centered_basis(n)
    reduced = basis.T @ matrix @ basis
    values, vectors = eigh((reduced + reduced.T) / 2)
    if values[0] < -tolerance:
        raise ValueError("Penalty is not positive semidefinite.")
    coordinates = np.sqrt(n) * basis @ vectors[:, :dimension]
    return dict(coordinates=coordinates, eigenvalues=values, matrix=matrix,
                coordinate_bank=np.sqrt(n) * basis @ vectors[:, :min(n - 1, 4)],
                metrics=dict(
                    centering_error=float(np.linalg.norm(coordinates.mean(axis=0))),
                    covariance_error=float(np.linalg.norm(coordinates.T @ coordinates / n - np.eye(dimension))),
                    eigen_residual=float(np.linalg.norm(matrix @ coordinates - coordinates * values[:dimension])),
                    constant_residual=float(np.linalg.norm(matrix @ np.ones(n))),
                    energy_per_coordinate=float(np.sum(coordinates * (matrix @ coordinates)) / (n * dimension)),
                    centered_numerical_nullity=int(np.count_nonzero(np.abs(values) <= tolerance)),
                    eigenvalue_tolerance=tolerance,
                    leading_eigenvalues=values[:8].tolist(),
                    boundary_gap=float(values[dimension] - values[dimension - 1]) if dimension < n - 1 else None,
                ))


def last_five(x, q=24):
    """Fit the five methods to observed coordinates only."""
    from numba import set_num_threads
    from sklearn.manifold import TSNE
    from umap import UMAP

    set_num_threads(1)
    tsne = TSNE(n_components=2, perplexity=q, init="random", random_state=0,
                learning_rate="auto", max_iter=1000, early_exaggeration=12,
                method="barnes_hut", angle=0.5, n_jobs=1)
    tsne_map = tsne.fit_transform(x).astype(float)
    # UMAP includes the self slot, hence q + 1 rather than q.
    membership = membership_graph(x, q + 1)
    if membership["components"] != 1:
        raise ValueError("Disconnected membership graph; no graph repair.")
    umap = UMAP(n_neighbors=q + 1, n_components=2, min_dist=0.1, spread=1,
                metric="euclidean", init=pca_initialization(x), random_state=0,
                transform_seed=0, n_epochs=500, learning_rate=1, negative_sample_rate=5,
                repulsion_strength=1, local_connectivity=1, set_op_mix_ratio=1,
                force_approximation_algorithm=True, n_jobs=1,
                precomputed_knn=(membership["indices"], membership["distances"], None))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="precomputed_knn.*transform.*")
        umap_map = umap.fit_transform(np.asarray(x, np.float32)).astype(float)
    if connected_components(umap.graph_, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected UMAP graph; no graph repair.")

    sigma = reference_bandwidth(x, q)
    diffusion = diffusion_operator(gaussian_kernel(x, sigma), alpha=1)
    penalties = assemble_operators(x, q, tangent_dimension=2)["matrices"]
    if penalties["hessian"] is None:
        raise ValueError("At least one quadratic design is rank deficient.")
    return {
        "t-SNE": tsne_map,
        "UMAP": umap_map,
        "DM": diffusion_coordinates(diffusion, time=1, dimension=2),
        "LTSA": spectral_embedding(penalties["ltsa"])["coordinates"],
        "HLLE": spectral_embedding(penalties["hessian"])["coordinates"],
    }


def fit(x):
    """Only observed coordinates enter the fits; use the central setting q=24."""
    with threadpool_limits(limits=1):
        return {**first_five(x), **last_five(x)}


def neighbors(points):
    distances = squareform(pdist(points))
    np.fill_diagonal(distances, np.inf)
    # Stable sorting breaks ties at the cutoff by observation index.
    return np.argsort(distances, axis=1, kind="stable")[:, :10]


def overlap(data):
    ref = neighbors(data["truth"])
    n = len(ref)
    reference = np.zeros((n, n), bool)
    rows = np.arange(n)[:, None]
    reference[rows, ref] = True
    scores = {}
    for method in METHODS:
        y = data[method]
        if y.shape != (n, 2) or not np.isfinite(y).all():
            raise ValueError(f"Invalid coordinates for {method}")
        scores[method] = float(reference[rows, neighbors(y)].mean())
    return scores


def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
        "-r600", "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
        "-dColorImageFilter=/FlateEncode",
        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
        "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(rgb),
    ], check=True)


def save(fig, output_dir, stem, cmyk=False):
    target = Path(output_dir)
    target.mkdir(exist_ok=True, parents=True)
    pdf = target / (stem + ".pdf")
    fig.savefig(pdf.with_suffix(".png"), dpi=300, facecolor="white")
    if cmyk:
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            rgb = Path(tmp) / "rgb.pdf"
            fig.savefig(rgb, facecolor="white")
            to_cmyk(rgb, pdf)
    else:
        fig.savefig(pdf, facecolor="white")
    return pdf
