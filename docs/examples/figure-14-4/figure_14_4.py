"""Figure 14.4: the Stanford Bunny and five two-dimensional embeddings.

Source: Stanford University Computer Graphics Laboratory.
https://graphics.stanford.edu/data/3Dscanrep/ (bun_zipper.ply)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "bunny_comparison_4.npz"
STEM = "comparison_bunny_embeddings_2"
SEED, N, Q = 20261022, 2000, 24
RANK_RTOL = 1e-10
WIDTH, HEIGHT = 334, 224
NAVY, INK = "#17365D", "#2F475E"
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans", "pdf.fonttype":42}
PANELS = (
    ("mesh", "Stanford Bunny"), ("t-SNE", "t-SNE"), ("UMAP", "UMAP"),
    ("DM", "Diffusion maps"), ("LTSA", "LTSA"), ("HLLE", "Hessian LLE"),
)


def sample_mesh(v, f):
    edges = np.unique(np.sort(f[:, [0,1,1,2,2,0]].reshape(-1, 2), axis=1), axis=0)
    i, j = edges.T
    length = np.linalg.norm(v[i] - v[j], axis=1)
    graph = csr_matrix((length, (i, j)), shape=(len(v), len(v)))
    graph = graph + graph.T
    _, labels = connected_components(graph, directed=False)
    big = np.bincount(labels).argmax()
    surface = labels == big
    a,b,c = v[f].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1) / 2
    masses = np.bincount(f.ravel(), weights=np.repeat(area/3, 3), minlength=len(v))
    masses[~surface] = 0
    assert int(surface.sum()) == 34834 and np.all(surface[f[:, 0]])
    ids = np.random.default_rng(SEED).choice(len(v), size=N, replace=False, p=masses/masses.sum())
    # The uppermost vertex defines the reference landmark for display only.
    tip = np.argmax(np.where(surface, v[:,1], -np.inf))
    color = dijkstra(graph, indices=tip, directed=False)
    assert np.isfinite(color[ids]).all() and len(np.unique(ids)) == N
    return graph, dict(vertices=v, faces=f, indices=ids, tip=tip, edge_distance=color, x=v[ids])


def surface_reference(graph, indices):
    # Edge lengths approximate intrinsics, not exact continuous geodesics.
    distances = np.empty((N, N))
    for start in range(0, N, 64):
        block = indices[start:start+64]
        distances[start:start+len(block)] = dijkstra(graph, indices=block, directed=False)[:, indices]
    assert np.isfinite(distances).all() and np.allclose(distances, distances.T)
    distances = (distances + distances.T) / 2
    np.fill_diagonal(distances, np.inf)
    order = np.argsort(distances, axis=1, kind="stable")[:, :-1]
    np.fill_diagonal(distances, 0)
    ranks = np.zeros((N, N), dtype=np.int32)
    ranks[np.arange(N)[:, None], order] = np.arange(1, N)
    return dict(order=order, ranks=ranks, distances=distances)


def centered_basis(n: int) -> np.ndarray:
    """An orthonormal basis of 1-perp, via a deterministic Householder map."""
    if n < 2:
        raise ValueError("At least two observations are required.")
    direction = np.ones(n) / np.sqrt(n)
    direction[0] += 1
    direction /= np.linalg.norm(direction)
    return np.eye(n)[:, 1:] - 2 * direction[:, None] * direction[1:][None, :]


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


def fit(x, q=24):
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


def _checked_points(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) < 5 or not np.isfinite(x).all():
        raise ValueError("Require a finite n by p matrix with n >= 5.")
    return x


def ranked_geometry(x):
    x = _checked_points(x)
    distances = squareform(pdist(x))
    selection = distances.copy()
    np.fill_diagonal(selection, np.inf)
    order = np.argsort(selection, axis=1, kind="stable")[:, :-1]
    ranks = np.zeros((len(x), len(x)), dtype=np.int32)
    ranks[np.arange(len(x))[:, None], order] = np.arange(1, len(x))
    return dict(distances=distances, order=order, ranks=ranks)


def neighborhood_scores(reference, y, ks=(10,)):
    """Exact rank definitions, stable index ties, self excluded throughout."""
    a = reference if isinstance(reference, dict) else ranked_geometry(reference)
    b = ranked_geometry(y)
    n = len(y)
    if len(a["ranks"]) != n:
        raise ValueError("Reference and embedding observations must match.")
    rows = np.arange(n)[:, None]
    scores = {}
    for k in ks:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k < n / 2:
            raise ValueError("Rank-normalized scores require integer 1 <= k < n/2.")
        ra = a["ranks"][rows, b["order"][:, :k]]
        rb = b["ranks"][rows, a["order"][:, :k]]
        denominator = n * k * (2 * n - 3 * k - 1)
        scores[str(k)] = dict(
            overlap=float(np.mean(ra <= k)),
            trustworthiness=float(1 - 2 * np.maximum(ra - k, 0).sum() / denominator),
            continuity=float(1 - 2 * np.maximum(rb - k, 0).sum() / denominator),
        )
    pairs = np.triu_indices(n, 1)
    scores["distance_spearman"] = float(spearmanr(a["distances"][pairs], b["distances"][pairs]).statistic)
    return scores


def make_data(recompute=False):
    """Use the reviewed coordinates or resample the original triangulation."""
    with np.load(REFERENCE, allow_pickle=False) as archive:
        if recompute:
            with threadpool_limits(limits=1):
                graph, data = sample_mesh(archive["vertices"], archive["faces"])
                data.update(fit(data["x"].copy(), q=Q))
                reference = surface_reference(graph, data["indices"])
                scores = {}
                for key, name in PANELS[1:]:
                    result = neighborhood_scores(reference, data[key], (10,))
                    row = result["10"]
                    scores[name] = dict(T10=row["trustworthiness"], C10=row["continuity"],
                                        Q10=row["overlap"], rho_D=result["distance_spearman"])
        else:
            data = dict(archive)
            saved = json.loads(REFERENCE.with_suffix(".json").read_text(encoding="utf-8"))
            scores = saved["scores"]
    np.testing.assert_array_equal(data["x"], data["vertices"][data["indices"]])
    assert data["x"].shape == (N, 3) and len(np.unique(data["indices"])) == N
    for key, _ in PANELS[1:]:
        if data[key].shape != (N, 2) or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid embedding: {key}")
    return data, scores


def report(scores):
    return dict(figure="14.4", n=N, central_scale=Q, sample_seed=SEED, fit_seed=0,
                source="Stanford University Computer Graphics Laboratory",
                repository="https://graphics.stanford.edu/data/3Dscanrep/",
                mesh="bunny/reconstruction/bun_zipper.ply",
                source_archive_sha256="a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84",
                reference="Shortest paths along the full mesh edges, weighted by Euclidean length.",
                scores=scores)


CREDIT = "Stanford Bunny: Stanford University Computer Graphics Laboratory."


def draw_mesh(ax, v, f, c, azimuth=12, elevation=7):
    """Orthographic projection of the original surface, not a fitted embedding."""
    a, b = np.deg2rad([azimuth, elevation])
    right = np.array([np.cos(a), 0, np.sin(a)])
    front = np.array([-np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b)])
    display = (v - v.mean(0)) @ np.stack([right, np.cross(front, right), front]).T
    faces = display[f]
    normal = np.cross(faces[:,1] - faces[:,0], faces[:,2] - faces[:,0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    normal *= np.where(normal[:,2:] >= 0, 1, -1)
    light = np.array([-0.38, 0.58, 0.72])
    shade = 0.56 + 0.5 * np.maximum(0, normal @ light)
    rgb = plt.colormaps["viridis"](c[f].mean(axis=1))[:, :3]
    rgb = np.clip(rgb * shade[:,None] + 0.025, 0, 1)
    idx = np.argsort(faces[:,:,2].mean(axis=1))
    triangles = PolyCollection(faces[idx,:,:2], facecolors=rgb[idx], edgecolors="none",
                               linewidths=0, antialiased=False, rasterized=True)
    ax.add_collection(triangles)
    ax.autoscale_view()
    ax.margins(0.025)


def axes_at(fig,x,y,w,h):
    return fig.add_axes([x/WIDTH, y/HEIGHT, w/WIDTH, h/HEIGHT])


def draw(data):
    vertices, faces, indices = (data[key] for key in ("vertices", "faces", "indices"))
    distance = data["edge_distance"]
    c = distance / np.max(distance[np.isfinite(distance)])
    assert np.isfinite(c[indices]).all()
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
    for j,(key, title) in enumerate(PANELS):
        row, col = divmod(j, 3)
        cx, base = 56 + 111*col, HEIGHT - 98 - row*100
        fig.text(cx/WIDTH, (base+89)/HEIGHT, title, color=NAVY, size=8.55,
                 weight="bold", ha="center", va="center")
        ax = axes_at(fig, cx-52, base, 104, 79)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        if key == "mesh":
            draw_mesh(ax, vertices, faces, c)
        else:
            y = data[key]
            assert y.shape == (len(indices), 2) and np.isfinite(y).all()
            ax.scatter(*y.T, c=c[indices], vmin=0, vmax=1, cmap="viridis", s=1.78,
                       alpha=0.84, linewidths=0, edgecolors="none")
            ax.margins(0.04)

    cax = axes_at(fig, 73, 14, 188, 5.2)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1), cmap="viridis"),
                       cax=cax, orientation="horizontal", ticks=np.linspace(0,1,5))
    bar.outline.set_visible(False)
    bar.set_ticklabels(["0", "0.25", "0.50", "0.75", "1"])
    bar.ax.tick_params(labelsize=7.3, length=2, width=0.65, pad=1.1, colors=INK)
    plt.setp(bar.ax.get_xticklabels(), weight="bold")
    fig.canvas.draw()
    labels = list(fig.texts) + bar.ax.get_xticklabels()
    boxes = [label.get_window_extent() for label in labels]
    for i,box in enumerate(boxes):
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
        assert not any(box.overlaps(other) for other in boxes[:i])
    for ax in fig.axes[:6]:
        assert np.isclose(*np.diag(ax.transData.get_matrix())[:2])
    return fig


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


def main(output_dir="outputs", *, cmyk=False, recompute=False):
    out = Path(output_dir)
    if (out / "data").resolve() == REFERENCE.parent:
        raise ValueError("Choose an output directory separate from the supplied data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    data, scores = make_data(recompute)
    pdf = out / (STEM + ".pdf")
    with plt.rc_context(STYLE):
        fig = draw(data)
        try:
            if cmyk:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    rgb = Path(temp) / "source.pdf"
                    fig.savefig(rgb, dpi=600, metadata={"Subject": CREDIT})
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf, dpi=600, metadata={"Subject": CREDIT})
            fig.savefig(pdf.with_suffix(".png"), dpi=320, metadata={"Description": CREDIT})
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data" / REFERENCE.name, **data)
    metrics = out / "data" / REFERENCE.with_suffix(".json").name
    metrics.write_text(json.dumps(report(scores), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Resample the Bunny, refit all five maps and recompute the four scores.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
