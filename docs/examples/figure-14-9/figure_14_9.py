"""Figure 14.9: handwritten digits, t-SNE through Hessian LLE."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "digits_comparison_9.npz"
STEM = "comparison_digits_embeddings_2"
SEED = 20261022
RANK_RTOL = 1e-10
METHODS = ("t-SNE", "UMAP", "DM", "LTSA", "HLLE")
NAVY, INK, TEAL = "#17365D", "#30485C", "#007C83"
WIDTH, HEIGHT = 334, 247
TITLES = {"CMDS":"Classical MDS", "LE":"Laplacian eigenmaps", "DM":"Diffusion maps",
          "HLLE":"Hessian LLE"}
PALETTE = np.array(plt.get_cmap("tab10").colors)
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
                     "pdf.fonttype":42, "font.size":8, "text.color":INK}


def centered_basis(n: int) -> np.ndarray:
    """An orthonormal basis of 1-perp, via a deterministic Householder map."""
    if n < 2:
        raise ValueError("At least two observations are required.")
    direction = np.ones(n) / np.sqrt(n)
    direction[0] += 1
    direction /= np.linalg.norm(direction)
    return np.eye(n)[:, 1:] - 2 * direction[:, None] * direction[1:][None, :]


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


def ten(y):
    distance = squareform(pdist(y))
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind="stable")[:, :10]


def example(idx, labels, before, after, retained, same):
    """Use the first seven meeting the stated criteria, after fitting."""
    ok = (labels==7) & same.all(1) & (labels[before]==7).all(1) & (retained.sum(1)==6)
    if not ok.any():
        raise ValueError("No seven with six shared images and two pure sets. Use the archived fit.")
    i = np.flatnonzero(ok)[0]
    shared = before[i][retained[i]]
    lost = before[i][~retained[i]]
    gained = after[i][~np.isin(after[i],shared)]
    assert len(set([i,*shared,*lost,*gained])) == 15
    groups = {"query":[int(i)], "both":shared.tolist(),
              "input_only":lost.tolist(), "tsne_only":gained.tolist()}
    return groups, {key:idx[value].tolist() for key,value in groups.items()}


def load(recompute=False):
    digits = load_digits()
    idx = np.sort(np.random.default_rng(SEED).choice(len(digits.data), 1200, replace=False))
    if recompute:
        with threadpool_limits(limits=1):
            x = PCA(n_components=30, svd_solver="full", whiten=False).fit_transform(digits.data[idx]/16.)
            coords = fit(x, q=24)
    else:
        with np.load(DATA, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["indices"], idx)
            x = data["x"]
            coords = {method:data[method] for method in METHODS}
    labels = digits.target[idx]
    before = ten(x)
    report = {"figure":"14.9", "n":len(idx), "seed":SEED, "q":24, "fit_seed":0,
              "neighbor_count":10, "input_dimension":30, "metrics":{}}
    subset = None
    for method in METHODS:
        y = coords[method]
        if y.shape != (len(idx),2) or not np.isfinite(y).all():
            raise ValueError(f"Invalid coordinates for {method}")
        after = ten(y)
        same = labels[after] == labels[:,None]
        # Track membership by observation identity, not by digit class.
        match = (before[:,:,None] == after[:,None,:])
        retained = match.any(axis=2)
        report["metrics"][method] = {
            "A10":float(same.mean()), "Q10":float(retained.mean()),
            "new_same_label_pairs":int((same & ~match.any(axis=1)).sum()),
            "pairs":int(after.size)}
        if method == "t-SNE":
            subset, report["source_indices"] = example(idx,labels,before,after,retained,same)
    return (digits.images[idx],labels,coords,subset), report, dict(indices=idx,x=x,**coords)


def axes(fig, x,y,w,h):
    ax = fig.add_axes([x/WIDTH,y/HEIGHT,w/WIDTH,h/HEIGHT])
    ax.set_axis_off()
    return ax


def label(fig, x,y, text, size=8.5, color=NAVY, **kw):
    return fig.text(x/WIDTH, y/HEIGHT, text, ha="center", va="center",
                    color=color, weight="bold", fontsize=size, **kw)


def glyph(fig, image, x,y, size):
    ax = axes(fig,x-size/2,y-size/2,size,size)
    ax.imshow(image, cmap="gray_r", vmin=0,vmax=16,interpolation="nearest")


def neighbors(fig, x,y, images, subset):
    label(fig,x-39,y+78,"Query",6.8)
    label(fig,x+13,y+78,"Shared (6)",6.8,TEAL)
    glyph(fig, images[subset["query"][0]],x-39,y+62,16)
    for j, k in enumerate(subset["both"]):
        glyph(fig, images[k], x+13+(j-2.5)*12.6, y+62, 12)
    fig.add_artist(Line2D([(x-49)/WIDTH,(x+49)/WIDTH],[(y+48)/HEIGHT]*2,
                          color="#B0C3D0",lw=.52, transform=fig.transFigure))
    for key, text, level in [("input_only","Input only",33),("tsne_only","t-SNE only",12)]:
        label(fig,x-30,y+level,text,6.6,INK)
        for j,k in enumerate(subset[key]):
            glyph(fig,images[k],x+23+(j-1.5)*14.0,y+level,13.5)


def scatter(fig, x, y, points, colors, method):
    w, h = 104, 84
    ax = axes(fig,x-w/2,y,w,h)
    center = (points.min(0) + points.max(0))/2
    unit = max(np.ptp(points,axis=0)/[w-6,h-6])
    # Isotropic display only: no alignment, rescaling by dimension, or exclusions.
    loc = np.array([w/2,h/2])+(points-center)/unit
    ax.set(xlim=(0,w),ylim=(0,h))
    ax.scatter(*loc.T,s=3.1,facecolors=colors,alpha=.81,edgecolors="none",linewidths=0)
    if method not in ("LE","LTSA","HLLE"):
        return
    cx, cy, span = {"LE":(-.23,-.53,1.02), "LTSA":(.32,-.38,.86),
                    "HLLE":(0.,-.40,.98)}[method]
    offset = np.array([cx,cy])
    length = span/unit
    box = np.array([w/2,h/2])+(offset-center)/unit-length/2
    ax.add_patch(Rectangle(box,length,length,fill=False,lw=.6,edgecolor=NAVY))
    # A detail may occupy blank space only. Never cover a full-range point.
    sides = (43,39,36,33,30,27,24) if method!="HLLE" else (39,36,33,30,27,24)
    candidates = [(1,1),(0,1),(1,0),(0,0)] if method!="LTSA" else [(0,1),(0,0),(1,1),(1,0)]
    for side in sides:
        chosen = None
        for right, top in candidates:
            corner = np.array([(w-side)*right,(h-side-9)*top])
            inside = ((loc>=corner-1.8)&(loc<=corner+[side+1.8,side+10.8])).all(1)
            if not np.any(inside):
                chosen = corner
                break
        if chosen is not None:
            break
    if chosen is None:
        return  # Some new fits have no empty corner; keep the full view.
    xx,yy = chosen
    mag = side/length
    label(fig,x-w/2+xx+side/2,y+yy+side+4.6, f"{mag:.1f}\N{MULTIPLICATION SIGN}", 6.6,INK)
    zoom = axes(fig,x-w/2+xx,y+yy,side,side)
    zoom.set(xlim=(cx-span/2,cx+span/2),ylim=(cy-span/2,cy+span/2))
    zoom.scatter(*points.T,s=1.8,facecolors=colors,alpha=.84,linewidths=0,edgecolors="none")
    zoom.add_patch(Rectangle((0,0),1,1,transform=zoom.transAxes,clip_on=False,
                             fill=False,lw=.6,edgecolor="#678297"))


def draw(images, labels, coords, subset):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
    titles = []
    for j, method in enumerate([None,*METHODS]):
        r,c = divmod(j,3)
        x,y = 56+111*c, 139-110*r
        title = TITLES.get(method,method) if method else "Neighbors of a 7"
        size = 8.05 if method=="LE" else 8.6
        titles.append(label(fig,x,y+97,title,size))
        if method:
            scatter(fig,x,y,coords[method],PALETTE[labels],method)
        else:
            neighbors(fig,x,y,images,subset)
    handles = [Line2D([],[],linestyle="none",marker="o",markersize=5.1,
                      markeredgewidth=0,markerfacecolor=c,label=str(d))
               for d,c in enumerate(PALETTE)]
    leg=fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,10.5/HEIGHT),
                   ncol=10,frameon=False,handlelength=.78,handletextpad=.42,columnspacing=1.45,
                   prop={"weight":"bold","size":8.1})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert max(t.get_window_extent(renderer).width*72/fig.dpi for t in titles)<109
    bounds = leg.get_window_extent().transformed(fig.transFigure.inverted())
    assert 0 < bounds.x0 < bounds.x1 < 1
    assert not any(bounds.overlaps(ax.get_position()) for ax in fig.axes)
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


def main(output_dir="outputs", *, cmyk=False, recompute=False):
    out = Path(output_dir)
    if (out/"data").resolve() == DATA.parent:
        raise ValueError("Keep generated files separate from the reference data.")
    (out/"data").mkdir(parents=True,exist_ok=True)
    inputs, report, arrays = load(recompute)
    with plt.rc_context(STYLE):
        fig = draw(*inputs)
        try:
            path = save(fig,out,STEM,cmyk)
        finally:
            plt.close(fig)
    np.savez_compressed(out/"data"/DATA.name,**arrays)
    (out/"data"/DATA.with_suffix(".json").name).write_text(
        json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return path, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true", help="Rebuild the 30 PCs and refit all five maps.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    pdf, report = main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute)
    print(pdf)
    print(json.dumps(report, indent=2))
