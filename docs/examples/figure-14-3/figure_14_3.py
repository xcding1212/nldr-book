"""Figure 14.3: Swiss roll with a sampling gap using the five prespecified fits."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "hole_comparison_3.npz"
STEM = "comparison_hole_embeddings_1"
WIDTH, HEIGHT = 334, 234
NAVY, INK = "#17365D", "#2F475E"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
PANELS = (
    ("truth", "Intrinsic reference"), ("PCA", "PCA"), ("CMDS", "Classical MDS"),
    ("Isomap", "Isomap"), ("LLE", "LLE"), ("LE", "Laplacian eigenmaps"),
)


def simulate_roll(n=600, seed=20261022):
    """Draw from the unrolled sheet outside the rectangular gap, then roll and rotate."""
    grid = np.linspace(1.5 * np.pi, 3.5 * np.pi, 20000)
    arc = 0.5 * (grid * np.sqrt(1 + grid**2) + np.arcsinh(grid))
    rng = np.random.default_rng(seed)
    batches = []
    while sum(len(batch) for batch in batches) < n:
        pairs = rng.uniform(size=(n, 2))
        u0, v0 = pairs.T
        inside = (0.35 < u0) & (u0 < 0.65) & (0.30 < v0) & (v0 < 0.70)
        batches.append(pairs[~inside])
    u = np.concatenate(batches)[:n]
    s, h = (arc[-1] - arc[0]) * u[:, 0], 30 * (u[:, 1] - 0.5)
    t = np.interp(s + arc[0], arc, grid)
    clean = np.column_stack((t * np.cos(t), h, t * np.sin(t)))
    rotation = np.linalg.qr(np.random.default_rng(seed + 100000).normal(size=(3, 3)))[0]
    return {"x": clean @ rotation.T, "truth": np.column_stack((s, h)), "t": t}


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


def fit(x, q=24):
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
    if recompute:
        with threadpool_limits(limits=1):
            data = simulate_roll()
            data.update(fit(data["x"]))
    else:
        with np.load(REFERENCE, allow_pickle=False) as archive:
            data = dict(archive)
    for key in ("x", "t", *(k for k, _ in PANELS)):
        shape = {"x": (600, 3), "t": (600,)}.get(key, (600, 2))
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid coordinates: {key}")
    np.testing.assert_allclose(np.linalg.norm(data["x"], axis=1),
                               np.hypot(data["t"], data["truth"][:, 1]), atol=1e-10)
    return data


def report(data):
    reference = ranked_geometry(data["truth"])
    scores = {}
    for key, name in PANELS[1:]:
        result = neighborhood_scores(reference, data[key])
        scores[name] = dict(T10=result["10"]["trustworthiness"],
                            C10=result["10"]["continuity"],
                            Q10=result["10"]["overlap"],
                            rho_D=result["distance_spearman"])
    return dict(figure="14.3", n=600, simulation_seed=20261022, fit_seed=0,
                reference="straight-line distance in unrolled arc length and height",
                gap_u=[0.35, 0.65], gap_v=[0.30, 0.70], central_scale=24, dimension=2,
                scores=scores)


def axes_at(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])


def draw(data):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
    norm = plt.Normalize(data["t"].min(), data["t"].max())
    axes, labels = {}, []
    for j, (key, title) in enumerate(PANELS):
        row, col = divmod(j, 3)
        cx = 56 + 111 * col
        base = 136 - row * 100
        labels.append(fig.text(cx / WIDTH, (base + 89) / HEIGHT, title,
                               ha="center", va="center", color=NAVY, weight="bold", size=8.55))
        ax = axes[key] = axes_at(fig, cx - 52, base, 104, 79)
        y = data[key]
        ax.scatter(*y.T, c=data["t"], norm=norm, cmap="viridis", s=3.55,
                   alpha=0.86, linewidths=0, edgecolors="none")
        if key == "truth":
            # The sampling rectangle is specified in normalized arc length and height.
            ends = np.pi * np.array([1.5, 3.5])
            arc = 0.5 * (ends * np.sqrt(1 + ends**2) + np.arcsinh(ends))
            length = arc[1] - arc[0]
            ax.add_patch(Rectangle((0.35 * length, -6), 0.30 * length, 12,
                                   fill=False, lw=0.72, ls=(0, (2.2, 1.5)),
                                   ec=INK, zorder=3))
        ax.set_aspect("equal", adjustable="box")
        ax.margins(0.04)
        ax.set_axis_off()

    cax = axes_at(fig, 73, 24, 188, 5.2)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax,
                       orientation="horizontal", ticks=np.arange(5, 11))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7.3, length=2, width=0.65, pad=1.1, colors=INK)
    plt.setp(bar.ax.get_xticklabels(), weight="bold")
    bar.set_label(r"Roll parameter $t$", weight="bold", fontsize=8, color=INK, labelpad=1.3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in labels:
        assert label.get_window_extent(renderer).width * 72 / fig.dpi < 108, label.get_text()
    for ax in axes.values():
        sx, sy = np.diag(ax.transData.get_matrix())[:2]
        assert np.isclose(sx, sy)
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
    data = make_data(recompute)
    pdf = out / (STEM + ".pdf")
    with plt.rc_context(STYLE):
        fig = draw(data)
        try:
            if cmyk:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    rgb = Path(temp) / "source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf)
            fig.savefig(pdf.with_suffix(".png"), dpi=300)
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data" / REFERENCE.name, **data)
    metrics = out / "data" / REFERENCE.with_suffix(".json").name
    metrics.write_text(json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Regenerate the Swiss roll and refit all five embeddings.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
