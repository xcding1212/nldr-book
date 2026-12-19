"""Figure 14.5: the Stanford Bunny and five two-dimensional embeddings.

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

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import dijkstra, connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "bunny_comparison_5.npz"
STEM = "comparison_bunny_embeddings_1"
SEED, N, Q = 20261022, 2000, 24
WIDTH, HEIGHT = 334, 224
NAVY, INK = "#17365D", "#2F475E"
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans", "pdf.fonttype":42}
PANELS = (
    ("mesh", "Stanford Bunny"), ("PCA", "PCA"), ("CMDS", "Classical MDS"),
    ("Isomap", "Isomap"), ("LLE", "LLE"), ("LE", "Laplacian eigenmaps"),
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
    return dict(figure="14.5", n=N, central_scale=Q, sample_seed=SEED, fit_seed=0,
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
