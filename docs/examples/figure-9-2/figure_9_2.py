"""Figure 9.2: three edge weightings on a clustered cylindrical strip."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

NAVY, INK = "#17365D", "#2F475E"
GROUP_COLORS = ("#B1BFC7", "#007F86", "#CA7819", "#344F88")
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
WIDTH, HEIGHT = 334, 368
SEED = 20261020
NAMES = ("Binary", "Global Gaussian", "Local Gaussian")
KERNELS = ("binary", "gaussian", "local")
K = 8


def clustered_sample(seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three dense groups plus a sparse lattice on an open cylindrical strip."""
    rng = np.random.default_rng(seed)
    width = 3.5 * np.pi
    u, h = np.meshgrid(np.linspace(0, width, 23), np.linspace(-4.5, 4.5, 19))
    intrinsic = [np.column_stack((u.ravel(), h.ravel()))]
    labels = [np.zeros(u.size, dtype=int)]
    for label, center in enumerate(((1.3, -2), (5.5, 2), (9.7, -2)), start=1):
        accepted = []
        while sum(len(batch) for batch in accepted) < 120:
            candidates = rng.normal(center, (0.50, 0.45), size=(240, 2))
            keep = (
                (candidates[:, 0] > 0) & (candidates[:, 0] < width)
                & (np.abs(candidates[:, 1]) < 4.5)
            )
            accepted.append(candidates[keep])
        intrinsic.append(np.concatenate(accepted)[:120])
        labels.append(np.full(120, label, dtype=int))
    intrinsic = np.concatenate(intrinsic)
    labels = np.concatenate(labels)
    u, h = intrinsic.T
    points = np.column_stack((2 * np.cos(u / 2), h, 2 * np.sin(u / 2)))
    return points, intrinsic, labels


def affinity_matrix(
    points: np.ndarray, *, k: int | None = None, radius: float | None = None,
    bandwidth: float | None = 1.0, symmetrization: str = "union",
    kernel: str = "gaussian", local_neighbors: int = 7, scale: float = 1.0,
) -> csr_matrix:
    """Build affinities; local scaling uses exp(-r^2/(scale^2 rho_i rho_j)).

    bandwidth is sigma for Gaussian, h for exponential/compact, and unused
    for binary/local weights. None retains the original binary-weight API.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Input must be a finite n by p matrix with n >= 3.")
    if (k is None) == (radius is None):
        raise ValueError("Specify exactly one of k and radius.")
    n = len(points)
    distances = squareform(pdist(points))
    if k is not None:
        if not isinstance(k, (int, np.integer)) or not 1 <= k < n:
            raise ValueError("k must be an integer between 1 and n-1.")
        if symmetrization not in ("union", "mutual"):
            raise ValueError("Use union or mutual symmetrization.")
        selection = distances.copy()
        np.fill_diagonal(selection, np.inf)
        indices = np.argsort(selection, axis=1, kind="stable")[:, :k]
        directed = np.zeros((n, n), dtype=bool)
        directed[np.arange(n)[:, None], indices] = True
        support = directed | directed.T if symmetrization == "union" else directed & directed.T
    else:
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Radius must be strictly positive.")
        support = distances <= radius
    np.fill_diagonal(support, False)
    if kernel not in ("binary", "gaussian", "local", "exponential", "compact"):
        raise ValueError("Unknown affinity kernel.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Local scale multiplier must be strictly positive.")
    if bandwidth is None and kernel == "gaussian":
        kernel = "binary"
    if kernel == "binary":
        values = np.ones(int(support.sum()))
    elif kernel == "local":
        if not isinstance(local_neighbors, (int, np.integer)) or not 1 <= local_neighbors < n:
            raise ValueError("Local neighbor count must be an integer between 1 and n-1.")
        selection = distances.copy()
        np.fill_diagonal(selection, np.inf)
        radii = np.sort(selection, axis=1)[:, local_neighbors - 1]
        if np.any(radii <= 0):
            raise ValueError("Local scales must be positive; investigate duplicate observations.")
        rows, columns = np.where(support)
        values = np.exp(-distances[support]**2 / (scale**2 * radii[rows] * radii[columns]))
    else:
        if bandwidth is None or not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("Bandwidth must be strictly positive.")
        scaled = distances[support] / bandwidth
        if kernel == "gaussian":
            values = np.exp(-0.5 * scaled**2)
        elif kernel == "exponential":
            values = np.exp(-scaled)
        else:
            values = np.maximum(1 - scaled**2, 0)
    if kernel != "compact" and np.any(values == 0):
        raise ValueError("Affinity underflow; enlarge bandwidth rather than silently remove edges.")
    rows, columns = np.where(support)
    result = csr_matrix((values, (rows, columns)), shape=(n, n))
    result.eliminate_zeros()
    return result


def neighborhood_retention(reference: np.ndarray, coordinates: np.ndarray, m: int = 10) -> float:
    """Uniform average overlap with true intrinsic m-NN sets, not a fit criterion."""
    if len(reference) != len(coordinates) or not 1 <= m < len(reference):
        raise ValueError("Matched observations and 1 <= m < n are required.")
    sets = []
    for sample in (reference, coordinates):
        distances = squareform(pdist(sample))
        np.fill_diagonal(distances, np.inf)
        sets.append(np.argsort(distances, axis=1, kind="stable")[:, :m])
    return float(np.mean([len(np.intersect1d(a, b)) / m for a, b in zip(*sets)]))


def weighted_reference(coordinates: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Center and whiten a known reference in the graph's degree measure."""
    centered = coordinates - probabilities @ coordinates
    covariance = centered.T @ (probabilities[:, None] * centered)
    values, vectors = eigh(covariance)
    if values.min() <= np.finfo(float).eps * values.max():
        raise ValueError("Reference must have full weighted column rank.")
    return centered @ (vectors @ np.diag(values**-0.5) @ vectors.T)


def align_weighted(
    coordinates: np.ndarray, reference: np.ndarray, probabilities: np.ndarray,
) -> np.ndarray:
    """Weighted orthogonal alignment, without extra scaling or shearing."""
    left, _, right = np.linalg.svd(coordinates.T @ (probabilities[:, None] * reference))
    return coordinates @ (left @ right)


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


def fit_eigenmaps(
    points: np.ndarray, k: int = 8, bandwidth: float | None = 1.0, dimension: int = 2,
    reference: np.ndarray | None = None,
    *, kernel: str = "gaussian", local_neighbors: int = 7, scale: float = 1.0,
) -> dict:
    result = fit_affinities(affinity_matrix(
        points, k=k, bandwidth=bandwidth, kernel=kernel,
        local_neighbors=local_neighbors, scale=scale,
    ), dimension)
    result["metrics"].update({
        "k": k, "bandwidth": bandwidth if kernel not in ("binary", "local") else None,
        "symmetrization": "union",
        "kernel": "binary" if kernel == "gaussian" and bandwidth is None else kernel,
        "local_neighbors": local_neighbors if kernel == "local" else None,
        "scale": scale if kernel == "local" else None,
    })
    if reference is not None:
        benchmark = weighted_reference(reference, result["probabilities"])
        if benchmark.shape != result["coordinates"].shape:
            raise ValueError("Reference and embedding dimensions must agree.")
        result["coordinates"] = align_weighted(result["coordinates"], benchmark,
                                                result["probabilities"])
        result["reference"] = benchmark
        result["metrics"]["weighted_reference_discrepancy"] = float(np.sqrt(np.sum(
            result["probabilities"][:, None] * (result["coordinates"] - benchmark)**2
        ) / dimension))
        result["metrics"]["intrinsic_neighbor_retention"] = {
            str(m): neighborhood_retention(reference, result["coordinates"], m)
            for m in (5, 10, 15)
        }
    return result


def make_data():
    """Keep graph support fixed and use each graph's own measure for alignment."""
    points, intrinsic, labels = clustered_sample()
    fixed = affinity_matrix(points, k=K, kernel="binary").toarray() > 0
    edge_lengths = squareform(pdist(points))[np.triu(fixed, 1)]
    sigma = float(np.median(edge_lengths) / np.sqrt(2))
    fits = [fit_eigenmaps(points, k=K, bandwidth=sigma, kernel=kernel,
                          local_neighbors=7, scale=1.0, reference=intrinsic)
            for kernel in KERNELS]
    for fit in fits:
        if not np.array_equal(fit["affinities"].toarray() > 0, fixed):
            raise ValueError("The three methods must use exactly the same edges.")

    refs = np.stack([fit["reference"] for fit in fits])
    aligned = np.stack([fit["coordinates"] for fit in fits])
    return {
        "points": points, "intrinsic": intrinsic, "labels": labels,
        "weighted_references": refs, "aligned": aligned,
        "probabilities": np.stack([fit["probabilities"] for fit in fits]),
        "eigenvalues": np.stack([fit["eigenvalues"] for fit in fits]),
        "k": np.array(K), "edges": np.array(len(edge_lengths)), "sigma": np.array(sigma),
        "r10": np.array([fit["metrics"]["intrinsic_neighbor_retention"]["10"]
                         for fit in fits]),
        "degree_ratios": np.array([fit["metrics"]["degree_ratio"] for fit in fits]),
        "within_group_means": np.array([
            np.concatenate([pdist(x[labels == g]) for g in (1, 2, 3)]).mean()
            for x in aligned
        ]),
    }


def draw(data):
    """Only the binary degree-weighted reference is displayed."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    x_max, y_max = 2.20, 2.17
    width, gap, left, bottom = 140, 16, 32, 49
    height = width * y_max / x_max
    step = height + 24
    labels = data["labels"]
    for i, coords in enumerate((data["weighted_references"][0], *data["aligned"])):
        row, col = divmod(i, 2)
        x, y = left + col * (width + gap), bottom + (1 - row) * step
        ax = fig.add_axes([x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT])
        heading_y = (y + height + 10) / HEIGHT
        if i == 0:
            fig.text((x + width / 2) / WIDTH, heading_y, "Normalized reference",
                     color=NAVY, fontsize=9.3, weight="bold", ha="center", va="center")
        else:
            retention = data["r10"][i - 1]
            fig.text(x / WIDTH, heading_y, NAMES[i - 1],
                     color=NAVY, weight="bold", fontsize=9.1, va="center")
            fig.text((x + width) / WIDTH, heading_y,
                     rf"$R_{{10}}=\mathbf{{{retention:.3f}}}$",
                     color=INK, ha="right", va="center", fontsize=8.7)
        for group, color in enumerate(GROUP_COLORS):
            ax.scatter(*coords[labels == group].T, color=color,
                       s=(1.94 if group == 0 else 2.55)**2,
                       alpha=0.82 if group == 0 else 0.9,
                       edgecolors="none", linewidths=0, zorder=2 if group == 0 else 3)
        ax.set(xlim=(-x_max, x_max), ylim=(-y_max, y_max), aspect="equal",
               xticks=[-2, 0, 2], yticks=[-2, 0, 2])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.65)
        ax.tick_params(colors=INK, length=2, width=0.65, pad=2.3, labelsize=8)
        ax.tick_params(axis="x", labelbottom=(row == 1))
        ax.tick_params(axis="y", labelleft=(col == 0))
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
    fig.text(7 / WIDTH, (bottom + (height + step) / 2) / HEIGHT, "Coordinate 2",
             rotation=90, ha="center", va="center", weight="bold", fontsize=9, color=INK)
    fig.text((left + width + gap / 2) / WIDTH, 27.5 / HEIGHT, "Coordinate 1",
             ha="center", va="center", weight="bold", fontsize=9, color=INK)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=5.6,
                      markeredgewidth=0, color=color, label=label)
               for color, label in zip(GROUP_COLORS, ("Grid points", "Group 1", "Group 2", "Group 3"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 9.5 / HEIGHT),
               ncol=4, frameon=False, fontsize=8.5, handlelength=0.9, handletextpad=0.4,
               columnspacing=1.65, labelcolor=INK, borderaxespad=0, borderpad=0)
    return fig


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "cylindrical_strip_eigenmaps.npz"


def inputs(recompute=False):
    if recompute or not REFERENCE.exists():
        return make_data()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def report(data):
    summary = {key: data[key].tolist() for key in
               ("k", "edges", "sigma", "r10", "eigenvalues", "degree_ratios", "within_group_means")}
    summary["figure"] = "9.2"
    summary["seed"] = SEED
    summary["group_counts_including_grid"] = np.bincount(data["labels"]).tolist()
    summary["n_points"] = len(data["points"])
    summary["panels"] = ["Binary degree-weighted reference", *NAMES]
    summary["array_shapes"] = {key: list(value.shape) for key, value in data.items()}
    return summary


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
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    data = inputs(recompute)
    pdf = out / "eigenmaps_clusters_embeddings.pdf"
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
            fig.savefig(pdf.with_suffix(".png"), dpi=320)
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data/cylindrical_strip_eigenmaps.npz", **data)
    (out / "data/cylindrical_strip_eigenmaps.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Regenerate the cylindrical strip and refit all three Laplacian Eigenmaps.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
