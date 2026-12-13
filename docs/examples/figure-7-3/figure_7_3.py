"""Figure 7.3: Isomap embeddings on the noiseless Swiss roll of Figure 7.2."""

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
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform


NAVY = "#17365D"
INK = "#2F475E"
RADII = (3.85, 4.50, 7.00)
WIDTH, HEIGHT = 334, 174


def make_swiss_roll_grid(
    n_turn_coordinates: int = 42,
    n_heights: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a regular Swiss-roll grid and its intrinsic coordinates."""
    lower_turn, upper_turn = 1.6 * np.pi, 5.8 * np.pi
    dense_turns = np.linspace(lower_turn, upper_turn, 10_000)
    # Sample uniformly along the rolled direction, not uniformly in angle.
    arc_lengths = 0.5 * (
        dense_turns * np.sqrt(1.0 + dense_turns**2) + np.arcsinh(dense_turns)
    )
    turns = np.interp(
        np.linspace(arc_lengths[0], arc_lengths[-1], n_turn_coordinates),
        arc_lengths,
        dense_turns,
    )
    # Nine equally spaced height levels include h = 0.
    heights = np.linspace(-7.2, 7.2, n_heights)
    turn_grid, height_grid = np.meshgrid(turns, heights, indexing="ij")

    points = np.column_stack(
        (
            turn_grid.ravel() * np.cos(turn_grid.ravel()),
            height_grid.ravel(),
            turn_grid.ravel() * np.sin(turn_grid.ravel()),
        )
    )
    intrinsic = np.column_stack((turn_grid.ravel(), height_grid.ravel()))
    return points, intrinsic, turns, heights, turn_grid


def build_radius_graph(points: np.ndarray, radius: float = 3.85) -> list[dict[int, float]]:
    """Build a symmetric weighted radius graph at a local distance scale."""
    differences = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(differences**2, axis=2))
    graph: list[dict[int, float]] = [dict() for _ in range(len(points))]

    for left in range(len(points)):
        for right in range(left + 1, len(points)):
            if distances[left, right] <= radius:
                weight = float(distances[left, right])
                graph[left][right] = weight
                graph[right][left] = weight

    return graph


def graph_matrix(graph: list[dict[int, float]]) -> csr_matrix:
    """Convert the existing symmetric adjacency-list convention to CSR."""
    rows, cols, weights = [], [], []
    for i, neighbors in enumerate(graph):
        for j, weight in neighbors.items():
            rows.append(i)
            cols.append(j)
            weights.append(weight)
    return csr_matrix((weights, (rows, cols)), shape=(len(graph), len(graph)))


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


def embed_graph(graph: list[dict[int, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute standard Isomap, refusing to repair disconnected graphs."""
    adjacency = graph_matrix(graph)
    count = connected_components(adjacency, directed=False, return_labels=False)
    if count != 1:
        raise ValueError(f"Graph has {count} components; no joint Isomap embedding.")
    distances = shortest_path(adjacency, directed=False, method="D")
    # Opposite traversals can differ by roundoff on weighted paths.
    distances = 0.5 * (distances + distances.T)
    np.fill_diagonal(distances, 0.0)
    return classical_mds(distances), distances


def rigid_align(coordinates: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Align for display by translation and an orthogonal map, never scaling."""
    centered = coordinates - coordinates.mean(axis=0)
    target = reference - reference.mean(axis=0)
    left, _, right = np.linalg.svd(centered.T @ target)
    return centered @ (left @ right)


def distance_errors(
    intrinsic: np.ndarray, embedding: np.ndarray, graph_distances: np.ndarray
) -> dict[str, float]:
    """Report E_G and E_Y over distinct unordered pairs, as in the chapter."""
    truth = pdist(intrinsic)
    if np.any(truth == 0):
        raise ValueError("Distinct sample points must have positive true distance.")
    return {
        "median_graph_error_percent": float(
            100 * np.median(np.abs(squareform(graph_distances) - truth) / truth)
        ),
        "median_embedding_error_percent": float(
            100 * np.median(np.abs(pdist(embedding) - truth) / truth)
        ),
    }


def make_data() -> dict:
    """Use exactly the 378 observations in the existing radius-graph example."""
    points, parameters, _, _, _ = make_swiss_roll_grid()
    t, h = parameters.T
    s = 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t))
    intrinsic = np.column_stack((s, h))
    aligned, graph_errors, fit_errors = [], [], []
    for radius in RADII:
        embedding, distances = embed_graph(build_radius_graph(points, radius))
        aligned.append(rigid_align(embedding, intrinsic))
        errors = distance_errors(intrinsic, embedding, distances)
        graph_errors.append(errors["median_graph_error_percent"])
        fit_errors.append(errors["median_embedding_error_percent"])
    return {
        "points": points, "t": t, "intrinsic": intrinsic, "radii": np.asarray(RADII),
        "aligned": np.stack(aligned),
        "median_graph_error_percent": np.asarray(graph_errors),
        "median_error_percent": np.asarray(fit_errors),
    }


def draw(example):
    """Draw a common-scale 2-by-2 comparison, in reading order."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    reference = example["intrinsic"] - example["intrinsic"].mean(axis=0)
    x_max, y_max = 86, 30
    left, gap, plot_width = 35, 13, 141
    plot_height = plot_width * y_max / x_max
    bottom, step = 28, 77
    for i, radius in enumerate((None, *example["radii"])):
        row, col = divmod(i, 2)
        x = left + col * (plot_width + gap)
        y = bottom + (1 - row) * step
        ax = fig.add_axes([x / WIDTH, y / HEIGHT, plot_width / WIDTH, plot_height / HEIGHT])
        heading_y = (y + plot_height + 10) / HEIGHT
        if radius is None:
            coordinates = reference
            title = "True intrinsic coordinates"
        else:
            coordinates = example["aligned"][i - 1]
            title = rf"Isomap: $\varepsilon = \mathbf{{{radius:.2f}}}$"
            err = example["median_error_percent"][i - 1]
            fig.text((x + plot_width) / WIDTH, heading_y,
                     rf"$E_Y = \mathbf{{{err:.1f}\%}}$",
                     color=INK, ha="right", va="center", fontsize=8.65)
        fig.text(x / WIDTH, heading_y, title, color=NAVY, fontsize=9.1,
                 weight="bold", ha="left", va="center")
        # Keep the marker diameter below the projected grid spacing.
        ax.scatter(*coordinates.T, c=example["t"], cmap="viridis",
                   s=1.25**2, linewidths=0, edgecolors="none")
        ax.set(xlim=(-x_max, x_max), ylim=(-y_max, y_max), aspect="equal",
               xticks=[-60, 0, 60], yticks=[-20, 0, 20])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.62)
        ax.tick_params(colors=INK, length=2.0, width=0.62, pad=2.1, labelsize=7.75)
        ax.tick_params(axis="x", labelbottom=(row == 1))
        ax.tick_params(axis="y", labelleft=(col == 0))
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")

    midpoint = bottom + (step + plot_height) / 2
    fig.text(6.6 / WIDTH, midpoint / HEIGHT, "Height direction", rotation=90,
             color=INK, fontsize=8.7, ha="center", va="center", weight="semibold")
    fig.text((left + plot_width + gap / 2) / WIDTH, 6.3 / HEIGHT, "Arc-length direction",
             color=INK, fontsize=8.7, ha="center", va="center", weight="semibold")
    return fig


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "swiss_roll_embeddings.npz"


def inputs(recompute=False):
    if recompute or not REFERENCE.exists():
        return make_data()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def report(data):
    n = len(data["points"])
    return {
        "figure": "7.3", "construction": "Deterministic Swiss-roll grid",
        "n_points": n, "n_pairs": n * (n - 1) // 2, "dimension": 2,
        "fits": [
            {
                "radius": float(radius),
                "median_graph_error_percent": float(data["median_graph_error_percent"][i]),
                "median_embedding_error_percent": float(data["median_error_percent"][i]),
            }
            for i, radius in enumerate(data["radii"])
        ],
        "array_shapes": {k: list(v.shape) for k, v in data.items()},
    }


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
    pdf = out / "isomap_swiss_roll_embeddings.pdf"
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42}):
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
    np.savez_compressed(out / "data/swiss_roll_embeddings.npz", **data)
    (out / "data/swiss_roll_embeddings.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Rebuild the Swiss roll and fit Isomap at all three radii.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
