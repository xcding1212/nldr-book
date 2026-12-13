"""Figure 7.4: Isomap recovery on a cylindrical strip with an open seam."""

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
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform

NAVY = "#17365D"
INK = "#2F475E"
GROUP_COLORS = ("#B1BFC7", "#007F86", "#CA7819", "#344F88")
WIDTH, HEIGHT = 334, 346
SEED = 20261020
NEIGHBORS = (8, 48)


def build_knn_graph(points: np.ndarray, n_neighbors: int = 8) -> list[dict[int, float]]:
    """Build a symmetric weighted k-nearest-neighbor graph."""
    differences = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(differences**2, axis=2))
    graph: list[dict[int, float]] = [dict() for _ in range(len(points))]

    for index in range(len(points)):
        neighbors = np.argsort(distances[index])[1 : n_neighbors + 1]
        for neighbor in neighbors:
            weight = float(distances[index, neighbor])
            graph[index][int(neighbor)] = weight
            graph[int(neighbor)][index] = weight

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


def make_data():
    """Fit the two graphs from observed coordinates, without using labels."""
    points, intrinsic, labels = clustered_sample()
    aligned, shortcuts, graph_errors, fit_errors = [], [], [], []
    for k in NEIGHBORS:
        graph = build_knn_graph(points, n_neighbors=k)
        embedding, distances = embed_graph(graph)
        aligned.append(rigid_align(embedding, intrinsic))
        # Use the known unrolled coordinates only after fitting the graph.
        shortcuts.append(sum(
            abs(intrinsic[i, 0] - intrinsic[j, 0]) > 2 * np.pi
            for i, neighbors in enumerate(graph) for j in neighbors if i < j
        ))
        errors = distance_errors(intrinsic, embedding, distances)
        graph_errors.append(errors["median_graph_error_percent"])
        fit_errors.append(errors["median_embedding_error_percent"])
    return {
        "points": points, "intrinsic": intrinsic, "labels": labels,
        "neighbors": np.asarray(NEIGHBORS), "aligned": np.stack(aligned),
        "cross_seam_edges": np.asarray(shortcuts),
        "median_graph_error_percent": np.asarray(graph_errors),
        "median_embedding_error_percent": np.asarray(fit_errors),
    }


def project_cylinder(points):
    """Orthographic view facing the gap, with the axis tilted on the page."""
    x, h, z = points.T
    angle, elevation, tilt = np.deg2rad([22.5, 52, 33])
    across = -x * np.sin(angle) - z * np.cos(angle)
    front = x * np.cos(angle) - z * np.sin(angle)
    up = h * np.cos(elevation) - front * np.sin(elevation)
    return np.column_stack((across * np.cos(tilt) + up * np.sin(tilt),
                            up * np.cos(tilt) - across * np.sin(tilt)))


def scatter_groups(ax, xy, labels, *, cylinder=False):
    for group, color in enumerate(GROUP_COLORS):
        diameter = (1.68 if cylinder else 1.83) if group == 0 else 2.54
        ax.scatter(*xy[labels == group].T, s=diameter**2, c=color,
                   linewidths=0, edgecolors="none", zorder=2 if group == 0 else 4)


def draw_cylinder(ax, points, labels):
    """Show only the physical boundaries of the observed strip, not graph links."""
    angle = np.linspace(0, 7 * np.pi / 4, 361)
    rims = [project_cylinder(np.column_stack((2*np.cos(angle), np.full_like(angle, h),
                                              2*np.sin(angle)))) for h in (-4.5, 4.5)]
    for rim in rims:
        ax.plot(*rim.T, lw=0.8, color="#8DA5B4", zorder=1)
    for index in (0, -1):
        edge = np.stack([rim[index] for rim in rims])
        ax.plot(*edge.T, color="#48657C", lw=1.05, solid_capstyle="round", zorder=3)
    xy = project_cylinder(points)
    scatter_groups(ax, xy, labels, cylinder=True)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(x=0.04, y=0.03)
    ax.set_axis_off()


def draw(example):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    reference = example["intrinsic"] - example["intrinsic"].mean(axis=0)
    x_max, y_max = 6.65, 6.0
    plot_width = 136
    plot_height = plot_width * y_max / x_max
    for index, k in enumerate((None, None, *example["neighbors"])):
        row, col = divmod(index, 2)
        x, y = 32 + col * 160, 49 + (1 - row) * 153
        ax = fig.add_axes([x / WIDTH, y / HEIGHT, plot_width / WIDTH, plot_height / HEIGHT])
        title_y = (y + plot_height + 10) / HEIGHT
        if index < 2:
            title = "Observed cylindrical strip" if index == 0 else "True intrinsic coordinates"
            fig.text((x + plot_width / 2) / WIDTH, title_y, title, color=NAVY,
                     fontsize=9.1, weight="bold", va="center", ha="center")
            if index == 0:
                draw_cylinder(ax, example["points"], example["labels"])
                continue
            coordinates = reference
        else:
            coordinates = example["aligned"][col]
            err = example["median_embedding_error_percent"][col]
            fig.text(x / WIDTH, title_y, rf"Isomap: $k = \mathbf{{{k}}}$",
                     color=NAVY, fontsize=9.1, weight="bold", va="center")
            fig.text((x + plot_width) / WIDTH, title_y,
                     rf"$E_Y = \mathbf{{{err:.1f}\%}}$",
                     color=INK, fontsize=8.65, ha="right", va="center")

        scatter_groups(ax, coordinates, example["labels"])
        ax.set(xlim=(-x_max, x_max), ylim=(-y_max, y_max), aspect="equal",
               xticks=[-5, 0, 5], yticks=[-4, 0, 4])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.62)
        ax.tick_params(colors=INK, length=2, width=0.62, pad=2.1, labelsize=7.75)
        ax.tick_params(axis="x", labelbottom=(row == 1))
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")

    fig.text(7 / WIDTH, (49 + plot_height / 2) / HEIGHT, "Height", rotation=90,
             color=INK, fontsize=8.7, ha="center", va="center", weight="semibold")
    fig.text(180 / WIDTH, 27.5 / HEIGHT, "Unrolled direction",
             color=INK, fontsize=8.7, ha="center", va="center", weight="semibold")
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, markeredgewidth=0,
                      markersize=5.6, label=name) for color, name in zip(
                          GROUP_COLORS, ("Background", "Group 1", "Group 2", "Group 3"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 9.5 / HEIGHT),
               ncol=4, labelcolor=INK, frameon=False, borderpad=0,
               columnspacing=1.9, handlelength=0.9, handletextpad=0.5,
               prop={"size": 8.4, "weight": "semibold"})
    return fig


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "cylindrical_strip.npz"


def inputs(recompute=False):
    if recompute or not REFERENCE.exists():
        return make_data()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def report(data):
    n = len(data["points"])
    return {
        "figure": "7.4", "seed": SEED, "n_points": n, "n_pairs": n * (n - 1) // 2,
        "group_counts_including_background": np.bincount(data["labels"]).tolist(),
        "fits": [
            {
                # embed_graph rejects any disconnected graph.
                "k": int(k), "components": 1,
                "cross_seam_edges": int(data["cross_seam_edges"][i]),
                "median_graph_error_percent": float(data["median_graph_error_percent"][i]),
                "median_embedding_error_percent": float(data["median_embedding_error_percent"][i]),
            }
            for i, k in enumerate(data["neighbors"])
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
    pdf = out / "isomap_clustered_embeddings.pdf"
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
    np.savez_compressed(out / "data/cylindrical_strip.npz", **data)
    (out / "data/cylindrical_strip.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Regenerate the strip and fit Isomap at k=8 and k=48.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
