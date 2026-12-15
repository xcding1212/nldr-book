"""Figure 11.1: UMAP on the Swiss roll, varying one parameter at a time.

Use the original Chapter 11 coordinates unless --recompute is requested.
"""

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
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

REFERENCE = Path(__file__).resolve().parent / "data" / "swiss_roll_umap.npz"
NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 354
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
MAIN_SETTINGS = ((30, 0.1), (100, 0.1), (30, 0.5))
FIT_SETTINGS = dict(
    n_epochs=1000, learning_rate=1.0, negative_sample_rate=5,
    repulsion_strength=1.0, spread=1.0, local_connectivity=1.0,
    set_op_mix_ratio=1.0, metric="euclidean", n_jobs=1,
)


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


def swiss_sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points, parameters, _, _, _ = make_swiss_roll_grid()
    t, h = parameters.T
    s = 0.5 * (t * np.sqrt(1 + t*t) + np.arcsinh(t))
    return points, np.column_stack((s, h)), t


def neighborhood_retention(reference: np.ndarray, coordinates: np.ndarray, m: int = 10) -> float:
    """Uniform average overlap with reference m-NN sets, not a fit criterion."""
    if len(reference) != len(coordinates) or not 1 <= m < len(reference):
        raise ValueError("Matched observations and 1 <= m < n are required.")
    sets = []
    for sample in (reference, coordinates):
        distances = squareform(pdist(sample))
        np.fill_diagonal(distances, np.inf)
        sets.append(np.argsort(distances, axis=1, kind="stable")[:, :m])
    return float(np.mean([len(np.intersect1d(a, b)) / m for a, b in zip(*sets)]))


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


def fit_example(points, reference, k=30, min_dist=0.1, seed=0, init="pca", dimension=2):
    from umap import UMAP

    if not np.isfinite(min_dist) or not 0 <= min_dist <= FIT_SETTINGS["spread"]:
        raise ValueError("Require 0 <= min_dist <= spread.")
    if dimension not in (1, 2, 3):
        raise ValueError("These examples support dimensions 1, 2, and 3.")
    graph = membership_graph(points, k)
    initial = pca_initialization(points, dimension) if init == "pca" else init
    if isinstance(initial, str) and initial not in ("random", "spectral"):
        raise ValueError("Initialization must be pca, random, or spectral.")
    model = UMAP(
        n_neighbors=k, min_dist=min_dist, n_components=dimension, init=initial,
        random_state=seed, transform_seed=seed, force_approximation_algorithm=True,
        precomputed_knn=(graph["indices"].copy(), graph["distances"].copy(), None),
        **FIT_SETTINGS,
    )
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        y = model.fit_transform(np.asarray(points, dtype=np.float32))
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite UMAP coordinates; inspect graph and initialization.")
    # The layout can mutate the graph's data through a COO view during pruning.
    expected_used = graph["graph"].copy()
    threshold = expected_used.data.max() / FIT_SETTINGS["n_epochs"]
    expected_used.data[expected_used.data < threshold] = 0
    expected_used.eliminate_zeros()
    original_difference = model.graph_ - graph["graph"]
    pruned_difference = model.graph_ - expected_used
    original_error = float(np.max(np.abs(original_difference.data))) if original_difference.nnz else 0.0
    pruned_error = float(np.max(np.abs(pruned_difference.data))) if pruned_difference.nnz else 0.0
    discrepancy = original_difference if original_error <= pruned_error else pruned_difference
    graph_error = float(np.max(np.abs(discrepancy.data))) if discrepancy.nnz else 0.0
    if graph_error > 2e-6:
        raise ArithmeticError(f"Input graph mismatch: {graph_error}")
    # This matches the weak-edge pruning in simplicial_set_embedding.
    used = model.graph_.copy()
    used.data[used.data < used.data.max() / FIT_SETTINGS["n_epochs"]] = 0
    used.eliminate_zeros()
    y = y.astype(float)
    y -= y.mean(axis=0)
    metrics = dict(
        n=len(points), n_neighbors=k, min_dist=min_dist, seed=seed,
        initialization=init, dimension=dimension, a=float(model._a), b=float(model._b),
        graph_components=graph["components"],
        used_graph_components=int(connected_components(used, directed=False, return_labels=False)),
        undirected_edges=int(graph["graph"].nnz // 2), used_edges=int(used.nnz // 2),
        graph_agreement_max_error=graph_error, max_scale_mass_error=graph["mass_error"],
        sigma_range=[float(graph["sigmas"].min()), float(graph["sigmas"].max())],
        rho_range=[float(graph["rhos"].min()), float(graph["rhos"].max())],
        input_retention={str(m): neighborhood_retention(points, y, m) for m in (5, 10, 15)},
        intrinsic_retention={str(m): neighborhood_retention(reference, y, m) for m in (5, 10, 15)},
        minimum_fitted_distance=float(pdist(y).min()),
        warnings=sorted(set(str(w.message) for w in caught)),
    )
    return dict(coordinates=y, metrics=metrics)


def make_data(recompute=False):
    if not recompute and REFERENCE.is_file():
        with np.load(REFERENCE, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    points, intrinsic, t = swiss_sample()
    embeddings = np.stack([fit_example(points, intrinsic, k, m)["coordinates"]
                           for k, m in MAIN_SETTINGS])
    return dict(
        points=points, intrinsic=intrinsic, t=t, initial=pca_initialization(points),
        n_neighbors=np.array([k for k, _ in MAIN_SETTINGS]),
        min_dist=np.array([m for _, m in MAIN_SETTINGS]),
        embeddings=embeddings,
        r10_z=np.array([neighborhood_retention(intrinsic, y) for y in embeddings]),
        r10_x=np.array([neighborhood_retention(points, y) for y in embeddings]),
    )


def project_roll(points, tilt=19, direction=35, rotation=12):
    """Orthographic camera slightly off the roll axis; no change to UMAP inputs."""
    tilt, direction, rotation = np.radians([tilt, direction, rotation])
    x, h, z = points.T
    u = np.cos(rotation) * x - np.sin(rotation) * z
    v = np.sin(rotation) * x + np.cos(rotation) * z
    along = np.cos(direction) * u + np.sin(direction) * v
    across = -np.sin(direction) * u + np.cos(direction) * v
    depth = np.cos(tilt) * h - np.sin(tilt) * along
    along = np.cos(tilt) * along + np.sin(tilt) * h
    xy = np.column_stack((np.cos(direction) * along - np.sin(direction) * across,
                          np.sin(direction) * along + np.cos(direction) * across))
    return xy, np.argsort(depth)


def draw_roll(ax, points, t, colors):
    """A light guide follows the known generating surface, not graph edges."""
    xy, order = project_roll(points)
    turns = np.linspace(t.min(), t.max(), 320)
    rims = []
    for h in (points[:, 1].min(), points[:, 1].max()):
        edge = np.column_stack((turns * np.cos(turns), np.full_like(turns, h),
                                turns * np.sin(turns)))
        rims.append(project_roll(edge)[0])
    lower, upper = rims
    patches = np.stack((lower[:-1], lower[1:], upper[1:], upper[:-1]), axis=1)
    shade = plt.get_cmap("viridis")(np.linspace(0, 1, len(patches)))[:, :3]
    ax.add_collection(PolyCollection(patches, facecolor=0.88 + 0.12 * shade,
                                     edgecolor="face", linewidths=0.15, antialiased=False, zorder=0))
    for line, alpha in zip(rims, (0.39, 0.80)):
        ax.plot(*line.T, color="#7097A5", lw=0.60, alpha=alpha, zorder=1)
    ax.scatter(*xy[order].T, c=colors[order], s=2.25**2, linewidths=0, zorder=2)
    ax.margins(0.025)
    ax.set_aspect("equal")
    ax.set_axis_off()


def draw(data):
    """Equal units within each view. Independent UMAP windows, no post-fit scaling."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    t = data["t"]
    colors = plt.get_cmap("viridis")(plt.Normalize(t.min(), t.max())(t))
    side = 131
    for i in range(4):
        row, col = divmod(i, 2)
        x, y = (35 if col == 0 else 198), (203 if row == 0 else 27)
        title_y = (y + side + 10) / HEIGHT
        if i == 0:
            ax = fig.add_axes([12 / WIDTH, y / HEIGHT, 149 / WIDTH, side / HEIGHT])
            fig.text(86.5 / WIDTH, title_y, "Observed Swiss roll", ha="center",
                     va="center", color=NAVY, weight="bold", fontsize=9.3)
            draw_roll(ax, data["points"], t, colors)
            continue

        ax = fig.add_axes([x / WIDTH, y / HEIGHT, side / WIDTH, side / HEIGHT])
        k, m = data["n_neighbors"][i-1], data["min_dist"][i-1]
        score = data["r10_z"][i-1]
        label_x = x - (19 if k == 100 else 12)
        fig.text(label_x / WIDTH, title_y,
                 rf"$k=\mathbf{{{k}}},\ m=\mathbf{{{m:g}}}$",
                 color=NAVY, va="center", fontsize=9.05)
        fig.text((x + side + 1) / WIDTH, title_y, rf"$R_{{10}}(Z)=\mathbf{{{score:.3f}}}$",
                 color=INK, ha="right", va="center", fontsize=8.45)
        xy = data["embeddings"][i-1]
        ax.scatter(*xy.T, c=colors, s=2.55**2, edgecolors="none", linewidths=0)
        radius = 1.08 * np.abs(xy).max()
        tick = (3, 2, 4)[i-1]
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius),
               xticks=[-tick, 0, tick], yticks=[-tick, 0, tick], aspect="equal")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.65)
        ax.tick_params(colors=INK, length=2, width=0.65, pad=2.1, labelsize=7.9)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.set_xlabel("UMAP 1", weight="bold", fontsize=8.5, color=INK, labelpad=2)
        ax.set_ylabel("UMAP 2", weight="bold", fontsize=8.5, color=INK, labelpad=1.6)
    return fig


def report(data):
    summary = {key: data[key].tolist() for key in ("n_neighbors", "min_dist", "r10_z", "r10_x")}
    summary.update(figure="11.1", n=len(data["points"]), seed=0, initialization="pca",
                   settings=FIT_SETTINGS)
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
    data = make_data(recompute)
    pdf = out / "umap_swiss_embeddings.pdf"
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
    np.savez_compressed(out / "data/swiss_roll_umap.npz", **data)
    (out / "data/swiss_roll_umap.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Generate the Swiss roll and refit all three UMAP settings.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
