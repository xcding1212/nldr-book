"""Figure 12.3: full and graph-restricted Gaussian diffusion maps.

Keep self-affinities, the reference bandwidth, alpha, time and dimension fixed.
Coifman and Lafon (2006), Applied and Computational Harmonic Analysis 21, 5-30.
"""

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
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

REFERENCE = Path(__file__).resolve().parent / "data" / "swiss_roll_diffusion_support.npz"
NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 190
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
NEIGHBORS = 6
ALPHA, TIME, DIMENSION = 1.0, 1, 2
KERNEL_NAMES = ("gaussian", "exponential", "local", "compact")
PROFILES = ("full",) + KERNEL_NAMES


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


def profile_kernel(points, kind, *, neighbors, sigma, local_neighbors=7,
                   local_scale=1.0, compact_cutoff=None):
    """Four profiles on one union-kNN candidate graph, with diagonal ones.

    Gaussian and exponential equal exp(-1) at r=sqrt(2)*sigma. Compact
    cutoff is an independent parameter, not an equivalent bandwidth.
    """
    x = np.asarray(points, float)
    if kind not in KERNEL_NAMES:
        raise ValueError("Unknown kernel profile.")
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(local_scale) or local_scale <= 0:
        raise ValueError("Use positive finite scales.")
    distances = squareform(pdist(x))
    if not 1 <= neighbors < len(x):
        raise ValueError("The number of neighbors must be between 1 and n - 1.")
    # Select other observations first; restore self-affinities after the union.
    search = distances.copy()
    np.fill_diagonal(search, np.inf)
    order = np.argsort(search, axis=1, kind="stable")[:, :neighbors]
    directed = np.zeros_like(distances, dtype=bool)
    directed[np.arange(len(x))[:, None], order] = True
    support = directed | directed.T
    longest = float(distances[support].max())
    np.fill_diagonal(support, True)
    cutoff = float(1.1 * longest if compact_cutoff is None else compact_cutoff)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Compact cutoff must be finite and positive.")
    if isinstance(local_neighbors, bool) or not isinstance(local_neighbors, (int, np.integer)) or not 1 <= local_neighbors < len(x):
        raise ValueError("Use a feasible positive integer local neighbor rank.")
    radii = np.sort(search, axis=1)[:, local_neighbors - 1]
    if np.any(radii <= 0):
        raise ValueError("Local radii must be positive; inspect duplicate observations.")
    rows, columns = np.where(support)
    selected = distances[support]
    if kind == "gaussian":
        values = np.exp(-0.5 * (selected / sigma)**2)
    elif kind == "exponential":
        values = np.exp(-selected / (np.sqrt(2) * sigma))
    elif kind == "local":
        values = np.exp(-selected**2 / (local_scale**2 * radii[rows] * radii[columns]))
    else:
        values = np.maximum(1 - (selected / cutoff)**2, 0)
    if not np.isfinite(values).all() or (kind != "compact" and np.any(values == 0)):
        raise ValueError("Unresolved profile values; do not silently prune underflowed affinities.")
    kernel = np.zeros((len(x), len(x)))
    kernel[support] = values
    return dict(kernel=kernel, candidate_support=support,
                parameters=dict(neighbors=int(neighbors), local_neighbors=int(local_neighbors),
                                sigma=float(sigma), exponential_h=float(np.sqrt(2) * sigma),
                                local_scale=float(local_scale), compact_cutoff=cutoff,
                                longest_candidate_edge=longest,
                                local_radius_range=[float(radii.min()), float(radii.max())]))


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
    """Median nonself seventh-neighbor radius / sqrt(2), not a sparse graph."""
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


def make_data(recompute=False):
    """The first two fits form the figure. Keep the other profiles for comparison."""
    if not recompute and REFERENCE.is_file():
        with np.load(REFERENCE, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    points, intrinsic, t = swiss_sample()
    bandwidth = reference_bandwidth(points)
    full = gaussian_kernel(points, bandwidth)
    kernels = [full]
    for kind in KERNEL_NAMES:
        built = profile_kernel(points, kind, neighbors=NEIGHBORS, sigma=bandwidth)
        kernels.append(built["kernel"])
    support = kernels[1] > 0
    if not all(np.array_equal(k > 0, support) for k in kernels[2:]):
        raise ArithmeticError("The graph-restricted profiles must have the same support.")
    if not np.allclose(kernels[1], np.where(support, full, 0), atol=0, rtol=1e-13):
        raise ArithmeticError("Gaussian affinities changed on retained edges.")

    with threadpool_limits(limits=1):
        models = [diffusion_operator(kernel, ALPHA) for kernel in kernels]
    embeddings = np.stack([diffusion_coordinates(model, TIME, DIMENSION)
                           for model in models])
    values = np.stack([model["eigenvalues"] for model in models])
    energy = values ** (2 * TIME)
    return dict(
        points=points, intrinsic=intrinsic, t=t, bandwidth=np.array(bandwidth),
        edge_counts=np.array([np.count_nonzero(np.triu(k, 1)) for k in kernels]),
        edges=np.column_stack(np.where(np.triu(support, 1))),
        eigenvalues=values, embeddings=embeddings,
        stationary=np.stack([model["pi"] for model in models]),
        r10_z=np.array([neighborhood_retention(intrinsic, y) for y in embeddings]),
        r10_x=np.array([neighborhood_retention(points, y) for y in embeddings]),
        f_t2=energy[:, :DIMENSION].sum(axis=1) / energy.sum(axis=1),
    )


def draw(data):
    """Show the two Gaussian fits on common axes, without moving any observation."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    t = data["t"]
    colors = plt.get_cmap("viridis")(plt.Normalize(t.min(), t.max())(t))
    radius = 1.08 * np.max(np.abs(data["embeddings"][:2]))
    side, y = 126, 28
    titles = ("Full Gaussian", f"Gaussian on a {NEIGHBORS}-NN graph")
    for i, title in enumerate(titles):
        x = (38.5, 194)[i]
        center = (x + side / 2) / WIDTH
        ax = fig.add_axes([x / WIDTH, y / HEIGHT, side / WIDTH, side / HEIGHT])
        score, fraction = data["r10_z"][i], data["f_t2"][i]
        fig.text(center, (y + side + 24) / HEIGHT, title, ha="center",
                 va="center", color=NAVY, weight="bold", fontsize=9.3)
        fig.text(center, (y + side + 10) / HEIGHT,
                 rf"$R_{{10}}(Z)=\mathbf{{{score:.3f}}}\quad F_{{1,2}}=\mathbf{{{fraction:.3f}}}$",
                 color=INK, ha="center", va="center", fontsize=8.45)
        xy = data["embeddings"][i]
        ax.scatter(*xy.T, c=colors, s=4.15**2, edgecolors="none", linewidths=0)
        ticks = [-1.5, 0, 1.5]
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius),
               xticks=ticks, yticks=ticks, aspect="equal")
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter("{x:g}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.65)
        ax.tick_params(colors=INK, length=2, width=0.65, pad=2.1, labelsize=7.9)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.set_xlabel("Diffusion 1", weight="bold", fontsize=8.5, color=INK, labelpad=2)
        if i == 0:
            ax.set_ylabel("Diffusion 2", weight="bold", fontsize=8.5, color=INK, labelpad=1.8)
    return fig


def draw_profiles(data):
    """Compare the four kernels on fixed support, reflecting axes for display only."""
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 6.7), sharex=True, sharey=True,
                             layout="constrained")
    curves = data["embeddings"][1:]
    radius = 1.08 * np.max(np.abs(curves))
    titles = ("Global Gaussian", "Exponential", "Local Gaussian", "Compact support")
    for ax, title, xy in zip(axes.flat, titles, curves):
        # Fix the arbitrary eigenvector signs against the graph Gaussian.
        signs = np.where(np.sum(xy * curves[0], axis=0) < 0, -1, 1)
        ax.scatter(*(xy * signs).T, c=data["t"], cmap="viridis", s=22, linewidths=0)
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal",
               xticks=[-1.5, 0, 1.5], yticks=[-1.5, 0, 1.5])
        ax.set_title(title, color=NAVY, weight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F")
        ax.tick_params(colors=INK)
    fig.supxlabel("Diffusion 1", color=INK, weight="bold")
    fig.supylabel("Diffusion 2", color=INK, weight="bold")
    return fig


def report(data):
    fields = ("bandwidth", "edge_counts", "r10_z", "r10_x", "f_t2")
    summary = {key: data[key].tolist() for key in fields}
    summary.update(figure="12.3", n=len(data["points"]), dimension=DIMENSION,
                   alpha=ALPHA, time=TIME, neighbors=NEIGHBORS,
                   profiles=PROFILES, displayed=PROFILES[:2])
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
    pdf = out / "diffusion_swiss_kernel_comparison.pdf"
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
    with plt.rc_context(STYLE):
        supplement = draw_profiles(data)
        try:
            supplement.savefig(out / "swiss_roll_graph_profiles.png", dpi=180)
        finally:
            plt.close(supplement)
    np.savez_compressed(out / "data/swiss_roll_diffusion_support.npz", **data)
    (out / "data/swiss_roll_diffusion_support.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Generate the Swiss roll and recompute all five diffusion maps.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
