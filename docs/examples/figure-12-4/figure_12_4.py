"""Figure 12.4: Gaussian diffusion maps on the clustered cylindrical strip.

Keep the symmetric 8-NN graph, diagonal ones, alpha and diffusion time fixed.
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
from matplotlib.lines import Line2D
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

REFERENCE = Path(__file__).resolve().parent / "data" / "cylindrical_strip_diffusion_profiles.npz"
NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 210
SEED = 20261020
GROUP_COLORS = ("#B1BFC7", "#007F86", "#CA7819", "#344F88")
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
NEIGHBORS = 8
ALPHA, TIME, DIMENSION = 1.0, 1, 2
KERNEL_NAMES = ("gaussian", "exponential", "local", "compact")
PANEL_INDICES = (0, 2)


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
    """Retain the unreflected maps and compute separate display signs."""
    if not recompute and REFERENCE.is_file():
        with np.load(REFERENCE, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    points, intrinsic, labels = clustered_sample()
    bandwidth = reference_bandwidth(points)
    models = []
    support = None
    with threadpool_limits(limits=1):
        for kind in KERNEL_NAMES:
            built = profile_kernel(points, kind, neighbors=NEIGHBORS, sigma=bandwidth)
            kernel = built["kernel"]
            if support is None:
                support = built["candidate_support"]
            if not np.array_equal(kernel > 0, support) or not np.all(np.diag(kernel) == 1):
                raise ArithmeticError("The four profiles must use the same edges and unit diagonal.")
            models.append(diffusion_operator(kernel, ALPHA))
    embeddings = np.stack([diffusion_coordinates(model, TIME, DIMENSION)
                           for model in models])
    # Eigenvector signs have no geometric meaning. Only match axes to the global Gaussian.
    signs = np.where(np.sum(embeddings * embeddings[0], axis=1) < 0, -1, 1)
    values = np.stack([model["eigenvalues"] for model in models])
    energy = values ** (2 * TIME)
    return dict(
        points=points, intrinsic=intrinsic, labels=labels, bandwidth=np.array(bandwidth),
        edges=np.column_stack(np.where(np.triu(support, 1))),
        eigenvalues=values, embeddings=embeddings, display_signs=signs,
        stationary=np.stack([model["pi"] for model in models]),
        r10_z=np.array([neighborhood_retention(intrinsic, y) for y in embeddings]),
        r10_x=np.array([neighborhood_retention(points, y) for y in embeddings]),
        f_t2=energy[:, :DIMENSION].sum(axis=1) / energy.sum(axis=1),
    )


def scatter_groups(ax, xy, labels):
    for group, color in enumerate(GROUP_COLORS):
        diameter = 2.25 if group == 0 else 3.1
        ax.scatter(*xy[labels == group].T, s=diameter**2, c=color,
                   linewidths=0, edgecolors="none", zorder=2 if group == 0 else 4)


def draw(data):
    """Show the two Gaussian fits on common axes, with sign reflections only."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    radius = 1.08 * np.max(np.abs(data["embeddings"]))
    side, y = 126, 48
    titles = ("Global Gaussian", "Local Gaussian")
    for panel, (i, title) in enumerate(zip(PANEL_INDICES, titles)):
        x = (38.5, 194)[panel]
        center = (x + side / 2) / WIDTH
        ax = fig.add_axes([x / WIDTH, y / HEIGHT, side / WIDTH, side / HEIGHT])
        score, fraction = data["r10_z"][i], data["f_t2"][i]
        fig.text(center, (y + side + 24) / HEIGHT, title, ha="center",
                 va="center", color=NAVY, weight="bold", fontsize=9.3)
        fig.text(center, (y + side + 10) / HEIGHT,
                 rf"$R_{{10}}(Z)=\mathbf{{{score:.3f}}}\quad F_{{1,2}}=\mathbf{{{fraction:.3f}}}$",
                 color=INK, ha="center", va="center", fontsize=8.45)
        xy = data["embeddings"][i] * data["display_signs"][i]
        scatter_groups(ax, xy, data["labels"])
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
        if panel == 0:
            ax.set_ylabel("Diffusion 2", weight="bold", fontsize=8.5, color=INK, labelpad=1.8)
    add_legend(fig, 9.5 / HEIGHT)
    return fig


def add_legend(fig, y):
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=5.9,
                      markeredgewidth=0, color=color, label=label)
               for color, label in zip(GROUP_COLORS, ("Grid points", "Group 1", "Group 2", "Group 3"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y),
               ncol=4, frameon=False, fontsize=8.5, handlelength=0.9, handletextpad=0.4,
               columnspacing=1.65, labelcolor=INK, borderaxespad=0, borderpad=0)


def draw_profiles(data):
    """Supplementary comparison of all four profiles on the same edge set."""
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 6.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.94, hspace=0.26, wspace=0.16)
    radius = 1.08 * np.max(np.abs(data["embeddings"]))
    titles = ("Global Gaussian", "Exponential", "Local Gaussian", "Compact support")
    for i, (ax, title) in enumerate(zip(axes.flat, titles)):
        xy = data["embeddings"][i] * data["display_signs"][i]
        scatter_groups(ax, xy, data["labels"])
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal",
               xticks=[-1.5, 0, 1.5], yticks=[-1.5, 0, 1.5])
        ax.set_title(title, color=NAVY, weight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F")
        ax.tick_params(colors=INK)
    fig.supxlabel("Diffusion 1", y=0.067, color=INK, weight="bold")
    fig.supylabel("Diffusion 2", x=0.02, color=INK, weight="bold")
    add_legend(fig, 0.03)
    return fig


def report(data):
    fields = ("bandwidth", "display_signs", "r10_z", "r10_x", "f_t2")
    summary = {key: data[key].tolist() for key in fields}
    summary.update(figure="12.4", n=len(data["points"]), dimension=DIMENSION,
                   alpha=ALPHA, time=TIME, neighbors=NEIGHBORS,
                   edges=len(data["edges"]), profiles=KERNEL_NAMES,
                   displayed=[KERNEL_NAMES[i] for i in PANEL_INDICES])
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
    pdf = out / "diffusion_clusters_kernel_comparison.pdf"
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
            supplement.savefig(out / "cylindrical_strip_graph_profiles.png", dpi=180)
        finally:
            plt.close(supplement)
    np.savez_compressed(out / "data/cylindrical_strip_diffusion_profiles.npz", **data)
    (out / "data/cylindrical_strip_diffusion_profiles.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Generate the clustered cylindrical strip and recompute all four maps.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
