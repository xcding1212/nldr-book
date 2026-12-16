"""Figure 12.2: time and density normalization in diffusion maps on a clustered cylindrical strip.

Use a full Gaussian, including self-affinities, and stationary normalization.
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

REFERENCE = Path(__file__).resolve().parent / "data" / "cylindrical_strip_diffusion.npz"
NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 400
SEED = 20261020
GROUP_COLORS = ("#B1BFC7", "#007F86", "#CA7819", "#344F88")
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
MAIN_SETTINGS = ((1.0, 1), (1.0, 20), (0.0, 1))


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
    if not recompute and REFERENCE.is_file():
        with np.load(REFERENCE, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    points, intrinsic, labels = clustered_sample()
    bandwidth = reference_bandwidth(points)
    with threadpool_limits(limits=1):
        kernel = gaussian_kernel(points, bandwidth)
        models = {a: diffusion_operator(kernel, a) for a in (1.0, 0.0)}
    embeddings = np.stack([diffusion_coordinates(models[a], time, 2)
                           for a, time in MAIN_SETTINGS])
    alpha = np.array([a for a, _ in MAIN_SETTINGS])
    times = np.array([time for _, time in MAIN_SETTINGS])
    values = np.stack([models[a]["eigenvalues"] for a in alpha])
    # The stationary mode has already been removed from each spectrum.
    energy = values ** (2 * times[:, None])
    return dict(
        points=points, intrinsic=intrinsic, labels=labels, bandwidth=np.array(bandwidth),
        alpha=alpha, times=times, eigenvalues=values, embeddings=embeddings,
        stationary=np.stack([models[a]["pi"] for a in alpha]),
        r10_z=np.array([neighborhood_retention(intrinsic, y) for y in embeddings]),
        r10_x=np.array([neighborhood_retention(points, y) for y in embeddings]),
        f_t2=energy[:, :2].sum(axis=1) / energy.sum(axis=1),
    )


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
    grid_size, group_size = (1.80, 2.55) if cylinder else (2.05, 2.8)
    for group, color in enumerate(GROUP_COLORS):
        diameter = grid_size if group == 0 else group_size
        ax.scatter(*xy[labels == group].T, s=diameter**2, c=color,
                   linewidths=0, edgecolors="none", zorder=2 if group == 0 else 4)


def draw_cylinder(ax, points, labels):
    """Show only the physical boundaries of the observed strip, not graph links."""
    angle = np.linspace(0, 7 * np.pi / 4, 361)
    rims = [project_cylinder(np.column_stack((2*np.cos(angle), np.full_like(angle, h),
                                              2*np.sin(angle)))) for h in (-4.5, 4.5)]
    outline = np.vstack((rims[0], rims[1][::-1]))
    ax.fill(*outline.T, facecolor="#EDF4F7", linewidth=0, zorder=0)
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


def draw(data):
    """Use one common scale to show contraction without rescaling any coordinates."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    labels = data["labels"]
    radius = 1.08 * np.max(np.abs(data["embeddings"]))
    side = 128
    for i in range(4):
        row, col = divmod(i, 2)
        x, y = (36 if col == 0 else 199), (237 if row == 0 else 47)
        title_y = (y + side + 24) / HEIGHT
        info_y = (y + side + 10) / HEIGHT
        if i == 0:
            ax = fig.add_axes([12 / WIDTH, y / HEIGHT, 149 / WIDTH, side / HEIGHT])
            fig.text(86.5 / WIDTH, title_y, "Observed cylindrical strip", ha="center",
                     va="center", color=NAVY, weight="bold", fontsize=9.3)
            fig.text(86.5 / WIDTH, info_y, r"437 grid points + 3 $\times$ 120",
                     ha="center", va="center", color=INK, fontsize=8.45)
            draw_cylinder(ax, data["points"], labels)
            continue

        ax = fig.add_axes([x / WIDTH, y / HEIGHT, side / WIDTH, side / HEIGHT])
        alpha, time = data["alpha"][i-1], data["times"][i-1]
        score, fraction = data["r10_z"][i-1], data["f_t2"][i-1]
        center = (x + side / 2) / WIDTH
        fig.text(center, title_y, rf"$\alpha=\mathbf{{{alpha:g}}},\quad t=\mathbf{{{time}}}$",
                 ha="center", color=NAVY, va="center", fontsize=10.2)
        fig.text(center, info_y,
                 rf"$R_{{10}}(Z)=\mathbf{{{score:.3f}}}\quad F_{{t,2}}=\mathbf{{{fraction:.3f}}}$",
                 color=INK, ha="center", va="center", fontsize=8.45)
        xy = data["embeddings"][i-1]
        scatter_groups(ax, xy, labels)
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
        ax.set_ylabel("Diffusion 2", weight="bold", fontsize=8.5, color=INK, labelpad=1.8)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=5.6,
                      markeredgewidth=0, color=color, label=label)
               for color, label in zip(GROUP_COLORS, ("Grid points", "Group 1", "Group 2", "Group 3"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 9.5 / HEIGHT),
               ncol=4, frameon=False, fontsize=8.5, handlelength=0.9, handletextpad=0.4,
               columnspacing=1.65, labelcolor=INK, borderaxespad=0, borderpad=0)
    return fig


def report(data):
    fields = ("bandwidth", "alpha", "times", "r10_z", "r10_x", "f_t2")
    summary = {key: data[key].tolist() for key in fields}
    summary.update(figure="12.2", n=len(data["points"]), dimension=2, kernel="full Gaussian")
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
    pdf = out / "diffusion_clusters_embeddings.pdf"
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
    np.savez_compressed(out / "data/cylindrical_strip_diffusion.npz", **data)
    (out / "data/cylindrical_strip_diffusion.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Generate the clustered cylindrical strip and recompute all three diffusion maps.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
