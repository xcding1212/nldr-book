"""Figure 13.2: LTSA and Hessian LLE on a clustered cylindrical strip.

Only observed coordinates enter the fits. Raw intrinsic coordinates are
used for neighbor retention, normalized coordinates for display alignment.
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

REFERENCE = Path(__file__).resolve().parent / "data" / "cylindrical_strip_tangent.npz"
NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 296
SEED = 20261020
GROUP_COLORS = ("#B1BFC7", "#007F86", "#CA7819", "#344F88")
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
METHODS = {"ltsa": "LTSA", "hessian": "Hessian LLE"}
K_VALUES = (8, 12, 20, 32)
MAIN_K = 12
RANK_RTOL = 1e-10
PLANE_LIMIT = 2.17
CURVE_COLORS = ("#174E83", "#BD481C")


def centered_basis(n: int) -> np.ndarray:
    """An orthonormal basis of 1-perp, via a deterministic Householder map."""
    if n < 2:
        raise ValueError("At least two observations are required.")
    direction = np.ones(n) / np.sqrt(n)
    direction[0] += 1
    direction /= np.linalg.norm(direction)
    return np.eye(n)[:, 1:] - 2 * direction[:, None] * direction[1:][None, :]


def normalized_reference(coordinates: np.ndarray) -> np.ndarray:
    """Symmetrically whiten a known simulation reference, explicitly for display."""
    centered = coordinates - coordinates.mean(axis=0)
    values, vectors = eigh(centered.T @ centered / len(centered))
    if values.min() <= np.finfo(float).eps * values.max():
        raise ValueError("Reference coordinates must have full column rank.")
    return centered @ (vectors @ np.diag(1 / np.sqrt(values)) @ vectors.T)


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


def assemble_operators(points: np.ndarray, k: int = MAIN_K, tangent_dimension: int = 2,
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
    matrices = {method: np.zeros((n, n)) for method in METHODS}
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


def align_for_display(coordinates, reference):
    """An orthogonal transformation only, against a normalized reference."""
    target = normalized_reference(reference)
    left, _, right = np.linalg.svd(coordinates.T @ target)
    rotation = left @ right
    return coordinates @ rotation, rotation


def make_data(recompute=False):
    """Fit the entire prespecified grid before computing any display statistics."""
    if not recompute and REFERENCE.is_file():
        with np.load(REFERENCE, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    points, intrinsic, labels = clustered_sample()
    raw, rotations, scores, spectra = [], [], [], []
    with threadpool_limits(limits=1):
        for k in K_VALUES:
            assembly = assemble_operators(points, k, tangent_dimension=2)
            invalid = assembly["quadratic_invalid_patches"]
            if invalid:
                raise ValueError(f"k={k}: {len(invalid)} rank-deficient quadratic designs.")
            fits = [spectral_embedding(assembly["matrices"][method], dimension=2)
                    for method in METHODS]
            raw.append(np.stack([fit["coordinates"] for fit in fits]))
            spectra.append(np.stack([fit["eigenvalues"] for fit in fits]))
        for pair in raw:
            scores.append([neighborhood_retention(intrinsic, y, 10) for y in pair])
            rotations.append([align_for_display(y, intrinsic)[1] for y in pair])
    return dict(points=points, intrinsic=intrinsic, labels=labels,
                reference=normalized_reference(intrinsic), k=np.array(K_VALUES),
                embeddings=np.stack(raw), eigenvalues=np.stack(spectra),
                rotations=np.array(rotations), r10=np.array(scores))


def report(data):
    return dict(figure="13.2", n=len(data["points"]), main_k=MAIN_K,
                k=data["k"].tolist(), tangent_dimension=2, output_dimension=2,
                methods=list(METHODS), r10=data["r10"].tolist())


def style_axis(ax, size=7.5):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.65)
    ax.tick_params(colors=INK, length=2, width=0.65, pad=1.9, labelsize=size)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")


def scatter_groups(ax, xy, labels, scale=1.0):
    for group, color in enumerate(GROUP_COLORS):
        diameter = (1.82 if group == 0 else 2.45) * scale
        ax.scatter(*xy[labels == group].T, s=diameter**2, c=color,
                   linewidths=0, edgecolors="none", zorder=2 if group == 0 else 4)


def draw_plane(ax, xy, labels, col, scale=1.0):
    ticks = [-1.5, 0, 1.5]
    scatter_groups(ax, xy, labels, scale=scale)
    ax.set(xlim=(-PLANE_LIMIT, PLANE_LIMIT), ylim=(-PLANE_LIMIT, PLANE_LIMIT),
           xticks=ticks, yticks=ticks, aspect="equal")
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.tick_params(labelleft=(col == 0))
    style_axis(ax)


def add_legend(fig, y):
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=5.9,
                      markeredgewidth=0, color=color, label=label)
               for color, label in zip(GROUP_COLORS, ("Grid points", "Group 1", "Group 2", "Group 3"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y),
               ncol=4, frameon=False, fontsize=8.5, handlelength=0.9, handletextpad=0.4,
               columnspacing=1.65, labelcolor=INK, borderaxespad=0, borderpad=0)


def draw_retention(fig, data):
    ax = fig.add_axes([35 / WIDTH, 27 / HEIGHT, 232 / WIDTH, 94 / HEIGHT])
    k, scores = data["k"], data["r10"]
    ax.set(xlim=(7, 32.7), ylim=(0, 1), xticks=k, yticks=np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter("{x:.1f}")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.53, color="#DCE4EA")
    style_axis(ax, size=7.9)
    # Nested symbols show near-coincident scores at k=8 and 12 without jitter.
    ax.plot(k, scores[:, 0], color=CURVE_COLORS[0], linewidth=1.65, marker="o",
            markersize=6.6, markerfacecolor="white", markeredgewidth=1.3, zorder=3)
    ax.plot(k, scores[:, 1], color=CURVE_COLORS[1], linewidth=1.35, linestyle=(0, (4, 2.4)),
            marker="D", markersize=3.65, markeredgewidth=0, zorder=4)
    for col, name in enumerate(METHODS.values()):
        ax.annotate(name, (k[-1], scores[-1, col]), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="center",
                    weight="bold", fontsize=8.3, color=CURVE_COLORS[col])
    ax.set_ylabel(r"Neighbor retention, $R_{10}$", weight="bold", color=INK,
                  fontsize=8.3, labelpad=3.1)
    ax.set_xlabel(r"Neighborhood size, $k$", weight="bold", color=INK,
                  fontsize=8.5, labelpad=2.2)


def draw(data):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    i = K_VALUES.index(MAIN_K)
    fitted = data["embeddings"][i] @ data["rotations"][i]
    views = (data["reference"], *fitted)
    for col, (title, xy) in enumerate(zip(("Reference", *METHODS.values()), views)):
        x, side = 35 + 101 * col, 91
        center = (x + side / 2) / WIDTH
        fig.text(center, 285 / HEIGHT, title, color=NAVY, ha="center", va="center",
                 fontsize=9.4, weight="bold")
        if col:
            score = data["r10"][i, col - 1]
            info = rf"$k={MAIN_K},\quad R_{{10}}=\mathbf{{{score:.3f}}}$"
        else:
            info = rf"Normalized, $n={len(xy)}$"
        fig.text(center, 272 / HEIGHT, info, ha="center", va="center",
                 color=INK, fontsize=8.0)
        ax = fig.add_axes([x / WIDTH, 170 / HEIGHT, side / WIDTH, side / HEIGHT])
        draw_plane(ax, xy, data["labels"], col)
        if col == 0:
            ax.set_ylabel("Coordinate 2", weight="bold", color=INK, fontsize=8.1, labelpad=2)
        ax.set_xlabel("Coordinate 1", weight="bold", color=INK, fontsize=8.1, labelpad=1.9)
    add_legend(fig, 136 / HEIGHT)
    draw_retention(fig, data)
    return fig


def draw_sweep(data):
    """Compare like scales above and show all points of the two zoomed fits below."""
    fig = plt.figure(figsize=(10, 7.1), facecolor="white")
    axes = fig.add_gridspec(3, 4, left=0.082, right=0.98, top=0.922, bottom=0.125,
                            wspace=0.25, hspace=0.47, height_ratios=(1, 1, 0.4))
    fits = data["embeddings"] @ data["rotations"]
    for row, method in enumerate(METHODS.values()):
        for col, k in enumerate(data["k"]):
            ax = fig.add_subplot(axes[row, col])
            xy = fits[col, row]
            draw_plane(ax, xy, data["labels"], col, scale=1.32)
            if col == 0:
                ax.set_ylabel(method, fontsize=11.5, weight="bold", color=NAVY, labelpad=6)
            outside = int(np.sum(np.max(np.abs(xy), axis=1) > PLANE_LIMIT))
            score = data["r10"][col, row]
            heading = rf"$k={k},\ R_{{10}}={score:.3f}$"
            if outside:
                heading += f"\nZoom: {outside} points outside"
            ax.set_title(heading, fontsize=9.6, color=NAVY, pad=6)
    for j, k in enumerate((20, 32)):
        xy = fits[K_VALUES.index(k), 1]
        ax = fig.add_subplot(axes[2, 2*j:2*j+2])
        scatter_groups(ax, xy, data["labels"], scale=1.15)
        ax.set(xlim=(-22, 22), ylim=(-3.4, 3.4), xticks=[-20, -10, 0, 10, 20],
               yticks=[-2, 0, 2], aspect="equal")
        style_axis(ax, size=8)
        ax.set_title(rf"Hessian LLE, $k={k}$: full range", fontsize=10.2,
                     weight="bold", color=NAVY, pad=6)
    add_legend(fig, 0.04)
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
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    data = make_data(recompute)
    pdf = out / "tangent_clusters_embeddings.pdf"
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
        supplement = draw_sweep(data)
        try:
            supplement.savefig(out / "tangent_cylinder_sweep.png", dpi=160)
        finally:
            plt.close(supplement)
    np.savez_compressed(out / "data/cylindrical_strip_tangent.npz", **data)
    (out / "data/cylindrical_strip_tangent.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Regenerate the clustered cylindrical strip and refit all eight embeddings.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
