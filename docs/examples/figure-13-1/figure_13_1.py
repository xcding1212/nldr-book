"""Figure 13.1: LTSA and Hessian LLE on two Swiss-roll designs.

The fits use only observed 3D coordinates. Raw intrinsic coordinates
define the diagnostic; a whitened reference sets display directions only.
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
from matplotlib.collections import PolyCollection
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

REFERENCE = Path(__file__).resolve().parent / "data" / "swiss_roll_tangent.npz"
NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 280
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
SAMPLES = ("balanced", "elongated")
METHODS = {"ltsa": "LTSA", "hessian": "Hessian LLE"}
MAIN_K = 12
RANK_RTOL = 1e-10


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


def geometric_sample():
    """A balanced Swiss-roll strip, with approximately isotropic surface spacing.

    The earlier long, narrow 378-point strip remains a separate diagnostic.
    This domain and resolution are fixed experimental design, not tuned by
    embedding scores; both methods receive exactly the same observations.
    """
    dense = np.linspace(1.5 * np.pi, 3.5 * np.pi, 10000)
    arc = 0.5 * (dense * np.sqrt(1 + dense*dense) + np.arcsinh(dense))
    turns = np.interp(np.linspace(arc[0], arc[-1], 42), arc, dense)
    t, h = np.meshgrid(turns, np.linspace(-15, 15, 25), indexing="ij")
    t, h = t.ravel(), h.ravel()
    points = np.column_stack((t * np.cos(t), h, t * np.sin(t)))
    s = 0.5 * (t * np.sqrt(1 + t*t) + np.arcsinh(t))
    return points, np.column_stack((s, h)), t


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
    """Fit identical center-including patches to both methods within each sample."""
    if not recompute and REFERENCE.is_file():
        with np.load(REFERENCE, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    data = {}
    with threadpool_limits(limits=1):
        for key, generate in zip(SAMPLES, (geometric_sample, swiss_sample)):
            points, intrinsic, t = generate()
            assembly = assemble_operators(points, MAIN_K, tangent_dimension=2)
            invalid = assembly["quadratic_invalid_patches"]
            if invalid:
                raise ValueError(f"{key}: {len(invalid)} rank-deficient quadratic designs.")
            fits = [spectral_embedding(assembly["matrices"][method], dimension=2)
                    for method in METHODS]
            raw = np.stack([fit["coordinates"] for fit in fits])
            scores = [neighborhood_retention(intrinsic, y, 10) for y in raw]
            rotations = np.stack([align_for_display(y, intrinsic)[1] for y in raw])
            record = dict(
                points=points, intrinsic=intrinsic, t=t, patches=assembly["patches"],
                reference=normalized_reference(intrinsic), embeddings=raw,
                rotations=rotations, r10=np.array(scores),
                eigenvalues=np.stack([fit["eigenvalues"] for fit in fits]),
            )
            data.update({key + "_" + field: value for field, value in record.items()})
    return data


def report(data):
    result = dict(figure="13.1", k=MAIN_K, patch_size=MAIN_K + 1,
                  tangent_dimension=2, output_dimension=2, methods=list(METHODS))
    for key in SAMPLES:
        result[key] = dict(n=len(data[key + "_points"]),
                           r10=dict(zip(METHODS, data[key + "_r10"].tolist())))
    return result


def project_roll(points, tilt=19, direction=35, rotation=12):
    """Orthographic camera slightly off the roll axis; no change to fitting inputs."""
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


def draw_roll(ax, points, t, colors, row):
    """A light guide follows the known generating surface, not graph edges."""
    tilt = (15, 19)[row]
    xy, order = project_roll(points, tilt=tilt)
    turns = np.linspace(t.min(), t.max(), 320)
    rims = []
    for h in (points[:, 1].min(), points[:, 1].max()):
        edge = np.column_stack((turns * np.cos(turns), np.full_like(turns, h),
                                turns * np.sin(turns)))
        rims.append(project_roll(edge, tilt=tilt)[0])
    lower, upper = rims
    patches = np.stack((lower[:-1], lower[1:], upper[1:], upper[:-1]), axis=1)
    shade = plt.get_cmap("viridis")(np.linspace(0, 1, len(patches)))[:, :3]
    ax.add_collection(PolyCollection(patches, facecolor=0.88 + 0.12 * shade,
                                     edgecolor="face", linewidths=0.15, antialiased=False, zorder=0))
    for line, alpha in zip(rims, (0.39, 0.80)):
        ax.plot(*line.T, color="#7097A5", lw=0.60, alpha=alpha, zorder=1)
    ax.scatter(*xy[order].T, c=colors[order], s=(1.50, 2.12)[row]**2, linewidths=0, zorder=2)
    ax.margins(0.061)
    ax.set_aspect("equal")
    ax.set_axis_off()


def draw_plane(ax, xy, colors, row, *, ylabel=False, xlabel=False):
    ax.scatter(*xy.T, c=colors, s=(1.76, 2.55)[row]**2, edgecolors="none", linewidths=0)
    ticks = [-1.5, 0, 1.5]
    ax.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), xticks=ticks, yticks=ticks, aspect="equal")
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.65)
    ax.tick_params(colors=INK, length=2, width=0.65, pad=1.8, labelsize=7.3)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
    if ylabel:
        ax.set_ylabel("Coordinate 2", weight="bold", color=INK, fontsize=8.0, labelpad=1.8)
    if xlabel:
        ax.set_xlabel("Coordinate 1", weight="bold", color=INK, fontsize=8.0, labelpad=2.1)


def draw(data, *, reference=False):
    """The notebook companion replaces the input view with the normalized grid."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    first = "Reference" if reference else "Observations"
    left = (27, 136, 245) if reference else (1.5, 119, 236)
    sizes = (84, 84, 84) if reference else (84, 93, 93)
    for title, x, side in zip((first, *METHODS.values()), left, sizes):
        fig.text((x + side/2) / WIDTH, 269 / HEIGHT, title, ha="center", va="center",
                 fontsize=9.2, weight="bold", color=NAVY)
    for row, key in enumerate(SAMPLES):
        y = (150, 27)[row]
        t = data[key + "_t"]
        colors = plt.get_cmap("viridis")(plt.Normalize(t.min(), t.max())(t))
        aligned = data[key + "_embeddings"] @ data[key + "_rotations"]
        for col, (x, side) in enumerate(zip(left, sizes)):
            ax = fig.add_axes([x / WIDTH, y / HEIGHT, side / WIDTH, 93 / HEIGHT])
            if col == 0:
                subtitle = key.capitalize() + rf", $n={len(t)}$"
                if reference:
                    draw_plane(ax, data[key + "_reference"], colors, row, xlabel=row == 1)
                else:
                    draw_roll(ax, data[key + "_points"], t, colors, row)
            else:
                score = data[key + "_r10"][col - 1]
                subtitle = rf"$R_{{10}}=\mathbf{{{score:.3f}}}$"
                draw_plane(ax, aligned[col - 1], colors, row,
                           ylabel=col == 1 and not reference, xlabel=row == 1)
            fig.text((x + side/2) / WIDTH, (y + 103) / HEIGHT, subtitle,
                     ha="center", va="center", fontsize=8.2, color=INK)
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
    pdf = out / "tangent_swiss_embeddings.pdf"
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
        supplement = draw(data, reference=True)
        try:
            supplement.savefig(out / "tangent_swiss_references.png", dpi=240)
        finally:
            plt.close(supplement)
    np.savez_compressed(out / "data/swiss_roll_tangent.npz", **data)
    (out / "data/swiss_roll_tangent.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Generate both Swiss rolls and recompute LTSA and Hessian LLE.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
