"""Figure 8.2: normalized LLE recovery on the elongated Swiss roll."""

from __future__ import annotations

import argparse
import csv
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
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 344
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
NEIGHBORS = (5, 8, 12)
ALPHA = 1e-5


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


def rigid_align(coordinates: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Align for display by translation and an orthogonal map, never scaling."""
    centered = coordinates - coordinates.mean(axis=0)
    target = reference - reference.mean(axis=0)
    left, _, right = np.linalg.svd(centered.T @ target)
    return centered @ (left @ right)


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


def reconstruction_weights(
    points: np.ndarray, k: int, alpha: float = ALPHA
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


def fit_lle(
    points: np.ndarray, k: int = 12, alpha: float = ALPHA,
    dimension: int = 2, reference: np.ndarray | None = None,
) -> dict:
    weights, neighbors = reconstruction_weights(points, k, alpha)
    result = embedding_from_weights(weights, dimension)
    n = len(points)
    adjacency = csr_matrix(
        (np.ones(n*k), (np.repeat(np.arange(n), k), neighbors.ravel())),
        shape=(n, n),
    )
    components = connected_components(adjacency, directed=False, return_labels=False)
    centered_input = points - points.mean(axis=0)
    input_residual = points - weights @ points
    row_l1 = np.asarray(abs(weights).sum(axis=1)).ravel()
    metrics = {
        "n": n, "k": int(k), "alpha": float(alpha), "dimension": dimension,
        "neighbor_components": int(components),
        "input_relative_reconstruction_error": float(
            np.linalg.norm(input_residual) / np.linalg.norm(centered_input)
        ),
        "negative_weight_fraction": float(np.mean(weights.data < 0)),
        "median_row_l1": float(np.median(row_l1)),
        "largest_absolute_weight": float(np.abs(weights.data).max()),
        "loss_per_coordinate": result["loss_per_coordinate"],
        "centered_eigenvalues": result["centered_eigenvalues"].tolist(),
    }
    if reference is not None:
        benchmark = normalized_reference(reference)
        if benchmark.shape != result["coordinates"].shape:
            raise ValueError("Reference and embedding dimensions must agree.")
        result["coordinates"] = rigid_align(result["coordinates"], benchmark)
        metrics["normalized_reference_error"] = float(
            np.linalg.norm(result["coordinates"] - benchmark) / np.sqrt(n * dimension)
        )
    result.update({"weights": weights, "neighbors": neighbors, "metrics": metrics})
    return result


def swiss_roll_sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points, parameters, _, _, _ = make_swiss_roll_grid()
    t, h = parameters.T
    s = 0.5 * (t * np.sqrt(1 + t*t) + np.arcsinh(t))
    return points, np.column_stack((s, h)), t


def make_data():
    ks, alpha = NEIGHBORS, ALPHA
    points, intrinsic, t = swiss_roll_sample()
    fits = [fit_lle(points, k=k, alpha=alpha, reference=intrinsic) for k in ks]
    return {
        "points": points, "intrinsic": intrinsic, "t": t,
        "reference": normalized_reference(intrinsic),
        "k": np.array(ks), "alpha": np.asarray(alpha),
        "aligned": np.stack([fit["coordinates"] for fit in fits]),
        "reference_error": np.array([fit["metrics"]["normalized_reference_error"] for fit in fits]),
        "loss": np.array([fit["loss_per_coordinate"] for fit in fits]),
        "components": np.array([fit["metrics"]["neighbor_components"] for fit in fits]),
    }


def draw(data):
    """Compare three fits without rescaling them or using separate color ranges."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    x_max, y_max = 2.35, 2.29
    width, gap, left, bottom = 140, 16, 32, 28
    height = width * y_max / x_max
    step = height + 24
    t = data["t"]
    for i, coords in enumerate((data["reference"], *data["aligned"])):
        row, col = divmod(i, 2)
        x, y = left + col * (width + gap), bottom + (1 - row) * step
        ax = fig.add_axes([x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT])
        heading_y = (y + height + 10) / HEIGHT
        if i == 0:
            fig.text((x + width / 2) / WIDTH, heading_y, "Normalized reference",
                     color=NAVY, fontsize=9.3, weight="bold", ha="center", va="center")
        else:
            k, error = data["k"][i-1], data["reference_error"][i-1]
            fig.text(x / WIDTH, heading_y, rf"LLE: $k = \mathbf{{{k}}}$",
                     color=NAVY, fontsize=9.3, weight="bold", va="center")
            fig.text((x + width) / WIDTH, heading_y,
                     rf"$E_{{\mathrm{{ref}}}} = \mathbf{{{error:.3f}}}$",
                     color=INK, ha="right", va="center", fontsize=8.7)
        ax.scatter(*coords.T, c=t, cmap="viridis", vmin=t.min(), vmax=t.max(),
                   s=2.32**2, edgecolors="none", linewidths=0)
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
             rotation=90, ha="center", va="center", weight="semibold", fontsize=9, color=INK)
    fig.text((left + width + gap / 2) / WIDTH, 6.5 / HEIGHT, "Coordinate 1",
             ha="center", va="center", weight="semibold", fontsize=9, color=INK)
    return fig


def sweep(out):
    """Exploratory comparison using the reference only for evaluation."""
    points, intrinsic, _ = swiss_roll_sample()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "parameter_sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["k", "alpha", "E_ref", "loss", "components", "gap_2_3", "tolerance"])
        for k in range(4, 25):
            for alpha in np.logspace(-6, -1, 11):
                fit = fit_lle(points, k, float(alpha), reference=intrinsic)
                m = fit["metrics"]
                eig = fit["centered_eigenvalues"]
                writer.writerow([k, alpha, m["normalized_reference_error"], fit["loss_per_coordinate"],
                                 m["neighbor_components"], eig[2]-eig[1], fit["eigenvalue_tolerance"]])


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "swiss_roll_lle.npz"


def inputs(recompute=False):
    if recompute or not REFERENCE.exists():
        return make_data()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def report(data):
    return {
        "figure": "8.2", "n_points": len(data["points"]),
        "alpha": float(data["alpha"]), "dimension": 2,
        "fits": [
            {
                "k": int(k), "neighbor_components": int(data["components"][i]),
                "normalized_reference_error": float(data["reference_error"][i]),
                "loss_per_coordinate": float(data["loss"][i]),
            }
            for i, k in enumerate(data["k"])
        ],
        "array_shapes": {key: list(value.shape) for key, value in data.items()},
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
    pdf = out / "lle_swiss_embeddings.pdf"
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
    np.savez_compressed(out / "data/swiss_roll_lle.npz", **data)
    (out / "data/swiss_roll_lle.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Regenerate the Swiss roll and refit LLE at k=5, 8, 12.")
    parser.add_argument("--sweep", action="store_true", help="Save the 231-setting comparison as a CSV.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
    if args.sweep:
        sweep(args.output_dir)
