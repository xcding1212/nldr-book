"""Reproduce Figure 6.1: exact Euclidean reconstruction by classical MDS."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

# Generate the vector figure without requiring an interactive display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
ROOT = PUBLISHER_DIR.parent if PUBLISHER_DIR else HERE
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"

NAVY = "#17365D"
TEAL = "#008C95"
GOLD = "#D38B1F"
PLUM = "#8B4F77"
INK = "#202124"
MUTED = "#5F6B73"
GROUP_COLORS = (TEAL, GOLD, PLUM)


def simulate_configuration(
    points_per_group: int = 20,
    seed: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a visible two-dimensional configuration with three groups."""
    rng = np.random.default_rng(seed)
    centers = np.array(((-1.3, -0.7), (1.2, -0.35), (0.0, 1.25)))
    transforms = (
        np.array(((0.32, 0.08), (0.08, 0.20))),
        np.array(((0.24, -0.06), (-0.06, 0.28))),
        np.array(((0.30, 0.00), (0.00, 0.22))),
    )

    groups = []
    labels = []
    for index, (center, covariance) in enumerate(zip(centers, transforms)):
        groups.append(rng.multivariate_normal(center, covariance, points_per_group))
        labels.append(np.full(points_per_group, index))
    return np.vstack(groups), np.concatenate(labels)


def pairwise_euclidean_distances(points: np.ndarray) -> np.ndarray:
    """Return the full pairwise Euclidean distance matrix."""
    differences = points[:, None, :] - points[None, :, :]
    return np.sqrt(np.sum(differences**2, axis=2))


def classical_mds(dissimilarities: np.ndarray, dimension: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Implement classical MDS using double centering and eigendecomposition."""
    n_observations = dissimilarities.shape[0]
    centering = np.eye(n_observations) - np.ones((n_observations, n_observations)) / n_observations
    gram = -0.5 * centering @ (dissimilarities**2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    retained = np.clip(eigenvalues[:dimension], a_min=0.0, a_max=None)
    coordinates = eigenvectors[:, :dimension] * np.sqrt(retained)
    return coordinates, eigenvalues


def align_for_display(reconstruction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Align reconstruction to reference by an orthogonal Procrustes map."""
    centered_reconstruction = reconstruction - reconstruction.mean(axis=0)
    centered_reference = reference - reference.mean(axis=0)
    left, _, right_transpose = np.linalg.svd(
        centered_reconstruction.T @ centered_reference
    )
    rotation_or_reflection = left @ right_transpose
    return centered_reconstruction @ rotation_or_reflection


def make_reconstruction_data() -> dict[str, np.ndarray]:
    """Keep the original seed-17 example and distance-only MDS fit."""
    original, labels = simulate_configuration()
    distances = pairwise_euclidean_distances(original)
    reconstruction, eigenvalues = classical_mds(distances)
    centered = original - original.mean(axis=0)
    centering = np.eye(len(original)) - np.ones((len(original), len(original))) / len(original)
    gram = -0.5 * centering @ (distances ** 2) @ centering
    threshold = len(original) * np.finfo(float).eps * np.max(np.abs(eigenvalues))
    return {
        "original": original, "labels": labels, "distance_matrix": distances,
        "gram_matrix": gram, "reconstruction": reconstruction,
        "centered_original": centered,
        "aligned_reconstruction": align_for_display(reconstruction, original),
        "eigenvalues": eigenvalues, "normalized_eigenvalues": eigenvalues / eigenvalues[0],
        "positive_eigenvalue_threshold": np.asarray(threshold),
    }


def style_axis(axis: plt.Axes) -> None:
    """Apply readable labels and ticks consistently."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=10.5, width=0.9, length=3.5)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontweight("bold")


def plot_configuration(axis, coordinates, labels, title, limits=None):
    """Show known simulation groups, not clusters inferred by MDS."""
    for label, color in enumerate(GROUP_COLORS):
        selected = labels == label
        axis.scatter(
            coordinates[selected, 0], coordinates[selected, 1], s=42,
            color=color, alpha=0.95, linewidths=0.45, edgecolors="white", zorder=2,
        )
    axis.set_title(title, color=NAVY, fontweight="bold", fontsize=12, pad=10)
    axis.set_xlabel("Coordinate 1", fontsize=11.2, fontweight="bold", labelpad=5)
    axis.set_ylabel("Coordinate 2", fontsize=11.2, fontweight="bold", labelpad=5)
    if limits is not None:
        axis.set_xlim(*limits[0])
        axis.set_ylim(*limits[1])
    axis.set_aspect("equal", adjustable="box")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    style_axis(axis)


def plot_reconstruction(data) -> plt.Figure:
    """Compare geometry side by side and show the leading signed spectrum."""
    figure = plt.figure(figsize=(7.8, 7.8), facecolor="white")

    def panel(left, bottom, width=2.7, height=2.7):
        return figure.add_axes(np.array([left, bottom, width, height]) / 7.8)

    original_axis = panel(0.65, 4.60)
    reconstructed_axis = panel(4.35, 4.60)
    matrix_axis = panel(0.65, 1.05)
    spectrum_axis = panel(4.35, 1.05)
    color_axis = panel(0.65, 0.43, height=0.12)

    combined = np.vstack((data["centered_original"], data["aligned_reconstruction"]))
    low, high = combined.min(axis=0), combined.max(axis=0)
    center = (low + high) / 2
    span = 1.18 * float(np.max(high - low))
    limits = ((center[0] - span / 2, center[0] + span / 2),
              (center[1] - span / 2, center[1] + span / 2))
    plot_configuration(original_axis, data["centered_original"], data["labels"],
                       "(a) Original configuration", limits)
    plot_configuration(reconstructed_axis, data["aligned_reconstruction"], data["labels"],
                       "(b) MDS reconstruction", limits)

    distances = data["distance_matrix"]
    heatmap = matrix_axis.imshow(distances, cmap="viridis", interpolation="nearest",
                                  vmin=0, vmax=float(distances.max()), aspect="equal")
    matrix_axis.set_title("(c) Distance matrix", color=NAVY, fontweight="bold", fontsize=12, pad=10)
    matrix_axis.set_xlabel("Object index", fontsize=11.2, fontweight="bold", labelpad=5)
    matrix_axis.set_ylabel("Object index", fontsize=11.2, fontweight="bold", labelpad=5)
    matrix_axis.set_xticks([0, 19, 39, 59], labels=["1", "20", "40", "60"])
    matrix_axis.set_yticks([0, 19, 39, 59], labels=["1", "20", "40", "60"])
    style_axis(matrix_axis)
    colorbar = figure.colorbar(heatmap, cax=color_axis, orientation="horizontal")
    colorbar.set_label("Euclidean distance", fontsize=11.2, fontweight="bold", labelpad=4)
    colorbar.locator = MaxNLocator(nbins=5)
    colorbar.update_ticks()
    colorbar.ax.tick_params(labelsize=10.5, colors=MUTED, length=3, pad=2)
    colorbar.outline.set_linewidth(0.7)
    for label in colorbar.ax.get_xticklabels():
        label.set_fontweight("bold")

    displayed_count = min(10, len(data["normalized_eigenvalues"]))
    normalized = data["normalized_eigenvalues"][:displayed_count]
    indices = np.arange(1, len(normalized) + 1)
    structural = data["eigenvalues"][:displayed_count] > data["positive_eigenvalue_threshold"]
    colors = np.where(structural, NAVY, "#BAC4CD")
    spectrum_axis.axhline(0, color="#697386", linewidth=0.8, zorder=0)
    spectrum_axis.vlines(indices, 0, normalized, colors=colors, linewidth=1.3, zorder=1)
    spectrum_axis.scatter(indices, normalized, c=colors,
                           s=np.where(structural, 40, 13), zorder=2)
    spectrum_axis.set_title("(d) Eigenvalue spectrum", color=NAVY, fontweight="bold", fontsize=12, pad=10)
    spectrum_axis.set_xlabel("Component (first 10)", fontsize=11.2, fontweight="bold", labelpad=5)
    spectrum_axis.set_ylabel(r"$\lambda_k/\lambda_1$", fontsize=13, fontweight="bold", labelpad=6)
    spectrum_axis.set_xlim(0.5, displayed_count + 0.5)
    spectrum_axis.set_ylim(-0.045, 1.08)
    spectrum_axis.set_xticks([1, 2, 4, 6, 8, 10])
    spectrum_axis.set_yticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    spectrum_axis.set_box_aspect(1)
    style_axis(spectrum_axis)
    return figure


def make_mds_reconstruction_figure(output_dir=None) -> Path:
    """Retain the legacy three-file RGB export contract."""
    directory = FIGURE_DIR if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    data = make_reconstruction_data()
    figure = plot_reconstruction(data)
    try:
        output = save_figure(figure, directory, cmyk=False)
        np.savez_compressed(directory / "simulation_inputs.npz", **data)
    finally:
        plt.close(figure)
    return output


def inputs(*, recompute=False):
    """Load reviewed fits without changing their orientation or object order."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {name: archive[name].copy() for name in archive.files}
    else:
        data = make_reconstruction_data()
    shapes = {
        "original": (60, 2), "labels": (60,), "distance_matrix": (60, 60),
        "gram_matrix": (60, 60), "reconstruction": (60, 2),
        "centered_original": (60, 2), "aligned_reconstruction": (60, 2),
        "eigenvalues": (60,), "normalized_eigenvalues": (60,),
        "positive_eigenvalue_threshold": (),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected archived MDS fields.")
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"Unexpected archived {name}.")
    if not np.array_equal(data["labels"], np.repeat(np.arange(3), 20)):
        raise ValueError("Simulation group order must be preserved.")
    distances = pairwise_euclidean_distances(data["original"])
    centered = data["original"] - data["original"].mean(axis=0)
    centering = np.eye(60) - np.ones((60, 60)) / 60
    gram = -0.5 * centering @ (distances ** 2) @ centering
    checks = (
        (data["distance_matrix"], distances), (data["centered_original"], centered),
        (data["gram_matrix"], gram),
        (pairwise_euclidean_distances(data["reconstruction"]), distances),
        (data["aligned_reconstruction"], centered),
        (pairwise_euclidean_distances(data["aligned_reconstruction"]), distances),
        (data["eigenvalues"], np.linalg.eigvalsh(gram)[::-1]),
        (data["normalized_eigenvalues"], data["eigenvalues"] / data["eigenvalues"][0]),
    )
    if not all(np.allclose(actual, expected, rtol=1e-11, atol=1e-11) for actual, expected in checks):
        raise ValueError("Archived MDS coordinates, distances, or spectrum are inconsistent.")
    threshold = 60 * np.finfo(float).eps * np.max(np.abs(data["eigenvalues"]))
    if (not np.isclose(data["positive_eigenvalue_threshold"], threshold, rtol=1e-13, atol=0)
            or np.count_nonzero(data["eigenvalues"] > threshold) != 2
            or np.max(np.abs(data["eigenvalues"][2:])) > threshold):
        raise ValueError("The archived example must retain its numerical rank-two spectrum.")
    return data


def simulation_report(data):
    return {
        "figure": "6.1", "seed": 17, "n_observations": 60, "points_per_group": 20,
        "dimension": 2, "group_labels": "Known simulation groups, not clusters inferred by MDS.",
        "input": "Pairwise Euclidean distances from the original coordinates; object order unchanged.",
        "fit": "Classical MDS by double centering of squared distances and eigendecomposition; dimension fixed to two.",
        "display_alignment": "Both displays centered; reconstructed coordinates aligned by an orthogonal rotation/reflection. No fitted scaling factor.",
        "retained_eigenvalues": 60, "displayed_eigenvalues": 10,
        "spectrum": "First 10 signed eigenvalues divided by the largest on a linear scale, at true component indices. No absolute values or clamping of spectrum values.",
        "positive_eigenvalue_threshold": float(data["positive_eigenvalue_threshold"]),
        "numerical_positive_rank": int(np.count_nonzero(data["eigenvalues"] > data["positive_eigenvalue_threshold"])),
        "tolerance_scope": "Numerical-rank display diagnostic for this exact example, not a statistical dimension-selection rule.",
        "maximum_distance_reconstruction_error": float(np.max(np.abs(pairwise_euclidean_distances(data["reconstruction"]) - data["distance_matrix"]))),
        "maximum_aligned_coordinate_error": float(np.max(np.abs(data["aligned_reconstruction"] - data["centered_original"]))),
        "interpretation": "Exact Euclidean reconstruction example up to floating-point precision. No noise robustness, scientific population discovery, or general nonlinear recovery claim.",
        "array_shapes": {name: list(value.shape) for name, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "mds_exact_reconstruction.pdf"
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None)
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure61-", dir=directory) as temporary:
            rgb = Path(temporary) / "source.pdf"
            converted = Path(temporary) / "cmyk.pdf"
            figure.savefig(rgb, bbox_inches="tight", pad_inches=0.08)
            subprocess.run([
                ghostscript, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
                "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
                "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
                "-dAutoRotatePages=/None", f"-sOutputFile={converted}", str(rgb),
            ], check=True, capture_output=True, text=True)
            shutil.copyfile(converted, output)
    else:
        figure.savefig(output, bbox_inches="tight", pad_inches=0.08)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    return output


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_reconstruction(data)
    try:
        output = save_figure(figure, FIGURE_DIR if output_dir is None else output_dir, cmyk=cmyk)
    finally:
        plt.close(figure)
    directory = DATA_DIR if data_dir is None else Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "simulation_inputs.npz", **data)
    (directory / "simulation_inputs.json").write_text(json.dumps(simulation_report(data), indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--recompute", action="store_true", help="Regenerate the seed-17 simulation, MDS fit, and full spectrum.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
