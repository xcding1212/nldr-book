"""Generate MDS fit diagnostics for Chapter 6.

The figure uses a deliberately non-Euclidean Manhattan dissimilarity matrix.
It illustrates the configuration, fitted-versus-input distances, and the
positive and negative eigenvalues produced by classical MDS.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

# Build the figure without an interactive plotting session.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents if parent.name == "bookpub"), None)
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


def simulate_feature_vectors(
    points_per_group: int = 24,
    seed: int = 29,
) -> tuple[np.ndarray, np.ndarray]:
    """Return three groups of four-dimensional feature vectors."""
    rng = np.random.default_rng(seed)
    centers = np.array(
        (
            (-1.4, -0.7, 0.2, 1.2),
            (1.0, -0.1, 1.1, -0.5),
            (0.1, 1.4, -1.0, 0.4),
        )
    )
    scales = np.array((0.42, 0.34, 0.36, 0.30))
    vectors = []
    labels = []
    for group, center in enumerate(centers):
        vectors.append(center + rng.normal(scale=scales, size=(points_per_group, 4)))
        labels.append(np.full(points_per_group, group))
    return np.vstack(vectors), np.concatenate(labels)


def manhattan_dissimilarities(vectors: np.ndarray) -> np.ndarray:
    """Compute a symmetric Manhattan dissimilarity matrix."""
    return np.abs(vectors[:, None, :] - vectors[None, :, :]).sum(axis=2)


def classical_mds(
    dissimilarities: np.ndarray,
    dimension: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a classical-MDS configuration and ordered eigenvalues."""
    n_observations = dissimilarities.shape[0]
    centering = np.eye(n_observations) - np.ones((n_observations, n_observations)) / n_observations
    gram = -0.5 * centering @ (dissimilarities**2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    positive_indices = np.flatnonzero(eigenvalues > 1e-10)[:dimension]
    coordinates = eigenvectors[:, positive_indices] * np.sqrt(eigenvalues[positive_indices])
    return coordinates, eigenvalues


def pairwise_euclidean_distances(coordinates: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distances for an embedding."""
    differences = coordinates[:, None, :] - coordinates[None, :, :]
    return np.sqrt(np.sum(differences**2, axis=2))


def style_axis(axis: plt.Axes) -> None:
    """Apply consistent, legible typography without changing data coordinates."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=11, width=1.0, length=4)
    axis.xaxis.label.set_fontweight("bold")
    axis.yaxis.label.set_fontweight("bold")
    for label in (*axis.get_xticklabels(), *axis.get_yticklabels()):
        label.set_fontweight("bold")


def make_diagnostic_data() -> dict[str, np.ndarray]:
    """Retain the original simulation, two-dimensional fit, and full spectrum."""
    vectors, labels = simulate_feature_vectors()
    dissimilarities = manhattan_dissimilarities(vectors)
    coordinates, eigenvalues = classical_mds(dissimilarities)
    fitted_distances = pairwise_euclidean_distances(coordinates)
    upper_triangle = np.triu_indices_from(dissimilarities, k=1)
    tolerance = len(eigenvalues) * np.finfo(float).eps * np.max(np.abs(eigenvalues))
    return {
        "vectors": vectors,
        "labels": labels,
        "dissimilarities": dissimilarities,
        "coordinates": coordinates,
        "fitted_distances": fitted_distances,
        "observed_pairs": dissimilarities[upper_triangle],
        "fitted_pairs": fitted_distances[upper_triangle],
        "eigenvalues": eigenvalues,
        "roundoff_threshold": np.asarray(tolerance),
    }


def plot_mds_diagnostics(data: dict[str, np.ndarray]) -> plt.Figure:
    """Arrange four square panels with dedicated colorbar and legend space."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": 12,
        "axes.labelcolor": INK,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    figure = plt.figure(figsize=(9.6, 10.4))
    width = 0.36
    height = width * 9.6 / 10.4
    positions = ((0.095, 0.63), (0.61, 0.63),
                 (0.095, 0.12), (0.61, 0.12))
    axes = [figure.add_axes((left, bottom, width, height))
            for left, bottom in positions]
    matrix, embedding, shepard, spectrum = axes
    titles = ("(a) Dissimilarity matrix", "(b) MDS configuration",
              "(c) Shepard diagram", "(d) Eigenvalue spectrum")
    for axis, title in zip(axes, titles):
        axis.set_title(title, color=NAVY, fontweight="bold", fontsize=15, pad=14)

    dissimilarities = data["dissimilarities"]
    coordinates, labels = data["coordinates"], data["labels"]
    heatmap = matrix.imshow(dissimilarities, cmap="viridis", aspect="equal",
                            interpolation="nearest", vmin=0)
    matrix.set_xlabel("Object index")
    matrix.set_ylabel("Object index")
    matrix.set_xticks((0, 23, 47, 71), labels=("1", "24", "48", "72"))
    matrix.set_yticks((0, 23, 47, 71), labels=("1", "24", "48", "72"))
    colorbar_axis = figure.add_axes((0.095, 0.545, width, 0.016))
    colorbar = figure.colorbar(heatmap, cax=colorbar_axis, orientation="horizontal",
                              ticks=(0, 2, 4, 6, 8))
    colorbar.set_label("Manhattan dissimilarity", fontweight="bold", fontsize=11,
                       labelpad=5)
    colorbar.ax.tick_params(labelsize=10, colors=MUTED, length=3)
    for label in colorbar.ax.get_xticklabels():
        label.set_fontweight("bold")

    for group, color in enumerate(GROUP_COLORS):
        selected = labels == group
        embedding.scatter(coordinates[selected, 0], coordinates[selected, 1],
                          s=56, color=color, alpha=0.95, edgecolors="white",
                          linewidths=0.55, label=f"Group {group + 1}")
    embedding.set_xlabel("MDS coordinate 1")
    embedding.set_ylabel("MDS coordinate 2")
    half_span = np.max(np.ptp(coordinates, axis=0)) * 0.57
    center = (coordinates.min(axis=0) + coordinates.max(axis=0)) / 2
    embedding.set_xlim(center[0] - half_span, center[0] + half_span)
    embedding.set_ylim(center[1] - half_span, center[1] + half_span)
    embedding.set_aspect("equal", adjustable="box")
    embedding.set_xticks((-4, -2, 0, 2, 4))
    embedding.set_yticks((-4, -2, 0, 2, 4))
    embedding.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                     ncol=3, frameon=False, fontsize=10, markerscale=1.05,
                     handletextpad=0.3, columnspacing=0.85)

    observed, fitted = data["observed_pairs"], data["fitted_pairs"]
    shepard.scatter(observed, fitted, color=TEAL, alpha=0.30, s=8,
                    linewidths=0, rasterized=False)
    limits = (0.0, max(observed.max(), fitted.max()) * 1.04)
    shepard.plot(limits, limits, color=GOLD, linewidth=1.8, linestyle="--",
                 label=r"Exact fit: $\widehat d_{ij}=\delta_{ij}$", zorder=4)
    shepard.set_xlim(limits)
    shepard.set_ylim(limits)
    shepard.set_aspect("equal", adjustable="box")
    shepard.set_xticks((0, 2, 4, 6, 8))
    shepard.set_yticks((0, 2, 4, 6, 8))
    shepard.set_xlabel(r"Input dissimilarity $\delta_{ij}$")
    shepard.set_ylabel(r"Fitted distance $\widehat d_{ij}$")
    shepard.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                   frameon=False, fontsize=11, handlelength=2.4)

    displayed = data["eigenvalues"]
    tolerance = float(data["roundoff_threshold"])
    components = np.arange(1, len(displayed) + 1)
    colors = np.full(len(displayed), "#AAB4BE", dtype="U7")
    colors[displayed > tolerance] = TEAL
    colors[displayed < -tolerance] = PLUM
    spectrum.axhline(0, color=INK, linewidth=0.9, zorder=1)
    spectrum.vlines(components, 0, displayed, colors=colors, linewidth=1.1)
    spectrum.scatter(components, displayed, c=colors, s=19, zorder=3)
    spectrum.set_xlabel("Component")
    spectrum.set_ylabel("Eigenvalue (symmetric-log)")
    spectrum.set_yscale("symlog", linthresh=1.0, linscale=0.7)
    spectrum.set_ylim(displayed.min() * 1.4, displayed.max() * 1.5)
    spectrum.set_xlim(0, len(displayed) + 1)
    spectrum.set_xticks((1, 12, 24, 36, 48, 60, 72))
    spectrum.set_yticks((-10, -1, 0, 1, 10, 100),
                       labels=("-10", "-1", "0", "1", "10", "100"))
    spectrum.minorticks_off()
    handles = [Line2D([], [], color=color, marker="o", linewidth=0, markersize=5,
                      label=label)
               for color, label in ((TEAL, "Positive"), (PLUM, "Negative"),
                                    ("#AAB4BE", "Roundoff"))]
    spectrum.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
                    ncol=3, frameon=False, fontsize=10,
                    handletextpad=0.3, columnspacing=0.85)
    for axis in axes:
        style_axis(axis)
    return figure


def inputs(*, recompute=False):
    """Load reviewed coordinates, or explicitly regenerate the original fit."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {name: archive[name].copy() for name in archive.files}
    else:
        data = make_diagnostic_data()
    shapes = {
        "vectors": (72, 4), "labels": (72,), "dissimilarities": (72, 72),
        "coordinates": (72, 2), "fitted_distances": (72, 72),
        "observed_pairs": (2556,), "fitted_pairs": (2556,),
        "eigenvalues": (72,), "roundoff_threshold": (),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected archived diagnostic fields.")
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"Unexpected archived {name}.")
    if not np.array_equal(data["labels"], np.repeat(np.arange(3), 24)):
        raise ValueError("Known simulation group order must be preserved.")
    distances = manhattan_dissimilarities(data["vectors"])
    fitted = pairwise_euclidean_distances(data["coordinates"])
    current_coordinates, eigenvalues = classical_mds(distances)
    pairs = np.triu_indices(72, k=1)
    threshold = 72 * np.finfo(float).eps * np.max(np.abs(eigenvalues))
    checks = (
        (data["dissimilarities"], distances), (data["fitted_distances"], fitted),
        (data["observed_pairs"], distances[pairs]), (data["fitted_pairs"], fitted[pairs]),
        (data["eigenvalues"], eigenvalues),
        (data["coordinates"] @ data["coordinates"].T, current_coordinates @ current_coordinates.T),
    )
    if not all(np.allclose(actual, expected, rtol=1e-11, atol=1e-10)
               for actual, expected in checks):
        raise ValueError("Archived dissimilarities, MDS fit, or spectrum are inconsistent.")
    if not np.isclose(float(data["roundoff_threshold"]), threshold, rtol=1e-12, atol=0):
        raise ValueError("Archived roundoff threshold is inconsistent.")
    return data


def simulation_report(data):
    eigenvalues = data["eigenvalues"]
    tolerance = float(data["roundoff_threshold"])
    return {
        "figure": "6.2",
        "seed": 29,
        "n_observations": len(data["vectors"]),
        "points_per_group": 24,
        "ambient_dimension": 4,
        "embedding_dimension": 2,
        "unique_pairs": len(data["observed_pairs"]),
        "eigenvalues_retained": len(eigenvalues),
        "eigenvalues_displayed": len(eigenvalues),
        "roundoff_threshold": tolerance,
        "positive_eigenvalues": int(np.count_nonzero(eigenvalues > tolerance)),
        "negative_eigenvalues": int(np.count_nonzero(eigenvalues < -tolerance)),
        "roundoff_eigenvalues": int(np.count_nonzero(np.abs(eigenvalues) <= tolerance)),
        "spectrum_uses_absolute_values_or_clamping": False,
        "groups_are_known_simulation_labels": True,
        "input": "Manhattan (L1) distances between the original four-dimensional vectors, not square-root-transformed distances.",
        "fit": "Double centering of squared dissimilarities, followed by the two largest positive eigen-directions. No coordinate rescaling or display alignment.",
        "spectrum": "All 72 signed eigenvalues, in decreasing algebraic order, on a symmetric-log axis with linear threshold 1.0 and linear scale 0.7.",
        "tolerance_scope": "The n * eps * max(abs(eigenvalues)) threshold colors floating-point roundoff only. It is not a statistical dimension-selection rule.",
        "interpretation": "Substantive negative eigenvalues preclude exact realization of the input dissimilarities as Euclidean distances in any dimension. Shepard deviations reflect the chosen two-dimensional Euclidean fit, including truncation and non-Euclidean input geometry.",
        "array_shapes": {name: list(value.shape) for name, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "mds_fit_diagnostics.pdf"
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None)
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure62-", dir=directory) as temporary:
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
    figure.savefig(output.with_suffix(".png"), dpi=180,
                   bbox_inches="tight", pad_inches=0.08)
    return output


def make_mds_diagnostics_figure(output_dir=None) -> Path:
    """Preserve a simple RGB export for callers of the original function."""
    directory = FIGURE_DIR if output_dir is None else Path(output_dir)
    data = make_diagnostic_data()
    figure = plot_mds_diagnostics(data)
    try:
        output = save_figure(figure, directory, cmyk=False)
        np.savez_compressed(directory / "simulation_inputs.npz", **data)
    finally:
        plt.close(figure)
    return output


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_mds_diagnostics(data)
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
    parser.add_argument("--recompute", action="store_true", help="Regenerate the seed-29 simulation, MDS fit, and full spectrum.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
