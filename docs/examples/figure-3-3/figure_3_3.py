"""Reproduce Figure 3.3: representation choices and local neighborhoods."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"
NAVY = "#17365D"
TEAL = "#008C95"
GOLD = "#D38B1F"
INK = "#202124"
MUTED = "#5F6B73"



def simulate_patient_measurements(
    n_patients: int = 120,
    seed: int = 44,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate clinical structure plus a large-range technical measurement."""
    rng = np.random.default_rng(seed)
    clinical_score = rng.normal(0.0, 1.0, n_patients)
    physiology = 0.45 * clinical_score + rng.normal(0.0, 0.75, n_patients)

    # Two informative measurements have ordinary numerical ranges.  The third
    # is a large-range laboratory measurement unrelated to clinical structure.
    biomarker_a = 1.1 * clinical_score + 0.25 * physiology + rng.normal(0, 0.32, n_patients)
    biomarker_b = -0.25 * clinical_score + 0.95 * physiology + rng.normal(0, 0.32, n_patients)
    high_range_lab = 1_000 + rng.normal(0, 195, n_patients)
    measurements = np.column_stack((biomarker_a, biomarker_b, high_range_lab))
    clinical_coordinates = np.column_stack((clinical_score, physiology))
    return measurements, clinical_coordinates


def nearest_neighbor_indices(data: np.ndarray, target: int, k: int = 5) -> np.ndarray:
    """Return the indices of the k nearest observations excluding the target."""
    indices = NearestNeighbors(n_neighbors=k + 1).fit(data).kneighbors(
        data[[target]], return_distance=False
    )[0]
    return indices[indices != target][:k]


def style_axis(axis: plt.Axes) -> None:
    """Use readable, bold labels consistently across all panels."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=11.5, length=3, width=0.8)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontweight("bold")


def prepare_representation_neighborhood_data():
    """Preserve the original full-three-variable neighborhoods and focal choice."""
    measurements, clinical_coordinates = simulate_patient_measurements()
    standardized = (measurements - measurements.mean(axis=0)) / measurements.std(axis=0, ddof=1)
    raw_neighbors_all = [nearest_neighbor_indices(measurements, index) for index in range(len(measurements))]
    standardized_neighbors_all = [nearest_neighbor_indices(standardized, index) for index in range(len(measurements))]
    overlap = np.array([
        len(set(raw_neighbors).intersection(standardized_neighbors))
        for raw_neighbors, standardized_neighbors in zip(raw_neighbors_all, standardized_neighbors_all)
    ])
    target = int(np.argmin(overlap))
    return {
        "measurements": measurements, "clinical_coordinates": clinical_coordinates,
        "standardized": standardized, "raw_neighbors_all": np.asarray(raw_neighbors_all),
        "standardized_neighbors_all": np.asarray(standardized_neighbors_all),
        "overlap": overlap, "target": np.array(target, dtype=np.int64),
        "raw_neighbors": raw_neighbors_all[target],
        "standardized_neighbors": standardized_neighbors_all[target],
    }


def draw_neighbors(
    axis: plt.Axes,
    points: np.ndarray,
    target: int,
    neighbors: np.ndarray,
    color: str,
    title: str,
    xlabel: str,
    ylabel: str,
    linestyle: str,
) -> None:
    """Highlight five neighbors in a two-dimensional display of the measurements."""
    axis.set_facecolor("white")
    axis.scatter(points[:, 0], points[:, 1], s=21, color="#A5AFB8", alpha=0.70,
                 linewidths=0, zorder=1)
    for neighbor in neighbors:
        axis.plot(
            [points[target, 0], points[neighbor, 0]],
            [points[target, 1], points[neighbor, 1]],
            color=color, linewidth=1.7, alpha=0.95, linestyle=linestyle, zorder=2,
        )
    axis.scatter(points[neighbors, 0], points[neighbors, 1], s=54, color=color,
                 edgecolor="white", linewidth=0.8, zorder=3)
    axis.scatter(points[target, 0], points[target, 1], s=90, color=INK,
                 edgecolor="white", linewidth=1.1, zorder=4)
    axis.set_title(title, color=NAVY, fontsize=12, fontweight="bold", pad=11)
    axis.set_xlabel(xlabel, fontsize=12.5, fontweight="bold")
    axis.set_ylabel(ylabel, fontsize=12.5, fontweight="bold")
    style_axis(axis)


def plot_representation_neighborhoods(data):
    """Use three equal plotting areas and one shared legend in a separate strip."""
    figure = plt.figure(figsize=(9.0, 4.5), facecolor="white")
    grid = figure.add_gridspec(
        2, 3, height_ratios=(1, 0.30), left=0.08, right=0.985,
        bottom=0.075, top=0.90, wspace=0.62, hspace=0.46,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(3)]
    legend_axis = figure.add_subplot(grid[1, :])
    legend_axis.set_axis_off()
    target = int(data["target"])
    raw_neighbors = data["raw_neighbors"]
    standardized_neighbors = data["standardized_neighbors"]

    # Neighbors use all three variables; these panels display only variables 1 and 3.
    draw_neighbors(
        axes[0], data["measurements"][:, [0, 2]], target, raw_neighbors, GOLD,
        "(a) Raw measurements", "Biomarker A", "Lab measurement", "--",
    )
    draw_neighbors(
        axes[1], data["standardized"][:, [0, 2]], target, standardized_neighbors, TEAL,
        "(b) Standardized measurements", "Biomarker A (z-score)", "Lab z-score", "-",
    )

    coordinates = data["clinical_coordinates"]
    axes[2].set_facecolor("white")
    axes[2].scatter(coordinates[:, 0], coordinates[:, 1], s=21, color="#A5AFB8",
                    alpha=0.70, linewidths=0, zorder=1)
    for neighbors, color, linestyle, zorder in (
        (raw_neighbors, GOLD, "--", 2), (standardized_neighbors, TEAL, "-", 3),
    ):
        for neighbor in neighbors:
            axes[2].plot(
                [coordinates[target, 0], coordinates[neighbor, 0]],
                [coordinates[target, 1], coordinates[neighbor, 1]],
                color=color, linewidth=1.7, alpha=0.95,
                linestyle=linestyle, zorder=zorder,
            )
        axes[2].scatter(coordinates[neighbors, 0], coordinates[neighbors, 1],
                        s=54, color=color, edgecolor="white", linewidth=0.8,
                        zorder=zorder + 2)
    axes[2].scatter(coordinates[target, 0], coordinates[target, 1], s=90,
                    color=INK, edgecolor="white", linewidth=1.1, zorder=6)
    axes[2].set_title("(c) Latent coordinates", color=NAVY, fontsize=12,
                      fontweight="bold", pad=11)
    axes[2].set_xlabel("Latent coordinate 1", fontsize=12.5, fontweight="bold")
    axes[2].set_ylabel("Latent coordinate 2", fontsize=12.5, fontweight="bold")
    style_axis(axes[2])

    handles = [
        Line2D([], [], linestyle="None", marker="o", markersize=7.5,
               markerfacecolor="#A5AFB8", markeredgecolor="none", label="Other observations"),
        Line2D([], [], linestyle="None", marker="o", markersize=9.5,
               markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.8,
               label="Focal observation"),
        Line2D([], [], color=GOLD, linestyle="--", linewidth=1.7, marker="o",
               markersize=7.8, markeredgecolor="white", markeredgewidth=0.8,
               label="Raw-data neighbors"),
        Line2D([], [], color=TEAL, linestyle="-", linewidth=1.7, marker="o",
               markersize=7.8, markeredgecolor="white", markeredgewidth=0.8,
               label="Standardized-data neighbors"),
    ]
    legend_axis.legend(handles=handles, loc="center", ncol=2, frameon=False,
                       fontsize=11.5, handlelength=2.2, handletextpad=0.6,
                       columnspacing=2.4, labelspacing=0.6, borderaxespad=0)
    return figure


def inputs(*, recompute=False):
    """Use the approved observations and neighborhoods unless regeneration is requested."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
    else:
        data = prepare_representation_neighborhood_data()
    shapes = {
        "measurements": (120, 3), "clinical_coordinates": (120, 2),
        "standardized": (120, 3), "raw_neighbors_all": (120, 5),
        "standardized_neighbors_all": (120, 5), "overlap": (120,), "target": (),
        "raw_neighbors": (5,), "standardized_neighbors": (5,),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected simulation input fields.")
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"Inconsistent archived {name}.")
    if not np.issubdtype(data["target"].dtype, np.integer):
        raise ValueError("The focal index must be an integer.")
    target = int(data["target"])
    if not 0 <= target < 120:
        raise ValueError("Focal observation index is out of range.")
    for name in ("raw_neighbors_all", "standardized_neighbors_all", "raw_neighbors", "standardized_neighbors"):
        indices = data[name]
        if not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0) or np.any(indices >= 120):
            raise ValueError(f"Invalid neighbor indices in {name}.")
    for prefix in ("raw", "standardized"):
        all_neighbors = data[prefix + "_neighbors_all"]
        if (np.any(all_neighbors == np.arange(120)[:, None])
                or not np.array_equal(data[prefix + "_neighbors"], all_neighbors[target])):
            raise ValueError("Neighbors must exclude self and match the selected focal row.")
    overlap = np.array([len(set(raw) & set(standardized)) for raw, standardized in
                        zip(data["raw_neighbors_all"], data["standardized_neighbors_all"])])
    if not np.array_equal(data["overlap"], overlap) or target != int(np.argmin(overlap)):
        raise ValueError("The focal selection must preserve the original minimum-overlap rule.")
    return data


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "geometry_representation_neighborhoods.pdf"
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None
        )
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure33-", dir=directory) as temporary:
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
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight",
                   pad_inches=0.08, facecolor="white")
    return output


def simulation_report(data):
    target = int(data["target"])
    return {
        "figure": "3.3", "seed": 44, "n_observations": 120,
        "n_measured_variables": 3, "n_neighbors": 5,
        "model": {
            "clinical_score_sd": 1.0,
            "physiology": "0.45 * clinical_score + independent Gaussian innovation",
            "physiology_innovation_sd": 0.75,
            "biomarker_a": "1.1 * clinical_score + 0.25 * physiology + Gaussian noise of SD 0.32",
            "biomarker_b": "-0.25 * clinical_score + 0.95 * physiology + Gaussian noise of SD 0.32",
            "lab_mean": 1000, "lab_sd": 195, "lab_independent_of_generating_coordinates": True,
        },
        "standardization": "Column centering and division by sample SD with ddof=1.",
        "neighbor_metric": "Euclidean distance on all three raw or standardized measured variables, excluding self.",
        "displayed_measurement_columns_zero_based": [0, 2],
        "focal_selection": "First observation attaining minimum overlap between raw and standardized five-neighbor sets; deliberately selected to illustrate a contrast.",
        "focal_index_zero_based": target,
        "raw_neighbors_zero_based": data["raw_neighbors"].tolist(),
        "standardized_neighbors_zero_based": data["standardized_neighbors"].tolist(),
        "selected_neighbor_overlap": int(data["overlap"][target]),
        "reference_coordinates": "Known generating coordinates, not a learned embedding; not used to select neighbors or the focal observation.",
        "interpretation": "Scaling changes neighborhoods. The focal case is illustrative, not random or representative evidence that standardization always gives scientifically preferable neighbors. Biomarker B is used in distance but not displayed in panels (a) and (b).",
        "array_shapes": {key: list(value.shape) for key, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_representation_neighborhoods(data)
    try:
        output = save_figure(figure, FIGURE_DIR if output_dir is None else output_dir, cmyk=cmyk)
    finally:
        plt.close(figure)
    directory = DATA_DIR if data_dir is None else Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "simulation_inputs.npz", **data)
    (directory / "simulation_inputs.json").write_text(
        json.dumps(simulation_report(data), indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--recompute", action="store_true", help="Regenerate the seed-44 simulation, neighborhoods, and original focal choice.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
