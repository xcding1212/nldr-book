"""Reproduce Figure 3.1: separated groups, continuous variation, and branching."""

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
import numpy as np

HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"
NAVY = "#17365D"
MUTED = "#5F6B73"
TEAL = "#008C95"
GOLD = "#D38B1F"
CORAL = "#C65D45"



def _elliptical_cluster(rng, center, scales, angle, size):
    """Sample an anisotropic cluster at a specified orientation."""
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return rng.normal(size=(size, 2)) @ np.diag(scales) @ rotation.T + center


def make_simulation_data():
    """Retain the original seed-23 examples without changing any observations."""
    rng = np.random.default_rng(23)

    clusters = [
        _elliptical_cluster(rng, np.array([-1.7, 0.7]), (0.42, 0.18), -0.45, 260),
        _elliptical_cluster(rng, np.array([0.05, -0.9]), (0.36, 0.22), 0.25, 260),
        _elliptical_cluster(rng, np.array([1.55, 0.85]), (0.45, 0.17), 0.62, 260),
    ]

    trajectory = np.linspace(-3.2, 3.2, 780)
    continuum = np.column_stack(
        (
            trajectory + rng.normal(0, 0.12, len(trajectory)),
            0.55 * np.sin(1.2 * trajectory) + rng.normal(0, 0.16, len(trajectory)),
        )
    )

    trunk = np.linspace(0.0, 1.55, 220)
    branch = np.linspace(0.0, 2.2, 270)
    trunk_points = np.column_stack(
        (trunk + rng.normal(0, 0.06, len(trunk)), rng.normal(0, 0.07, len(trunk)))
    )
    upper_branch = np.column_stack(
        (
            1.55 + branch + rng.normal(0, 0.065, len(branch)),
            0.12 + 0.57 * branch + rng.normal(0, 0.075, len(branch)),
        )
    )
    lower_branch = np.column_stack(
        (
            1.55 + branch + rng.normal(0, 0.065, len(branch)),
            -0.12 - 0.57 * branch + rng.normal(0, 0.075, len(branch)),
        )
    )

    return {
        "clusters": np.stack(clusters),
        "trajectory": trajectory,
        "continuum": continuum,
        "trunk_points": trunk_points,
        "upper_branch": upper_branch,
        "lower_branch": lower_branch,
    }


def _style_simulation_axis(axis):
    axis.set_xlabel("Coordinate 1", fontsize=12.5, fontweight="bold")
    axis.set_ylabel("Coordinate 2", fontsize=12.5, fontweight="bold")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=11.5, length=3, width=0.8)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontweight("bold")


def plot_simulation(data):
    """Reserve a separate lower strip for legends and the continuous scale."""
    figure = plt.figure(figsize=(9.0, 4.5), facecolor="white")
    grid = figure.add_gridspec(
        2, 3, height_ratios=(1, 0.30), left=0.075, right=0.985,
        bottom=0.075, top=0.90, wspace=0.55, hspace=0.46,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(3)]
    strips = [figure.add_subplot(grid[1, column]) for column in range(3)]
    for strip in strips:
        strip.set_axis_off()

    for points, color, label in zip(
        data["clusters"], (TEAL, GOLD, CORAL), ("Group 1", "Group 2", "Group 3")
    ):
        axes[0].scatter(points[:, 0], points[:, 1], s=11, color=color, alpha=0.78,
                        linewidths=0, label=label)

    continuum = data["continuum"]
    scatter = axes[1].scatter(continuum[:, 0], continuum[:, 1], c=data["trajectory"],
                              cmap="viridis", s=11, alpha=0.80, linewidths=0)
    scale_axis = strips[1].inset_axes([0.02, 0.66, 0.96, 0.22])
    colorbar = figure.colorbar(scatter, cax=scale_axis, orientation="horizontal",
                              ticks=(-3, 0, 3))
    colorbar.set_label("Underlying factor", fontsize=12, fontweight="bold", labelpad=4)
    colorbar.ax.tick_params(labelsize=11.5, colors=MUTED, length=3, pad=2)
    colorbar.outline.set_linewidth(0.7)
    for label in colorbar.ax.get_xticklabels():
        label.set_fontweight("bold")

    for points, color, label in (
        (data["trunk_points"], MUTED, "Shared origin"),
        (data["upper_branch"], TEAL, "Branch A"),
        (data["lower_branch"], CORAL, "Branch B"),
    ):
        axes[2].scatter(points[:, 0], points[:, 1], s=11, color=color, alpha=0.78,
                        linewidths=0, label=label)

    for axis, title in zip(axes, (
        "(a) Separated groups", "(b) Continuous variation", "(c) Branching structure",
    )):
        axis.set_title(title, color=NAVY, fontsize=12, fontweight="bold", pad=11)
        _style_simulation_axis(axis)
    for index in (0, 2):
        handles, labels = axes[index].get_legend_handles_labels()
        strips[index].legend(
            handles, labels, loc="center", frameon=False, fontsize=11.5,
            markerscale=2.5, handletextpad=0.5, labelspacing=0.35, borderaxespad=0,
        )
    return figure


def inputs(*, recompute=False):
    """Use the approved observations unless regeneration is requested."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
    else:
        data = make_simulation_data()
    shapes = {
        "clusters": (3, 260, 2), "trajectory": (780,),
        "continuum": (780, 2), "trunk_points": (220, 2),
        "upper_branch": (270, 2), "lower_branch": (270, 2),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected simulation input fields.")
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"Inconsistent archived {name}.")
    return data


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "geometry_patterns_simulation.pdf"
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None
        )
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure31-", dir=directory) as temporary:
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
    return {
        "figure": "3.1", "seed": 23,
        "sample_counts": {"separated_groups": 780, "continuous_variation": 780,
                          "branching_structure": 760},
        "cluster_parameters": [
            {"center": [-1.7, 0.7], "scales": [0.42, 0.18], "angle": -0.45, "size": 260},
            {"center": [0.05, -0.9], "scales": [0.36, 0.22], "angle": 0.25, "size": 260},
            {"center": [1.55, 0.85], "scales": [0.45, 0.17], "angle": 0.62, "size": 260},
        ],
        "continuous_parameters": {"factor_range": [-3.2, 3.2], "size": 780,
                                  "horizontal_noise_sd": 0.12, "vertical_noise_sd": 0.16,
                                  "amplitude": 0.55, "frequency": 1.2},
        "branch_parameters": {"trunk_range": [0.0, 1.55], "trunk_size": 220,
                              "branch_range": [0.0, 2.2], "each_branch_size": 270,
                              "trunk_x_noise_sd": 0.06, "trunk_y_noise_sd": 0.07,
                              "branch_x_noise_sd": 0.065, "branch_y_noise_sd": 0.075,
                              "branch_y_offset": 0.12, "branch_slope": 0.57},
        "interpretation": "Three separate two-dimensional simulated datasets, not three embeddings of the same observations. Group and branch colors are categorical. Only panel (b) uses a continuous factor color scale. Coordinate units are arbitrary; the branches do not establish temporal or biological direction.",
        "array_shapes": {key: list(value.shape) for key, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_simulation(data)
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
    parser.add_argument("--recompute", action="store_true", help="Regenerate all three original simulations with seed 23.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
