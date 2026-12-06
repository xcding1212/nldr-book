"""Reproduce Figure 3.2: ambient dimension and dominant directions."""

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
TEAL = "#008C95"
GOLD = "#D38B1F"
INK = "#202124"
MUTED = "#5F6B73"



def simulate_high_dimensional_data(
    n_observations: int = 360,
    n_features: int = 50,
    seed: int = 31,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate 50 observed features driven mainly by two latent factors."""
    rng = np.random.default_rng(seed)

    # Two correlated factors with an independent innovation in the second create
    # two dominant directions while preserving a realistic, noisy data cloud.
    factor_1 = rng.normal(0.0, 1.25, n_observations)
    factor_2 = 0.55 * factor_1 + rng.normal(0.0, 0.75, n_observations)
    factors = np.column_stack((factor_1, factor_2))

    loadings = rng.normal(0.0, 0.16, size=(2, n_features))
    loadings[0, :25] += rng.uniform(0.7, 1.15, size=25)
    loadings[1, 25:] += rng.uniform(0.5, 0.9, size=25)
    noise = rng.normal(0.0, 0.42, size=(n_observations, n_features))
    data = factors @ loadings + noise
    return data, factor_1


def principal_components(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two PC scores and the full explained-variance proportions."""
    standardized = (data - data.mean(axis=0)) / data.std(axis=0, ddof=1)
    _, singular_values, right_vectors = np.linalg.svd(standardized, full_matrices=False)
    scores = standardized @ right_vectors[:2].T
    explained_variance = singular_values**2 / (len(data) - 1)
    explained_proportion = explained_variance / explained_variance.sum()
    return scores, explained_proportion


def style_axis(axis: plt.Axes) -> None:
    """Use readable, bold labels consistently across all panels."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=11.5, length=3, width=0.8)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontweight("bold")


def prepare_ambient_effective_dimension_data():
    """Preserve the original observations and PCA; sort only the heatmap."""
    data, factor_1 = simulate_high_dimensional_data()
    scores, explained_proportion = principal_components(data)
    standardized = (data - data.mean(axis=0)) / data.std(axis=0, ddof=1)
    return {
        "observations": data, "factor_1": factor_1, "standardized": standardized,
        "scores": scores, "explained_proportion": explained_proportion,
        "display_order": np.argsort(factor_1, kind="stable"),
    }


def plot_ambient_effective_dimension(data):
    """Keep plotting areas equal and all scales outside the data panels."""
    figure = plt.figure(figsize=(9.0, 4.5), facecolor="white")
    grid = figure.add_gridspec(
        2, 3, height_ratios=(1, 0.30), left=0.075, right=0.985,
        bottom=0.075, top=0.90, wspace=0.55, hspace=0.46,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(3)]
    strips = [figure.add_subplot(grid[1, column]) for column in range(3)]
    for strip in strips:
        strip.set_axis_off()

    standardized = data["standardized"]
    n_observations, n_features = standardized.shape

    heatmap = axes[0].imshow(
        standardized[data["display_order"]].T,
        aspect="auto",
        cmap="coolwarm",
        vmin=-2.4,
        vmax=2.4,
        interpolation="nearest",
    )
    axes[0].set_xlabel("Ordered observations", fontsize=12.5, fontweight="bold")
    axes[0].set_ylabel("Variable", fontsize=12.5, fontweight="bold")
    feature_ticks = np.array([1, 10, 20, 30, 40, n_features])
    axes[0].set_yticks(feature_ticks - 1, labels=feature_ticks)
    observation_ticks = np.array([1, 120, 240, n_observations])
    axes[0].set_xticks(observation_ticks - 1, labels=observation_ticks)
    heatmap_scale = strips[0].inset_axes([0.02, 0.66, 0.96, 0.22])
    colorbars = [figure.colorbar(heatmap, cax=heatmap_scale, orientation="horizontal",
                                ticks=(-2, 0, 2), extend="both")]
    colorbars[0].set_label("Standardized value", fontsize=12, fontweight="bold", labelpad=4)

    scores = data["scores"]
    scatter = axes[1].scatter(
        scores[:, 0],
        scores[:, 1],
        c=data["factor_1"],
        cmap="viridis",
        s=16,
        alpha=0.78,
        linewidths=0,
    )
    axes[1].set_xlabel("PC 1", fontsize=12.5, fontweight="bold")
    axes[1].set_ylabel("PC 2", fontsize=12.5, fontweight="bold")
    factor_scale = strips[1].inset_axes([0.02, 0.66, 0.96, 0.22])
    colorbars.append(figure.colorbar(scatter, cax=factor_scale, orientation="horizontal",
                                    ticks=(-3, 0, 3)))
    colorbars[1].set_label("Generating factor 1", fontsize=12, fontweight="bold", labelpad=4)
    for colorbar in colorbars:
        colorbar.ax.tick_params(labelsize=11.5, colors=MUTED, length=3, pad=2)
        colorbar.outline.set_linewidth(0.7)
        for label in colorbar.ax.get_xticklabels():
            label.set_fontweight("bold")

    explained_proportion = data["explained_proportion"]
    components = np.arange(1, len(explained_proportion) + 1)
    colors = [TEAL, GOLD] + ["#BFC7CE"] * (len(components) - 2)
    axes[2].bar(components, 100 * explained_proportion, color=colors, width=0.74)
    axes[2].set_xlabel("Principal component", fontsize=12.5, fontweight="bold")
    axes[2].set_ylabel("Variance explained (%)", fontsize=12.5, fontweight="bold")
    axes[2].set_xticks([1, 10, 20, 30, 40, 50])
    axes[2].set_xlim(0.2, len(components) + 0.7)
    axes[2].set_ylim(0, max(32, 1.14 * 100 * explained_proportion[0]))
    strips[2].text(
        0.5, 0.5,
        f"PC 1 + PC 2\n{100 * explained_proportion[:2].sum():.1f}% of total variance",
        ha="center",
        va="center",
        color=INK,
        fontsize=12,
        fontweight="bold",
    )
    for axis, title in zip(axes, (
        "(a) Observed variables", "(b) PCA representation", "(c) Explained variance",
    )):
        axis.set_title(title, color=NAVY, fontsize=12, fontweight="bold", pad=11)
        style_axis(axis)
    return figure


def inputs(*, recompute=False):
    """Use the approved data and PCA coordinates unless regeneration is requested."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
    else:
        data = prepare_ambient_effective_dimension_data()
    shapes = {
        "observations": (360, 50), "factor_1": (360,), "standardized": (360, 50),
        "scores": (360, 2), "explained_proportion": (50,), "display_order": (360,),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected simulation input fields.")
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"Inconsistent archived {name}.")
    order = data["display_order"]
    if (not np.issubdtype(order.dtype, np.integer)
            or not np.array_equal(order, np.argsort(data["factor_1"], kind="stable"))):
        raise ValueError("Heatmap order must sort the known first generating factor.")
    explained = data["explained_proportion"]
    if np.any(explained < 0) or not np.isclose(explained.sum(), 1):
        raise ValueError("Explained variance must be a nonnegative proportion summing to one.")
    return data


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "geometry_ambient_effective_dimension.pdf"
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None
        )
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure32-", dir=directory) as temporary:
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
        "figure": "3.2", "seed": 31, "n_observations": 360, "n_features": 50,
        "model": {
            "factor_1_sd": 1.25, "factor_2": "0.55 * factor_1 + independent Gaussian innovation",
            "factor_2_innovation_sd": 0.75, "base_loading_sd": 0.16,
            "first_loading_row_columns_1_to_25_uniform_increment": [0.7, 1.15],
            "second_loading_row_columns_26_to_50_uniform_increment": [0.5, 0.9],
            "noise_sd": 0.42,
        },
        "standardization": "Column centering and division by sample SD with ddof=1.",
        "pca": "SVD of the same standardized 360-by-50 data; scores = Z @ V[:, :2].",
        "heatmap_ordering": "All columns ordered by the known first generating factor; variable order is unchanged. This is a display ordering, not inferred from PCA.",
        "heatmap_color_limits": [-2.4, 2.4], "colorbar_extensions_indicate_clipping": True,
        "first_two_explained_variance_percent": float(100 * data["explained_proportion"][:2].sum()),
        "observed_matrix_rank": int(np.linalg.matrix_rank(data["observations"])),
        "interpretation": "Two dominant directions in a two-factor signal model, not an exactly rank-two noisy observed dataset. Panel (b) colors are the known generating factor, not estimated latent coordinates. All 50 variance components are shown.",
        "array_shapes": {key: list(value.shape) for key, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_ambient_effective_dimension(data)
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
    parser.add_argument("--recompute", action="store_true", help="Regenerate the seed-31 simulation and recompute PCA.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
