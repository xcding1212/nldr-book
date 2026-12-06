"""Reproduce Figure 2.2: smoothed empirical distances and neighbor ratios."""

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
from matplotlib.ticker import ScalarFormatter
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import pairwise_distances

HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"
NAVY = "#17365D"
TEAL = "#008C95"
GOLD = "#D38B1F"
RUST = "#A84A3A"
INK = "#202124"
MUTED = "#5F6B73"


def relative_distance_samples(dimension: int, n_pairs: int, rng: np.random.Generator):
    """Sample Euclidean distances on a unit hypercube, scaled by their mean."""
    first = rng.random((n_pairs, dimension))
    second = rng.random((n_pairs, dimension))
    distances = np.linalg.norm(first - second, axis=1)
    return distances / distances.mean()


def nearest_farthest_ratios(
    dimensions: list[int], n_points: int, n_repetitions: int, rng: np.random.Generator
):
    """Estimate how distinguishable nearest neighbors remain across dimensions."""
    estimates = []
    for dimension in dimensions:
        repetitions = []
        for _ in range(n_repetitions):
            points = rng.random((n_points, dimension))
            distances = pairwise_distances(points)
            np.fill_diagonal(distances, np.nan)
            ratios = np.nanmin(distances, axis=1) / np.nanmax(distances, axis=1)
            repetitions.append(ratios.mean())
        estimates.append(repetitions)
    return np.asarray(estimates)


def compute_inputs():
    """Regenerate the original experiment with its original RNG call order."""
    rng = np.random.default_rng(2026)
    dimensions = [2, 5, 10, 20, 50, 100, 200]
    data = {
        "comparison_dimensions": np.array(dimensions),
        "ratio_samples": nearest_farthest_ratios(
            dimensions, n_points=280, n_repetitions=20, rng=rng),
    }
    for dimension in (2, 10, 50, 200):
        data[f"distance_p_{dimension}"] = relative_distance_samples(
            dimension, n_pairs=50_000, rng=rng)
    return data


def inputs(*, recompute=False):
    """Load reviewed simulated samples, or explicitly regenerate the experiment."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {name: archive[name].copy() for name in archive.files}
    else:
        data = compute_inputs()
    if (not np.array_equal(data["comparison_dimensions"], [2, 5, 10, 20, 50, 100, 200])
            or data["ratio_samples"].shape != (7, 20)
            or not np.all(np.isfinite(data["ratio_samples"]))
            or np.any(data["ratio_samples"] < 0) or np.any(data["ratio_samples"] > 1)):
        raise ValueError("The neighbor-ratio inputs are inconsistent.")
    for dimension in (2, 10, 50, 200):
        values = data[f"distance_p_{dimension}"]
        if (values.shape != (50_000,) or not np.all(np.isfinite(values))
                or np.any(values <= 0) or not np.isclose(values.mean(), 1, atol=1e-12, rtol=0)):
            raise ValueError(f"The normalized-distance input for p={dimension} is inconsistent.")
    return data


def distance_concentration_figure(data):
    """Retain the exact approved KDE construction, numerical results, and layout."""
    grid = np.linspace(0, 3, 1400)
    figure, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.85), constrained_layout=True)
    curve_statistics = []
    for dimension, color in zip((2, 10, 50, 200),
                                (TEAL, GOLD, RUST, NAVY)):
        values = data[f"distance_p_{dimension}"]
        np.testing.assert_allclose(values.mean(), 1, atol=1e-12)
        estimate = gaussian_kde(values, bw_method="scott")
        # Reflection at zero keeps this nonnegative-distance density normalized.
        density = estimate(grid) + estimate(-grid)
        mass = estimate.integrate_box_1d(0, 3) + estimate.integrate_box_1d(-3, 0)
        assert mass > .999
        assert np.all(density >= 0)
        left.plot(grid, density, linewidth=1.9, color=color, label=f"$p={dimension}$")
        curve_statistics.append({"dimension": dimension, "observations": len(values),
                                 "scott_factor": float(estimate.factor),
                                 "bandwidth": float(np.sqrt(estimate.covariance[0, 0])),
                                 "displayed_probability_mass": float(mass)})
    left.axvline(1, color=MUTED, linewidth=.9, linestyle="--", zorder=0)
    left.set_xlim(0, 3)
    left.set_ylim(bottom=0)
    left.set_title("(a) Normalized pairwise distances", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    left.set_xlabel("Distance / mean distance", fontsize=11, fontweight="bold")
    left.set_ylabel("Density", fontsize=11, fontweight="bold")
    left.legend(frameon=False, fontsize=9.5, title="Dimension", title_fontsize=9.5)

    dimensions = data["comparison_dimensions"]
    samples = data["ratio_samples"]
    means = samples.mean(axis=1)
    lower, upper = np.quantile(samples, [.1, .9], axis=1)
    right.fill_between(dimensions, lower, upper, color=TEAL, alpha=.18,
                       label="10th-90th percentile")
    right.plot(dimensions, means, "o-", color=TEAL, linewidth=1.9,
               markersize=4.5, label="Mean ratio")
    right.set_xscale("log")
    right.set_xticks(dimensions)
    right.xaxis.set_major_formatter(ScalarFormatter())
    right.minorticks_off()
    right.set_ylim(0, 1.03)
    right.set_title("(b) Nearest/farthest distance ratio", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    right.set_xlabel(r"Ambient dimension $p$", fontsize=11, fontweight="bold")
    right.set_ylabel("Mean nearest/farthest ratio", fontsize=11, fontweight="bold")
    right.legend(frameon=False, fontsize=9, loc="lower right")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=10, colors=MUTED)
        for coordinate in (axis.xaxis, axis.yaxis):
            for label in coordinate.get_ticklabels():
                label.set_fontweight("bold")
    return figure, curve_statistics


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "curse_distance_concentration.pdf"
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        if cmyk:
            ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
                (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
                 if (path := shutil.which(name))), None
            )
            if ghostscript is None:
                raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
            with tempfile.TemporaryDirectory(prefix=".figure22-", dir=directory) as temporary:
                rgb = Path(temporary) / "source.pdf"
                converted = Path(temporary) / "cmyk.pdf"
                figure.savefig(rgb, bbox_inches="tight")
                subprocess.run([
                    ghostscript, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
                    "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
                    "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
                    "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
                    "-dAutoRotatePages=/None", f"-sOutputFile={converted}", str(rgb),
                ], check=True, capture_output=True, text=True)
                shutil.copyfile(converted, output)
        else:
            figure.savefig(output, bbox_inches="tight")
        figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    return output


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure, statistics = distance_concentration_figure(data)
    try:
        output = save_figure(figure, FIGURE_DIR if output_dir is None else output_dir, cmyk=cmyk)
    finally:
        plt.close(figure)
    directory = DATA_DIR if data_dir is None else Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "simulation_inputs.npz", **data)
    report = {
        "figure": "2.2", "seed": 2026, "n_pairs_per_dimension": 50000,
        "pair_dimensions": [2, 10, 50, 200],
        "comparison_dimensions": data["comparison_dimensions"].tolist(),
        "right_panel_n_points": 280, "right_panel_repetitions": 20,
        "density_method": "Gaussian KDE, Scott rule, reflection at zero; no display-window renormalization.",
        "curves": statistics,
        "right_panel_mean_ratios": data["ratio_samples"].mean(axis=1).tolist(),
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (directory / "simulation_inputs.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--recompute", action="store_true", help="Regenerate the original simulation instead of using reviewed inputs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
