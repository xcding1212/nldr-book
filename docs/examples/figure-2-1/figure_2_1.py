"""Reproduce Figure 2.1: local coverage versus ambient dimension."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
DATA_DIR = HERE / "outputs/data"
SEED = 20260831
N_SAMPLES = 200
RADIUS = 0.08
N_MONTE_CARLO = 200_000
DIMENSIONS = tuple(range(1, 21))
NAVY = "#17365D"


def covered_count(points, queries, radius):
    """Count test locations in the union of closed Euclidean radius balls."""
    points, queries = np.asarray(points), np.asarray(queries)
    if points.ndim != 2 or queries.ndim != 2 or points.shape[1] != queries.shape[1]:
        raise ValueError("Sample and test locations must have matching dimensions.")
    if len(points) == 0 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Use a nonempty sample and a finite positive radius.")
    distances, _ = cKDTree(points).query(
        queries, k=1, eps=0, p=2,
        distance_upper_bound=np.nextafter(float(radius), np.inf), workers=1,
    )
    return int(np.count_nonzero(distances <= radius))


def run_experiment(dimensions=DIMENSIONS, *, n_samples=N_SAMPLES, radius=RADIUS,
                   n_queries=N_MONTE_CARLO, seed=SEED):
    """Use common random locations to make a controlled comparison across p."""
    dimensions = np.asarray(tuple(dimensions))
    if (dimensions.ndim != 1 or not len(dimensions)
            or not np.issubdtype(dimensions.dtype, np.integer)
            or np.any(dimensions < 1) or np.any(np.diff(dimensions) <= 0)):
        raise ValueError("Dimensions must be distinct, increasing positive integers.")
    if n_samples < 1 or n_queries < 1 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Sample sizes and radius must be positive.")
    rng = np.random.default_rng(seed)
    points = rng.random((n_samples, int(dimensions[-1])))
    queries = rng.random((n_queries, int(dimensions[-1])))
    counts = np.array([covered_count(points[:, :p], queries[:, :p], radius)
                       for p in dimensions], dtype=np.int64)
    return {
        "dimensions": dimensions, "covered_counts": counts,
        "coverage_percent": 100.0 * counts / n_queries, "sample_points": points,
        "n_samples": n_samples, "radius": radius, "n_queries": n_queries, "seed": seed,
    }


def coverage_figure(result):
    """Draw the requested linear percentage curve without artificial floors."""
    dimensions = result["dimensions"]
    percentages = result["coverage_percent"]
    zero = result["covered_counts"] == 0
    figure, axis = plt.subplots(figsize=(7.1, 3.9), constrained_layout=True)
    axis.plot(dimensions, percentages, color=NAVY, linewidth=1.9, zorder=2, clip_on=False)
    axis.scatter(dimensions[~zero], percentages[~zero], s=40, color=NAVY,
                 label="Coverage estimate", zorder=3, clip_on=False)
    if np.any(zero):
        axis.scatter(dimensions[zero], percentages[zero], s=40, facecolors="white",
                     edgecolors=NAVY, linewidths=1.3, label="No covered test points",
                     zorder=3, clip_on=False)
    axis.set_xlabel(r"Ambient dimension $p$", fontsize=12, fontweight="bold", labelpad=9)
    axis.set_ylabel("Space covered (%)", fontsize=12, fontweight="bold", labelpad=9)
    axis.set_xlim(dimensions[0] - .5, dimensions[-1] + .5)
    axis.set_ylim(0, 100)
    axis.set_xticks(dimensions)
    axis.set_yticks(np.arange(0, 101, 20))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines["bottom"].set_position(("outward", 6))
    axis.spines["left"].set_position(("outward", 3))
    axis.tick_params(labelsize=10, colors="#394650")
    for coordinate in (axis.xaxis, axis.yaxis):
        for label in coordinate.get_ticklabels():
            label.set_fontweight("bold")
    axis.grid(axis="y", color="#D9E2F0", linewidth=.7)
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", frameon=False, fontsize=10)
    return figure


def save_results(result, directory):
    """Retain counts, the sample, and the seed needed to reproduce the test set."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "coverage_results.npz", **result)
    report = {key: (value.tolist() if isinstance(value, np.ndarray) else value)
              for key, value in result.items() if key != "sample_points"}
    report.update(
        figure="2.1", monte_carlo_resolution_percent=100.0 / result["n_queries"],
        zero_hit_dimensions=result["dimensions"][result["covered_counts"] == 0].tolist(),
        coupling="All dimensions use coordinate prefixes of one shared sample and test set.",
        zero_note="No covered test points means a zero Monte Carlo estimate, not proof of zero true coverage.",
    )
    (directory / "coverage_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "curse_coverage.pdf"
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        if cmyk:
            ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
                (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
                 if (path := shutil.which(name))), None
            )
            if ghostscript is None:
                raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
            with tempfile.TemporaryDirectory(prefix=".figure21-", dir=directory) as temporary:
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


def main(output_dir=None, *, data_dir=None, cmyk=True):
    result = run_experiment()
    report = save_results(result, DATA_DIR if data_dir is None else data_dir)
    figure = coverage_figure(result)
    try:
        output = save_figure(figure, FIGURE_DIR if output_dir is None else output_dir, cmyk=cmyk)
    finally:
        plt.close(figure)
    print("Coverage percentages:", report["coverage_percent"])
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk)
