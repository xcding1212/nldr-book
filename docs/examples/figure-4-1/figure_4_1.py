"""Reproduce Figure 4.1: a schematic of technical variation in imaging."""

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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np

HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"
NAVY = "#17365D"
MUTED = "#697386"



def state_colormap():
    return LinearSegmentedColormap.from_list(
        "biological_state", ["#2166AC", "#76B7B2", "#F1B555", "#B54848"],
    )


def make_schematic_data(seed=20260906):
    """Retain the original latent curve and noise; interleave sites along state."""
    rng = np.random.default_rng(seed)
    state = np.linspace(0.05, 0.95, 44)
    latent_x = state
    latent_y = 0.32 + 0.24 * np.sin(1.15 * np.pi * (state - 0.12)) + 0.20 * state
    latent = np.column_stack((latent_x, latent_y))
    noise_x = rng.normal(0, 0.045, size=state.size)
    noise_y = rng.normal(0, 0.055, size=state.size)
    base_observed = np.column_stack((latent_x + noise_x, latent_y + noise_y))

    # Interleaving removes the original site-by-severity split.
    site = np.arange(state.size, dtype=np.int64) % 2
    observed = base_observed.copy()
    observed[site == 1, 0] += 0.24
    observed[site == 1, 1] -= 0.12
    return {
        "state": state, "latent_coordinates": latent,
        "noise": np.column_stack((noise_x, noise_y)),
        "base_observed_coordinates": base_observed,
        "site": site, "site_shift": np.array([0.24, -0.12]),
        "observed_coordinates": observed,
    }


def add_panel_title(axis, title):
    axis.set_title(title, color=NAVY, fontsize=12, fontweight="bold", pad=12)


def plot_schematic(data):
    """Share one color normalization, coordinate scale, and site identity."""
    figure = plt.figure(figsize=(9.0, 3.8), facecolor="white")
    grid = figure.add_gridspec(
        2, 3, width_ratios=(1, 0.22, 1), height_ratios=(1, 0.25),
        left=0.035, right=0.985, bottom=0.09, top=0.86,
        wspace=0.045, hspace=0.30,
    )
    left = figure.add_subplot(grid[0, 0])
    arrow_axis = figure.add_subplot(grid[0, 1])
    right = figure.add_subplot(grid[0, 2])
    scale_strip = figure.add_subplot(grid[1, 0])
    legend_strip = figure.add_subplot(grid[1, 2])
    for axis in (left, arrow_axis, right, scale_strip, legend_strip):
        axis.set_axis_off()
        axis.set_facecolor("white")

    state = data["state"]
    site = data["site"]
    latent = data["latent_coordinates"]
    observed = data["observed_coordinates"]
    cmap = state_colormap()
    norm = Normalize(vmin=float(state.min()), vmax=float(state.max()))

    left.plot(latent[:, 0], latent[:, 1], color="#C7D0DA", linewidth=1.7, zorder=1)
    combined = np.vstack((latent, observed))
    low = combined.min(axis=0) - np.array([0.09, 0.10])
    high = combined.max(axis=0) + np.array([0.09, 0.10])
    for axis, coordinates, title, marker_size in (
        (left, latent, "(a) Latent clinical structure", 30),
        (right, observed, "(b) Observed imaging features", 50),
    ):
        for identity, marker in ((0, "o"), (1, "s")):
            mask = site == identity
            axis.scatter(
                coordinates[mask, 0], coordinates[mask, 1], c=state[mask],
                cmap=cmap, norm=norm, s=marker_size, marker=marker,
                edgecolors="white", linewidths=0.65, zorder=2,
            )
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_aspect("equal", adjustable="box")
        add_panel_title(axis, title)

    arrow_axis.text(0.5, 0.68, "Technical\nvariation", ha="center", va="center",
                    fontsize=12.5, fontweight="bold", color=NAVY)
    arrow_axis.add_patch(FancyArrowPatch(
        (0.06, 0.47), (0.94, 0.47), arrowstyle="->", mutation_scale=18,
        linewidth=1.8, color="#8A98A7", transform=arrow_axis.transAxes,
    ))

    scale_axis = scale_strip.inset_axes([0.08, 0.56, 0.84, 0.25])
    colorbar = figure.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=scale_axis, orientation="horizontal",
        ticks=(float(state.min()), float(state.max())),
    )
    colorbar.set_ticklabels(["Lower", "Higher"])
    colorbar.set_label("Simulated clinical state", fontsize=11.5,
                       fontweight="bold", labelpad=4)
    colorbar.ax.tick_params(labelsize=10.5, colors=MUTED, length=2.5, pad=2)
    colorbar.outline.set_linewidth(0.7)
    for label in colorbar.ax.get_xticklabels():
        label.set_fontweight("bold")

    handles = [
        Line2D([], [], linestyle="None", marker=marker, markersize=8.5,
               markerfacecolor="#9AA6B2", markeredgecolor="#425466",
               markeredgewidth=0.65, label=f"Site {identity + 1}")
        for identity, marker in ((0, "o"), (1, "s"))
    ]
    legend = legend_strip.legend(
        handles=handles, title="Imaging site", ncol=2, frameon=False,
        loc="center", fontsize=11.5, title_fontsize=11.5,
        handletextpad=0.5, columnspacing=1.5, borderaxespad=0,
    )
    legend.get_title().set_fontweight("bold")
    return figure


def inputs(*, recompute=False):
    """Load the reviewed constructed example unless regeneration is requested."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
    else:
        data = make_schematic_data()
    shapes = {
        "state": (44,), "latent_coordinates": (44, 2), "noise": (44, 2),
        "base_observed_coordinates": (44, 2), "site": (44,), "site_shift": (2,),
        "observed_coordinates": (44, 2),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected schematic input fields.")
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"Inconsistent archived {name}.")
    if (not np.issubdtype(data["site"].dtype, np.integer)
            or not np.array_equal(data["site"], np.arange(44) % 2)):
        raise ValueError("Site identities must preserve the reviewed interleaved construction.")
    if not np.array_equal(data["state"], np.linspace(0.05, 0.95, 44)):
        raise ValueError("The clinical-state grid must match the reviewed schematic.")
    if not np.allclose(data["base_observed_coordinates"],
                       data["latent_coordinates"] + data["noise"], rtol=1e-14, atol=1e-14):
        raise ValueError("Pre-site coordinates must equal the latent curve plus the recorded noise.")
    expected = data["base_observed_coordinates"] + data["site"][:, None] * data["site_shift"]
    if not np.allclose(data["observed_coordinates"], expected, rtol=1e-14, atol=1e-14):
        raise ValueError("Observed coordinates must preserve the recorded site shift.")
    return data


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "measurement_noise_schematic.pdf"
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None
        )
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure41-", dir=directory) as temporary:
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
        "figure": "4.1", "seed": 20260906, "n_observations": 44, "n_sites": 2,
        "observations_per_site": np.bincount(data["site"]).tolist(),
        "state_grid": {"start": 0.05, "stop": 0.95, "size": 44},
        "latent_curve": "x=t; y=0.32 + 0.24*sin(1.15*pi*(t-0.12)) + 0.20*t",
        "coordinate_noise_sd": [0.045, 0.055],
        "site_2_shift": data["site_shift"].tolist(),
        "site_assignment": "Alternating site identities along the state sequence; a balanced construction, not randomized site allocation.",
        "color_normalization": [float(data["state"].min()), float(data["state"].max())],
        "color_mapping": "One shared normalization and colormap for both sites in both panels.",
        "site_markers": {"0": "circle", "1": "square"},
        "marker_sizes_points_squared": {"latent": 30, "observed": 50},
        "marker_size_meaning": "Legibility only; not data encoding.",
        "technical_variation_label": {"fontsize": 12.5, "fontweight": "bold", "color": NAVY},
        "interpretation": "Constructed schematic, not real imaging data. The curve is hypothetical, sites are interleaved across state, and no neighborhood graph or embedding-error calculation is performed.",
        "array_shapes": {key: list(value.shape) for key, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_schematic(data)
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
    parser.add_argument("--recompute", action="store_true", help="Regenerate the seed-20260906 schematic with interleaved sites.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
