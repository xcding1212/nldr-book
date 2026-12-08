"""Reproduce Figure 5.1: a noiseless map from latent coordinates to a surface."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

# Generate a vector figure without requiring an interactive display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import colormaps, cm, colors
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import numpy as np


HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
ROOT = PUBLISHER_DIR.parent if PUBLISHER_DIR else HERE
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"

NAVY = "#17365D"
INK = "#202124"
MUTED = "#5F6B73"


def latent_grid(n_first: int = 32, n_second: int = 19) -> tuple[np.ndarray, np.ndarray]:
    """Return a regular latent grid whose first coordinate determines color."""
    first = np.linspace(0.0, 1.0, n_first)
    second = np.linspace(0.0, 1.0, n_second)
    return np.meshgrid(first, second)


def smooth_embedding(
    first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map a latent square smoothly to a two-dimensional rolled surface in R^3."""
    angle = 1.45 * np.pi * (1.0 + 2.0 * first)
    radius = 0.72 + 0.20 * angle
    coordinate_1 = radius * np.cos(angle)
    coordinate_2 = 2.25 * (second - 0.5)
    coordinate_3 = radius * np.sin(angle)
    return coordinate_1, coordinate_2, coordinate_3


def style_2d_axis(axis: plt.Axes) -> None:
    """Keep the latent-coordinate grid readable at book size."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=10.5, width=0.9, length=3.5)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontweight("bold")
    axis.set_aspect("equal", adjustable="box")


def make_mapping_data() -> dict[str, np.ndarray]:
    """Preserve the 608 observations; evaluate a separate mesh for drawing."""
    latent_1, latent_2 = latent_grid()
    observed = smooth_embedding(latent_1, latent_2)
    surface_1, surface_2 = latent_grid(n_first=192, n_second=32)
    surface_observed = smooth_embedding(surface_1, surface_2)
    return {
        "latent_1": latent_1, "latent_2": latent_2,
        **{f"observed_{j}": value for j, value in enumerate(observed, start=1)},
        "surface_latent_1": surface_1, "surface_latent_2": surface_2,
        **{f"surface_observed_{j}": value for j, value in enumerate(surface_observed, start=1)},
    }


def projected_coordinate_directions(axis: plt.Axes) -> np.ndarray:
    """Project positive coordinate directions near the displayed volume center."""
    axis.apply_aspect()
    limits = np.asarray((axis.get_xlim3d(), axis.get_ylim3d(), axis.get_zlim3d()))
    center = limits.mean(axis=1)
    step = 1e-5 * float(np.min(np.ptp(limits, axis=1)))
    points = np.vstack((center, center + step * np.eye(3)))
    projected = np.column_stack(proj3d.proj_transform(
        points[:, 0], points[:, 1], points[:, 2], axis.get_proj(),
    )[:2])
    screen = axis.transData.transform(projected)
    return (screen[1:] - screen[0]) / step


def add_coordinate_key(figure: plt.Figure, observed_axis: plt.Axes) -> plt.Axes:
    """Draw an orientation key, not a numerical data origin or scale."""
    key = figure.add_axes([0.82, 0.17, 0.16, 0.22], label="observed-coordinate-key")
    key.set_xlim(-1.25, 1.25)
    key.set_ylim(-0.75, 1.20)
    key.set_aspect("equal", adjustable="box")
    key.set_axis_off()
    directions = projected_coordinate_directions(observed_axis)
    scale = 0.95 / np.max(np.linalg.norm(directions, axis=1))
    origin = np.array([0.0, -0.50])
    for index, direction in enumerate(directions, start=1):
        endpoint = origin + scale * direction
        arrow = FancyArrowPatch(
            origin, endpoint, arrowstyle="-|>", mutation_scale=12,
            linewidth=1.25, color="#4A5866", shrinkA=0, shrinkB=0,
            transform=key.transData,
        )
        arrow.set_gid(f"coordinate-direction-x{index}")
        key.add_patch(arrow)
        unit = direction / np.linalg.norm(direction)
        position = endpoint + 0.16 * unit
        horizontal = "left" if unit[0] > 0.1 else "right" if unit[0] < -0.1 else "center"
        key.text(
            *position, rf"$\mathbf{{x}}_{index}$", fontsize=11.5,
            color=INK, ha=horizontal, va="bottom" if unit[1] >= 0 else "top",
        )
    key.plot(*origin, marker="o", markersize=2.4, color="#4A5866", linestyle="none")
    return key


def plot_mapping(data: dict[str, np.ndarray]) -> plt.Figure:
    """Display the same mapping, with a faint surface and one state scale."""
    figure = plt.figure(figsize=(9.2, 4.5), facecolor="white")
    latent_axis = figure.add_axes([0.065, 0.30, 0.31, 0.59])
    observed_axis = figure.add_axes(
        [0.49, 0.27, 0.49, 0.65], projection="3d", computed_zorder=False,
    )
    arrow_axis = figure.add_axes([0.39, 0.40, 0.12, 0.30])
    arrow_axis.set_axis_off()
    color_axis = figure.add_axes([0.29, 0.125, 0.43, 0.030])

    cmap = colormaps.get_cmap("viridis")
    norm = colors.Normalize(vmin=0.0, vmax=1.0)
    first = data["latent_1"].ravel()
    second = data["latent_2"].ravel()
    latent_axis.scatter(
        first, second, c=first, cmap=cmap, norm=norm, s=18,
        edgecolors="white", linewidths=0.25, zorder=2,
    )
    latent_axis.set_xlabel(r"$\mathbf{z}_1$", fontsize=12, labelpad=5)
    latent_axis.set_ylabel(r"$\mathbf{z}_2$", fontsize=12, labelpad=5)
    latent_axis.set_xlim(-0.06, 1.06)
    latent_axis.set_ylim(-0.06, 1.06)
    latent_axis.set_xticks([0.0, 0.5, 1.0], labels=["0", "0.5", "1"])
    latent_axis.set_yticks([0.0, 0.5, 1.0], labels=["0", "0.5", "1"])
    style_2d_axis(latent_axis)

    surface = [data[f"surface_observed_{j}"] for j in (1, 2, 3)]
    observed = [data[f"observed_{j}"].ravel() for j in (1, 2, 3)]
    surface_artist = observed_axis.plot_surface(
        *surface, facecolors=cmap(norm(data["surface_latent_1"])),
        rstride=1, cstride=1, linewidth=0, antialiased=True,
        shade=False, alpha=0.35, zorder=1,
    )
    surface_artist.set_edgecolor("none")
    for row in (0, -1):
        observed_axis.plot(
            *(coordinate[row, :] for coordinate in surface),
            color="#9AA6B2", linewidth=0.55, alpha=0.55, zorder=2,
        )
    observed_axis.scatter(
        *observed, c=first, cmap=cmap, norm=norm, s=5,
        depthshade=False, edgecolors="none", linewidths=0, zorder=3,
    )
    observed_axis.set_xticks([])
    observed_axis.set_yticks([])
    observed_axis.set_zticks([])
    observed_axis.view_init(elev=25, azim=-135)
    limits = (observed_axis.get_xlim3d(), observed_axis.get_ylim3d(), observed_axis.get_zlim3d())
    observed_axis.set_box_aspect(np.ptp(np.asarray(limits), axis=1), zoom=1.10)
    for axis in (observed_axis.xaxis, observed_axis.yaxis, observed_axis.zaxis):
        axis.pane.set_visible(False)
        axis.line.set_visible(False)
    observed_axis.grid(False)
    observed_axis.set_axis_off()
    add_coordinate_key(figure, observed_axis)

    arrow_axis.add_patch(FancyArrowPatch(
        (0.08, 0.40), (0.92, 0.40), arrowstyle="-|>",
        mutation_scale=17, linewidth=1.6, color=INK,
        transform=arrow_axis.transAxes,
    ))
    arrow_axis.text(0.5, 0.65, r"$f$", ha="center", va="center", fontsize=17, color=INK)
    figure.text(0.22, 0.96, "(a) Latent coordinates", ha="center", va="center",
                fontsize=12, fontweight="bold", color=NAVY)
    figure.text(0.735, 0.96, "(b) Noiseless observations", ha="center", va="center",
                fontsize=12, fontweight="bold", color=NAVY)

    colorbar = figure.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
        orientation="horizontal", ticks=[0, 0.5, 1],
    )
    colorbar.ax.set_xticklabels(["0", "0.5", "1"])
    colorbar.set_label(r"Latent coordinate $\mathbf{z}_1$", fontsize=11.2,
                       fontweight="bold", labelpad=4)
    colorbar.ax.tick_params(labelsize=10.5, colors=MUTED, length=3, pad=2)
    colorbar.outline.set_linewidth(0.7)
    for label in colorbar.ax.get_xticklabels():
        label.set_fontweight("bold")
    return figure


def make_manifold_noiseless_mapping_figure(output_dir=None) -> Path:
    """Retain the legacy RGB export and its three-file output contract."""
    directory = FIGURE_DIR if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    data = make_mapping_data()
    figure = plot_mapping(data)
    try:
        output = save_figure(figure, directory, cmyk=False)
        np.savez_compressed(directory / "simulation_inputs.npz", **data)
    finally:
        plt.close(figure)
    return output


def inputs(*, recompute=False):
    """Load reviewed coordinates; validate both observations and drawing mesh."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {name: archive[name].copy() for name in archive.files}
    else:
        data = make_mapping_data()
    expected = make_mapping_data()
    if set(data) != set(expected):
        raise ValueError("Unexpected mapping input fields.")
    for name, reference in expected.items():
        value = data[name]
        if (value.shape != reference.shape or not np.isfinite(value).all()
                or not np.allclose(value, reference, rtol=1e-13, atol=1e-13)):
            raise ValueError(f"Archived {name} does not match the reviewed analytic mapping.")
    return data


def simulation_report(data):
    return {
        "figure": "5.1", "random_seed": None, "random_sampling": False,
        "n_observations": 608, "latent_dimension": 2, "ambient_dimension": 3,
        "latent_grid_shape": [19, 32], "latent_coordinate_range": [0.0, 1.0],
        "mapping": "a=1.45*pi*(1+2*z1); r=0.72+0.20*a; f(z1,z2)=(r*cos(a),2.25*(z2-0.5),r*sin(a))",
        "measurement_noise": "None. Observed coordinates equal the analytic mapping of each latent point.",
        "rendering_mesh_shape": [32, 192], "rendering_mesh_vertices": 6144,
        "rendering_mesh_meaning": "Background illustration of the analytic surface, not additional observed data or a surface fitted to the 608 points.",
        "surface_alpha": 0.35, "surface_mesh_edges": False,
        "marker_sizes_points_squared": {"latent": 18, "observed": 5},
        "observed_marker_outlines": False, "depth_shading": False,
        "shared_color_range": [0.0, 1.0], "color_variable": "first latent coordinate z1",
        "camera": {"elevation_degrees": 25, "azimuth_degrees": -135},
        "equal_3d_coordinate_units": True, "bounding_box_frame_removed": True,
        "coordinate_key": "Three positive coordinate directions projected at the displayed volume center using the same camera; common key origin and relative foreshortening. Direction guide only, not a numerical data origin or scale.",
        "interpretation": "Constructed forward mapping illustrating low intrinsic dimension in a curved ambient configuration. No embedding algorithm is fitted and no recovery or comparative performance claim is made.",
        "array_shapes": {name: list(value.shape) for name, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def export_labels(figure):
    """Include the separately positioned coordinate key in the export crop."""
    labels = list(figure.texts)
    for axis in figure.axes:
        labels.extend(axis.texts)
        labels.extend((axis.xaxis.label, axis.yaxis.label))
        if hasattr(axis, "zaxis"):
            labels.append(axis.zaxis.label)
    return labels


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "manifold_noiseless_mapping.pdf"
    options = {"bbox_inches": "tight", "bbox_extra_artists": export_labels(figure), "pad_inches": 0.08}
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None)
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure51-", dir=directory) as temporary:
            rgb = Path(temporary) / "source.pdf"
            converted = Path(temporary) / "cmyk.pdf"
            figure.savefig(rgb, **options)
            subprocess.run([
                ghostscript, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
                "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
                "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
                "-dAutoRotatePages=/None", f"-sOutputFile={converted}", str(rgb),
            ], check=True, capture_output=True, text=True)
            shutil.copyfile(converted, output)
    else:
        figure.savefig(output, **options)
    figure.savefig(output.with_suffix(".png"), dpi=220, facecolor="white", **options)
    return output


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_mapping(data)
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
    parser.add_argument("--recompute", action="store_true", help="Regenerate the deterministic latent grid and analytic surface.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    arguments = parser.parse_args()
    main(arguments.output_dir, data_dir=arguments.data_dir, cmyk=arguments.cmyk, recompute=arguments.recompute)
