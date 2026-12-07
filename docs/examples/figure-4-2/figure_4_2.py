"""Reproduce Figure 4.2: random noise, neighborhood changes, and batch shift."""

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
import numpy as np


HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
ROOT = PUBLISHER_DIR.parent if PUBLISHER_DIR else HERE
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"
OUTPUT = FIGURE_DIR / "measurement_noise_geometry.pdf"
PREVIEW = FIGURE_DIR / "measurement_noise_geometry-preview.png"


NAVY = "#17365D"
RED = "#B54A4A"
GRAY = "#C5CFD8"
MUTED = "#5B6770"


def pca_projection(values):
    """Return the first two principal-component scores without sklearn."""
    centered = values - values.mean(axis=0, keepdims=True)
    left_vectors, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    return left_vectors[:, :2] * singular_values[:2]


def knn_indices(values, neighbors=3):
    squared_distances = ((values[:, None, :] - values[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(squared_distances, np.inf)
    return np.argsort(squared_distances, axis=1)[:, :neighbors]


def unique_edges(indices):
    return {tuple(sorted((source, target))) for source, row in enumerate(indices) for target in row}


def draw_edges(ax, coordinates, edges, color, linewidth, alpha=1.0, linestyle="-"):
    for first, second in edges:
        ax.plot(
            coordinates[[first, second], 0],
            coordinates[[first, second], 1],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            linestyle=linestyle,
            zorder=1,
        )


def style_panel(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def edge_array(edges):
    return np.asarray(sorted(edges), dtype=np.int64).reshape(-1, 2)


def make_geometry_data(seed=20260906):
    """Retain the original latent/noisy cases; interleave the batch allocation."""
    rng = np.random.default_rng(seed)
    sample_size = 108
    ambient_dimension = 40
    state = np.linspace(0.02, 0.98, sample_size)
    latent_coordinates = np.column_stack(
        [state, 0.40 * np.sin(1.55 * np.pi * state) + 0.16 * state]
    )
    latent_vectors = np.zeros((sample_size, ambient_dimension))
    latent_vectors[:, :2] = latent_coordinates
    latent_neighbors = knn_indices(latent_vectors, neighbors=3)
    latent_edges = unique_edges(latent_neighbors)

    noise = rng.normal(scale=0.15, size=(sample_size, ambient_dimension))
    noisy_vectors = latent_vectors + noise
    noisy_projection = pca_projection(noisy_vectors)
    noisy_neighbors = knn_indices(noisy_vectors, neighbors=3)
    noisy_edges = unique_edges(noisy_neighbors)
    disagreements = noisy_edges - latent_edges
    displayed = sorted(disagreements)[:: max(1, len(disagreements) // 12)][:12]

    batch = np.arange(sample_size) % 2 == 1
    batch_shift = np.zeros(ambient_dimension)
    batch_shift[2:18] = 0.34
    batch_vectors = noisy_vectors + batch[:, None] * batch_shift
    return {
        "state": state, "latent_coordinates": latent_coordinates,
        "latent_vectors": latent_vectors, "noise": noise,
        "noisy_vectors": noisy_vectors, "noisy_projection": noisy_projection,
        "latent_neighbors": latent_neighbors, "noisy_neighbors": noisy_neighbors,
        "latent_edges": edge_array(latent_edges), "noisy_edges": edge_array(noisy_edges),
        "stable_edges": edge_array(noisy_edges & latent_edges),
        "disagreement_edges": edge_array(disagreements),
        "displayed_disagreement_edges": np.asarray(displayed, dtype=np.int64).reshape(-1, 2),
        "batch": batch, "batch_shift": batch_shift, "batch_vectors": batch_vectors,
        "batch_projection": pca_projection(batch_vectors),
    }


def state_colormap():
    return LinearSegmentedColormap.from_list(
        "state", ["#2166AC", "#62A8A0", "#F0B35D", "#B54A4A"],
    )


def square_frame(axis, coordinates, bounds=None):
    """Keep equal coordinate units without stretching any display."""
    low, high = (coordinates.min(axis=0), coordinates.max(axis=0)) if bounds is None else bounds
    center = (low + high) / 2
    span = 1.15 * float(np.max(high - low))
    axis.set_xlim(center[0] - span / 2, center[0] + span / 2)
    axis.set_ylim(center[1] - span / 2, center[1] + span / 2)
    axis.set_aspect("equal", adjustable="box")
    style_panel(axis)


def plot_geometry(data):
    """Compare noise and batch shift with shared colors and external legends."""
    figure = plt.figure(figsize=(9.0, 4.3), facecolor="white")
    grid = figure.add_gridspec(
        2, 3, height_ratios=(1, 0.34), left=0.045, right=0.985,
        bottom=0.08, top=0.88, wspace=0.22, hspace=0.18,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(3)]
    strips = [figure.add_subplot(grid[1, column]) for column in range(3)]
    for strip in strips:
        strip.set_axis_off()

    state = data["state"]
    cmap = state_colormap()
    norm = Normalize(vmin=float(state.min()), vmax=float(state.max()))
    latent = data["latent_coordinates"]
    noisy = data["noisy_projection"]
    shifted = data["batch_projection"]

    draw_edges(axes[0], latent, data["latent_edges"], color=GRAY, linewidth=0.7, alpha=0.70)
    axes[0].scatter(latent[:, 0], latent[:, 1], c=state, cmap=cmap, norm=norm,
                    s=16, edgecolors="white", linewidths=0.25, zorder=2)
    square_frame(axes[0], latent)

    draw_edges(axes[1], noisy, data["stable_edges"], color=GRAY, linewidth=0.65, alpha=0.45)
    draw_edges(axes[1], noisy, data["displayed_disagreement_edges"], color=RED,
               linewidth=1.35, alpha=0.92, linestyle="--")
    axes[1].scatter(noisy[:, 0], noisy[:, 1], c=state, cmap=cmap, norm=norm,
                    s=44, edgecolors="white", linewidths=0.45, zorder=2)

    for identity, marker in ((False, "o"), (True, "s")):
        mask = data["batch"] == identity
        axes[2].scatter(shifted[mask, 0], shifted[mask, 1], c=state[mask],
                        cmap=cmap, norm=norm, s=44, edgecolors="#29475D",
                        linewidths=0.45, marker=marker, zorder=2)

    combined = np.vstack((noisy, shifted))
    common_bounds = (combined.min(axis=0), combined.max(axis=0))
    square_frame(axes[1], noisy, common_bounds)
    square_frame(axes[2], shifted, common_bounds)
    for axis, title in zip(axes, (
        "(a) Latent structure", "(b) Random noise", "(c) Batch shift",
    )):
        axis.set_title(title, color=NAVY, fontsize=12, fontweight="bold", pad=11)

    scale_axis = strips[0].inset_axes([0.08, 0.64, 0.84, 0.20])
    colorbar = figure.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=scale_axis, orientation="horizontal",
        ticks=(float(state.min()), float(state.max())),
    )
    colorbar.set_ticklabels(["Lower", "Higher"])
    colorbar.set_label("Latent scientific state", fontsize=11.2, fontweight="bold", labelpad=4)
    colorbar.ax.tick_params(labelsize=10.5, colors=MUTED, length=2.5, pad=2)
    colorbar.outline.set_linewidth(0.7)
    for label in colorbar.ax.get_xticklabels():
        label.set_fontweight("bold")

    link_handles = [
        Line2D([], [], color=GRAY, linewidth=1.3, label="Retained 3-NN edge"),
        Line2D([], [], color=RED, linewidth=1.35, linestyle="--", label="3-NN disagreement"),
    ]
    links = strips[1].legend(
        handles=link_handles, title="Links in (b)", loc="center", frameon=False,
        fontsize=10.8, title_fontsize=11.2, handlelength=2.0,
        handletextpad=0.5, labelspacing=0.4, borderaxespad=0,
    )
    links.get_title().set_fontweight("bold")
    batch_handles = [
        Line2D([], [], linestyle="None", marker=marker, markersize=8.0,
               markerfacecolor="#9AA6B2", markeredgecolor="#29475D", markeredgewidth=0.5,
               label=f"Batch {identity + 1}")
        for identity, marker in ((0, "o"), (1, "s"))
    ]
    batches = strips[2].legend(
        handles=batch_handles, title="Batch in (c)", loc="center", ncol=2, frameon=False,
        fontsize=10.8, title_fontsize=11.2, handletextpad=0.4,
        columnspacing=1.1, borderaxespad=0,
    )
    batches.get_title().set_fontweight("bold")
    return figure


def make_figure(output_dir=None):
    """Write an isolated preview when an explicit output directory is supplied."""
    directory = OUTPUT.parent if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    data = make_geometry_data()
    figure = plot_geometry(data)
    output = directory / OUTPUT.name
    try:
        figure.savefig(output, bbox_inches="tight", pad_inches=0.08)
        figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight",
                       pad_inches=0.08, facecolor="white")
        np.savez_compressed(directory / "simulation_inputs.npz", **data)
    finally:
        plt.close(figure)
    if output_dir is None:
        shutil.copyfile(output.with_suffix(".png"), PREVIEW)
    print(output)
    return output


def inputs(*, recompute=False):
    """Validate archived observations and graphs; retain reviewed PCA orientations."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {name: archive[name].copy() for name in archive.files}
    else:
        data = make_geometry_data()
    shapes = {
        "state": (108,), "latent_coordinates": (108, 2),
        "latent_vectors": (108, 40), "noise": (108, 40),
        "noisy_vectors": (108, 40), "noisy_projection": (108, 2),
        "latent_neighbors": (108, 3), "noisy_neighbors": (108, 3),
        "batch": (108,), "batch_shift": (40,),
        "batch_vectors": (108, 40), "batch_projection": (108, 2),
    }
    edge_names = ("latent_edges", "noisy_edges", "stable_edges", "disagreement_edges",
                  "displayed_disagreement_edges")
    if set(data) != set(shapes) | set(edge_names):
        raise ValueError("Unexpected simulation input fields.")
    for name, value in data.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite archived {name}.")
        if name in shapes and value.shape != shapes[name]:
            raise ValueError(f"Unexpected shape for {name}.")
        if name in edge_names and (value.ndim != 2 or value.shape[1] != 2):
            raise ValueError(f"Unexpected edge array {name}.")
    state = np.linspace(0.02, 0.98, 108)
    latent = np.zeros((108, 40))
    latent[:, :2] = np.column_stack((state, 0.40 * np.sin(1.55 * np.pi * state) + 0.16 * state))
    shift = np.zeros(40)
    shift[2:18] = 0.34
    if (data["batch"].dtype != np.bool_
            or not np.array_equal(data["batch"], np.arange(108) % 2 == 1)
            or not np.array_equal(data["state"], state)
            or not np.array_equal(data["batch_shift"], shift)
            or not np.allclose(data["latent_vectors"], latent, rtol=1e-14, atol=1e-14)
            or not np.array_equal(data["latent_coordinates"], data["latent_vectors"][:, :2])
            or not np.allclose(data["noisy_vectors"], latent + data["noise"], rtol=1e-14, atol=1e-14)
            or not np.allclose(data["batch_vectors"], data["noisy_vectors"] + data["batch"][:, None] * shift,
                               rtol=1e-14, atol=1e-14)):
        raise ValueError("Archived data do not match the reviewed simulation construction.")
    edge_sets = {}
    for prefix in ("latent", "noisy"):
        neighbors = data[prefix + "_neighbors"]
        if (not np.issubdtype(neighbors.dtype, np.integer)
                or not np.array_equal(neighbors, knn_indices(data[prefix + "_vectors"]))):
            raise ValueError("Neighbor lists must use all 40 variables and exclude self.")
        edge_sets[prefix] = unique_edges(neighbors)
    expected_edges = {
        "latent_edges": edge_sets["latent"], "noisy_edges": edge_sets["noisy"],
        "stable_edges": edge_sets["latent"] & edge_sets["noisy"],
        "disagreement_edges": edge_sets["noisy"] - edge_sets["latent"],
    }
    ordered = sorted(expected_edges["disagreement_edges"])
    expected_edges["displayed_disagreement_edges"] = ordered[::max(1, len(ordered) // 12)][:12]
    for name, edges in expected_edges.items():
        if not np.issubdtype(data[name].dtype, np.integer) or not np.array_equal(data[name], edge_array(edges)):
            raise ValueError(f"Inconsistent archived {name}.")
    return data


def simulation_report(data):
    return {
        "figure": "4.2", "seed": 20260906, "n_observations": 108,
        "ambient_dimension": 40, "noise_coordinate_sd": 0.15,
        "state_grid": {"start": 0.02, "stop": 0.98, "size": 108},
        "latent_curve": "(t, 0.40*sin(1.55*pi*t) + 0.16*t, 0, ..., 0)",
        "noise_model": "Independent Gaussian coordinates; one realization reused in panels (b) and (c).",
        "graph_definition": "Euclidean nonself 3-NN in all 40 dimensions, union-symmetrized into undirected edges.",
        "n_latent_edges": len(data["latent_edges"]), "n_noisy_edges": len(data["noisy_edges"]),
        "n_stable_edges": len(data["stable_edges"]),
        "n_disagreement_edges": len(data["disagreement_edges"]),
        "n_displayed_disagreement_edges": len(data["displayed_disagreement_edges"]),
        "displayed_subset_rule": "Sort disagreement pairs lexicographically; take every max(1, floor(count/12))-th pair, then the first 12. This deterministic subset is not a random sample or an estimated error rate.",
        "disagreement_interpretation": "Noisy-graph edges absent from the latent graph; not automatically scientific errors or large latent separations.",
        "batch_assignment": "Alternating identities along the state sequence; balanced construction, not randomized allocation.",
        "observations_per_batch": np.bincount(data["batch"].astype(int)).tolist(),
        "batch_2_shift": data["batch_shift"].tolist(),
        "shifted_coordinate_indices_zero_based": list(range(2, 18)),
        "pca": "Center columns without standardization, then SVD scores. Independently fitted for noisy and batch-shifted data; two-dimensional displays only, not inputs to the 3-NN graph.",
        "pca_display_limits_shared": True, "pca_equal_coordinate_aspect": True,
        "shared_state_color_range": [0.02, 0.98],
        "marker_sizes_points_squared": {"latent": 16, "random_noise": 44, "batch_shift": 44},
        "interpretation": "Synthetic illustration, not real patient data or a nonlinear-method performance comparison. The batch panel adds its shift to the same noisy vectors, not to the clean latent vectors.",
        "array_shapes": {name: list(value.shape) for name, value in data.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "measurement_noise_geometry.pdf"
    if cmyk:
        ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
            (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
             if (path := shutil.which(name))), None)
        if ghostscript is None:
            raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
        with tempfile.TemporaryDirectory(prefix=".figure42-", dir=directory) as temporary:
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


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot_geometry(data)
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
    parser.add_argument("--recompute", action="store_true", help="Regenerate the seed-20260906 simulation, graphs, and PCA.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
