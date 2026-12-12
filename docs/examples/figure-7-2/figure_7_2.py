"""Figure 7.2: neighborhood graphs on the original 3D Swiss roll."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
import numpy as np


NAVY = "#17365D"
BLUE = "#275F98"
RED = "#C13532"
INK = "#2F475E"
WIDTH, HEIGHT = 334, 244
PANEL_SETTINGS = (("radius", 3.20), ("radius", 3.85), ("radius", 7.00),
                  ("knn", 4), ("knn", 6), ("knn", 10))


def make_swiss_roll_grid(
    n_turn_coordinates: int = 42,
    n_heights: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a regular Swiss-roll grid and its intrinsic coordinates."""
    lower_turn, upper_turn = 1.6 * np.pi, 5.8 * np.pi
    dense_turns = np.linspace(lower_turn, upper_turn, 10_000)
    # Sample uniformly along the rolled direction, not uniformly in angle.
    arc_lengths = 0.5 * (
        dense_turns * np.sqrt(1.0 + dense_turns**2) + np.arcsinh(dense_turns)
    )
    turns = np.interp(
        np.linspace(arc_lengths[0], arc_lengths[-1], n_turn_coordinates),
        arc_lengths,
        dense_turns,
    )
    # Nine equally spaced height levels include h = 0.
    heights = np.linspace(-7.2, 7.2, n_heights)
    turn_grid, height_grid = np.meshgrid(turns, heights, indexing="ij")

    points = np.column_stack(
        (
            turn_grid.ravel() * np.cos(turn_grid.ravel()),
            height_grid.ravel(),
            turn_grid.ravel() * np.sin(turn_grid.ravel()),
        )
    )
    intrinsic = np.column_stack((turn_grid.ravel(), height_grid.ravel()))
    return points, intrinsic, turns, heights, turn_grid


def build_knn_graph(points: np.ndarray, n_neighbors: int = 8) -> list[dict[int, float]]:
    """Build a symmetric weighted k-nearest-neighbor graph."""
    differences = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(differences**2, axis=2))
    graph: list[dict[int, float]] = [dict() for _ in range(len(points))]

    for index in range(len(points)):
        neighbors = np.argsort(distances[index])[1 : n_neighbors + 1]
        for neighbor in neighbors:
            weight = float(distances[index, neighbor])
            graph[index][int(neighbor)] = weight
            graph[int(neighbor)][index] = weight

    return graph


def build_radius_graph(points: np.ndarray, radius: float = 3.85) -> list[dict[int, float]]:
    """Build a symmetric weighted radius graph at a local distance scale."""
    differences = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(differences**2, axis=2))
    graph: list[dict[int, float]] = [dict() for _ in range(len(points))]

    for left in range(len(points)):
        for right in range(left + 1, len(points)):
            if distances[left, right] <= radius:
                weight = float(distances[left, right])
                graph[left][right] = weight
                graph[right][left] = weight

    return graph


def graph_edges(graph: list[dict[int, float]]) -> list[tuple[int, int]]:
    """Return each undirected graph edge once."""
    return [
        (left, right)
        for left, neighbors in enumerate(graph)
        for right in neighbors
        if left < right
    ]


def connected_components(graph: list[dict[int, float]]) -> list[list[int]]:
    """Return connected components of an undirected adjacency graph."""
    unseen = set(range(len(graph)))
    components: list[list[int]] = []
    while unseen:
        start = unseen.pop()
        component = [start]
        frontier = [start]
        while frontier:
            vertex = frontier.pop()
            new_neighbors = set(graph[vertex]).intersection(unseen)
            unseen.difference_update(new_neighbors)
            frontier.extend(new_neighbors)
            component.extend(new_neighbors)
        components.append(component)
    return components


def is_cross_fold_edge(edge: tuple[int, int], n_heights: int) -> bool:
    """Identify edges that skip several adjacent surface columns."""
    left_turn = edge[0] // n_heights
    right_turn = edge[1] // n_heights
    return abs(left_turn - right_turn) > 2


def key_for(rule, value):
    return (f"radius_{value:.2f}" if rule == "radius" else f"knn_{value}").replace(".", "_")


def make_data():
    points, parameters, turns, heights, _ = make_swiss_roll_grid()
    data = dict(points=points, parameters=parameters, turns=turns, heights=heights)
    for rule, scale in PANEL_SETTINGS:
        key = key_for(rule, scale)
        graph = (build_radius_graph(points, scale) if rule == "radius"
                 else build_knn_graph(points, scale))
        edges = graph_edges(graph)
        data[key + "_edges"] = np.asarray(edges)
        data[key + "_cross"] = np.asarray([is_cross_fold_edge(e, len(heights)) for e in edges])
        data[key + "_components"] = np.asarray(len(connected_components(graph)))
    return data


def project_roll(fig, points):
    """Project the whole sample once, with the original Swiss-roll camera."""
    camera = fig.add_axes([0, 0, 1, 1], projection="3d")
    camera.view_init(elev=20, azim=-58)
    camera.set_box_aspect((1.15, 0.60, 0.90), zoom=1.12)
    for values, limits in zip(points.T, (camera.set_xlim, camera.set_ylim, camera.set_zlim)):
        pad = 0.03 * np.ptp(values)
        limits(values.min() - pad, values.max() + pad)
    x, y, depth = proj3d.proj_transform(*points.T, camera.get_proj())
    camera.remove()
    xy = np.column_stack([x, y])
    xy -= (xy.min(axis=0) + xy.max(axis=0)) / 2
    xy *= min(96 / np.ptp(xy[:, 0]), 74 / np.ptp(xy[:, 1]))
    return xy, np.argsort(depth)[::-1]


def description(data, key):
    components = int(data[key + "_components"])
    count = int(data[key + "_cross"].sum())
    if components > 1:
        return f"{components} components"
    if count:
        return f"{count} cross-fold edges"
    if key == "knn_4":
        return "Few lateral links"
    return "Connected"


def draw(data):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    xy, order = project_roll(fig, data["points"])
    t = data["parameters"][:, 0]
    colors = plt.colormaps["viridis"]((t - t.min()) / np.ptp(t))
    for index, (rule, scale) in enumerate(PANEL_SETTINGS):
        row, col = divmod(index, 3)
        key = key_for(rule, scale)
        x = WIDTH * (col + 0.5) / 3
        y = HEIGHT - 53 - row * 112
        ax = fig.add_axes([(x - 51) / WIDTH, (y - 39) / HEIGHT, 102 / WIDTH, 78 / HEIGHT])
        ax.set(xlim=(-51, 51), ylim=(-39, 39), aspect="equal")
        ax.set_axis_off()

        edges = data[key + "_edges"]
        cross = data[key + "_cross"]
        # Separate opacity from edge selection: every undirected edge is drawn.
        local_alpha = min(0.48, 0.42 * (1000 / (~cross).sum()) ** 0.55)
        ax.add_collection(LineCollection(xy[edges[~cross]], colors=BLUE, linewidths=0.36,
                                         alpha=local_alpha, zorder=1))
        if cross.any():
            alpha = 0.23 if cross.sum() > 200 else 0.82
            ax.add_collection(LineCollection(xy[edges[cross]], colors=RED,
                                             linewidths=0.52, alpha=alpha, zorder=2))
        ax.scatter(*xy[order].T, c=colors[order], s=3.3, edgecolors="none", zorder=3)

        label = (rf"$\varepsilon = \mathbf{{{scale:.2f}}}$" if rule == "radius"
                 else rf"$k = \mathbf{{{scale}}}$")
        fig.text(x / WIDTH, (y + 45.5) / HEIGHT, label, ha="center", va="center",
                 color=NAVY, fontsize=10.7)
        fig.text(x / WIDTH, (y - 45) / HEIGHT, description(data, key),
                 ha="center", va="center", color="#AB332E" if cross.any() else INK,
                 weight="semibold" if cross.any() else "medium", fontsize=8.1)
    fig.legend([Line2D([], [], color=BLUE, lw=1.5), Line2D([], [], color=RED, lw=1.5)],
               ["Local edges", "Cross-fold edges"], loc="center",
               bbox_to_anchor=(0.5, 11 / HEIGHT), ncol=2, frameon=False,
               prop={"size": 8.6, "weight": "semibold"}, labelcolor=INK,
               handlelength=2.1, handletextpad=0.6, columnspacing=2.4, borderpad=0)
    return fig


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "swiss_roll_graphs.npz"


def inputs(recompute=False):
    if recompute or not REFERENCE.exists():
        return make_data()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def report(data):
    graphs = []
    for rule, value in PANEL_SETTINGS:
        key = key_for(rule, value)
        graphs.append({
            "rule": rule, "value": value, "key": key,
            "components": int(data[key + "_components"]),
            "edges": len(data[key + "_edges"]),
            "cross_fold_edges": int(data[key + "_cross"].sum()),
        })
    return {
        "figure": "7.2", "construction": "Deterministic Swiss-roll grid",
        "n_points": len(data["points"]), "graphs": graphs,
        "array_shapes": {k: list(v.shape) for k, v in data.items()},
    }


def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
        "-r600", "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
        "-dColorImageFilter=/FlateEncode",
        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
        "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(rgb),
    ], check=True)


def main(output_dir="outputs", *, cmyk=False, recompute=False):
    out = Path(output_dir)
    if (out / "data").resolve() == REFERENCE.parent:
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    data = inputs(recompute)
    pdf = out / "isomap_neighborhood_parameter_impact.pdf"
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42}):
        fig = draw(data)
        try:
            if cmyk:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    rgb = Path(temp) / "source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf)
            fig.savefig(pdf.with_suffix(".png"), dpi=320)
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data/swiss_roll_graphs.npz", **data)
    (out / "data/swiss_roll_graphs.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Rebuild the grid and all six neighborhood graphs.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
