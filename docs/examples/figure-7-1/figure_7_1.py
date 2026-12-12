"""Figure 7.1. Cross-section through the original Swiss-roll example."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from heapq import heappop, heappush
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np


NAVY = "#17365D"
INK = "#14263B"
RED = "#C13D36"
GOLD = "#D58A16"
GRAY = "#B5C3CC"
RADIUS = 3.85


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
    # Nine equally spaced heights include the section h = 0.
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


def shortest_path(graph: list[dict[int, float]], start: int, end: int) -> list[int]:
    """Compute one weighted shortest path with Dijkstra's algorithm."""
    distances = np.full(len(graph), np.inf)
    predecessors = np.full(len(graph), -1, dtype=int)
    distances[start] = 0.0
    queue: list[tuple[float, int]] = [(0.0, start)]

    while queue:
        current_distance, vertex = heappop(queue)
        if current_distance != distances[vertex]:
            continue
        if vertex == end:
            break
        for neighbor, weight in graph[vertex].items():
            candidate_distance = current_distance + weight
            if candidate_distance < distances[neighbor]:
                distances[neighbor] = candidate_distance
                predecessors[neighbor] = vertex
                heappush(queue, (candidate_distance, neighbor))

    if not np.isfinite(distances[end]):
        raise RuntimeError("The selected points are disconnected in the local graph.")

    path = [end]
    while path[-1] != start:
        path.append(int(predecessors[path[-1]]))
    return path[::-1]


def arc_length(t):
    return 0.5 * (t * np.hypot(t, 1.0) + np.arcsinh(t))


def example():
    points, parameters, _, _, _ = make_swiss_roll_grid()
    graph = build_radius_graph(points, radius=RADIUS)
    section = np.flatnonzero(parameters[:, 1] == 0.0)
    i, j = section[[10, 30]]
    # Find the route in the entire 3D graph, before selecting edges for display.
    path = np.asarray(shortest_path(graph, int(i), int(j)))
    if not np.all(parameters[path, 1] == 0):
        raise ValueError("The path is not confined to the illustrated cross-section.")
    edges = np.asarray([(u, v) for u in section for v in graph[u]
                        if v > u and parameters[v, 1] == 0])
    lengths = np.array([np.linalg.norm(points[i] - points[j]),
                        arc_length(parameters[j, 0]) - arc_length(parameters[i, 0]),
                        sum(graph[u][v] for u, v in zip(path, path[1:]))])
    return dict(points=points, parameters=parameters, section=section,
                section_edges=edges, path=path, distances=lengths,
                radius=np.asarray(RADIUS))


def draw(data):
    xy = data["points"][:, [0, 2]]
    route = data["path"]
    ends = route[[0, -1]]
    t = data["parameters"][:, 0]
    a, b = t[ends]
    fig = plt.figure(figsize=(9.1, 4.68), facecolor="white")
    left, right = [fig.add_axes([x, 0.143, 0.49, 0.739])
                   for x in [0.005, 0.505]]
    for ax, title in zip((left, right), ("(a) Swiss-roll cross-section",
                                         "(b) Neighborhood graph")):
        ax.set(xlim=(-20, 18.8), ylim=(-18.5, 15.5), aspect="equal")
        ax.set_axis_off()
        ax.set_title(title, fontsize=14, color=NAVY, fontweight="bold", pad=10)
        ax.scatter(*xy[ends].T, s=108, c=RED, edgecolors="white",
                   linewidths=1.3, zorder=6)
        for idx, offset, label in zip(ends, [(19, 12), (-19, -1)],
                                      [r"$X_i$", r"$X_j$"]):
            ax.annotate(label, xy[idx], xytext=offset, textcoords="offset points",
                        color=INK, fontsize=16, ha="center", va="center", zorder=7)

    # The smooth path is an analytic geodesic because the endpoints share h.
    for start, stop, color in ((t.min(), a, GRAY), (b, t.max(), GRAY), (a, b, GOLD)):
        u = np.linspace(start, stop, 900)
        left.plot(u * np.cos(u), u * np.sin(u), color=color, lw=4.2,
                  solid_capstyle="round", zorder=2)
    left.plot(*xy[ends].T, color=RED, lw=2.3, linestyle=(0, (2.8, 1.9)), zorder=4)

    right.add_collection(LineCollection(xy[data["section_edges"]], colors=GRAY,
                                        linewidths=1.8, zorder=1))
    rest = np.setdiff1d(data["section"], route)
    right.scatter(*xy[rest].T, s=33, color="#8FA4B2", edgecolors="white",
                  linewidths=0.75, zorder=2)
    right.plot(*xy[route].T, lw=2.6, color=NAVY, marker="o", markersize=7.5,
               markeredgecolor="white", markeredgewidth=0.9, zorder=4)

    keys = [Line2D([], [], lw=2.3, color=RED, linestyle=(0, (2.8, 1.9))),
            Line2D([], [], lw=4.2, color=GOLD, solid_capstyle="round"),
            Line2D([], [], lw=2.6, color=NAVY, marker="o", markersize=7.5,
                   markeredgecolor="white", markeredgewidth=0.9)]
    labels = [f"{name}: {value:.2f}" for name, value in
              zip(("Euclidean", "Geodesic", "Graph path"), data["distances"])]
    fig.legend(keys, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=3, frameon=False, handlelength=2.3, handletextpad=0.65,
               columnspacing=2.0, labelcolor=INK, prop={"size": 12, "weight": "semibold"})
    return fig


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "swiss_roll_section.npz"


def inputs(recompute=False):
    if recompute or not REFERENCE.exists():
        return example()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def report(data):
    euclidean, geodesic, graph = map(float, data["distances"])
    return {
        "figure": "7.1", "construction": "Deterministic Swiss-roll grid",
        "n_points": len(data["points"]), "n_displayed": len(data["section"]),
        "height": 0.0, "radius": float(data["radius"]),
        "endpoints_zero_based": data["path"][[0, -1]].tolist(),
        "path_edges": len(data["path"]) - 1,
        "euclidean": euclidean, "geodesic": geodesic, "graph_distance": graph,
        "pair_relative_error": abs(graph - geodesic) / geodesic,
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
    pdf = out / "isomap_geodesic_motivation.pdf"
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "path.simplify": False}):
        fig = draw(data)
        try:
            if cmyk:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    rgb = Path(temp) / "source.pdf"
                    fig.savefig(rgb, bbox_inches="tight", pad_inches=0.085)
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf, bbox_inches="tight", pad_inches=0.085)
            fig.savefig(pdf.with_suffix(".png"), dpi=180, bbox_inches="tight", pad_inches=0.085)
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data/swiss_roll_section.npz", **data)
    (out / "data/swiss_roll_section.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Rebuild the full 3D graph and compute its shortest path.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
