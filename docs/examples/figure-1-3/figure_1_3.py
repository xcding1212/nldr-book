"""Reproduce approved Figure 1.3: six methods on the same Swiss-roll sample.

The archived coordinates retain the reviewed display. Use --recompute to refit
the unchanged original algorithms. RGB export is portable; CMYK export requires
Ghostscript on PATH or GHOSTSCRIPT_BIN. No external data download is needed.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.manifold import Isomap, LocallyLinearEmbedding, MDS, SpectralEmbedding, TSNE
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
COMPARISON_CACHE = HERE / "data/reviewed_coordinates.npz"
NAVY = "#17365D"
MUTED = "#5F6B73"


def swiss_roll(n_points: int = 2_400, seed: int = 7):
    """Return an intrinsically two-dimensional Swiss-roll sample."""
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.random(n_points))
    height = 18.0 * rng.random(n_points) - 9.0
    x = t * np.cos(t)
    y = height
    z = t * np.sin(t)
    ambient = np.column_stack((x, y, z))
    latent = np.column_stack((t, height))
    return ambient, latent, t


def diffusion_map(data: np.ndarray, n_neighbors: int = 12, time: int = 1) -> np.ndarray:
    """Compute two diffusion-map coordinates from a Gaussian k-nearest-neighbor graph."""
    neighbors = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(data)
    distances, indices = neighbors.kneighbors(data)
    scale = np.median(distances[:, 1:])
    weights = np.zeros((len(data), len(data)))
    for row, (row_distances, row_indices) in enumerate(zip(distances, indices)):
        for distance, column in zip(row_distances[1:], row_indices[1:]):
            weights[row, column] = np.exp(-(distance / scale) ** 2)
    weights = np.maximum(weights, weights.T)
    degree = weights.sum(axis=1)
    normalized = weights / np.sqrt(np.outer(degree, degree))
    eigenvalues, eigenvectors = np.linalg.eigh(normalized)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    coordinates = eigenvectors[:, 1:3] / np.sqrt(degree)[:, None]
    return coordinates * eigenvalues[1:3] ** time


def compute_nonlinear_comparison():
    """Refit the original six-method comparison without changing its settings."""
    ambient, _, color = swiss_roll(n_points=650, seed=18)
    distances = pairwise_distances(ambient)
    methods = [
        ("MDS", "pairwise dissimilarities", MDS(
            n_components=2, dissimilarity="precomputed", n_init=1,
            max_iter=300, random_state=7,
        ).fit_transform(distances)),
        ("Isomap", "graph geodesics", Isomap(
            n_neighbors=12, n_components=2,
        ).fit_transform(ambient)),
        ("LLE", "local reconstruction", LocallyLinearEmbedding(
            n_neighbors=12, n_components=2, method="standard", random_state=7,
        ).fit_transform(ambient)),
        ("Laplacian eigenmaps", "local affinity graph", SpectralEmbedding(
            n_neighbors=12, n_components=2, affinity="nearest_neighbors", random_state=7,
        ).fit_transform(ambient)),
        ("Diffusion maps", "multi-scale connectivity", diffusion_map(ambient)),
        ("t-SNE", "local neighborhoods", TSNE(
            n_components=2, perplexity=35, learning_rate="auto", init="pca",
            max_iter=1_000, random_state=7,
        ).fit_transform(ambient)),
    ]
    return methods, color


def load_nonlinear_comparison(*, recompute=False):
    """Retain the reviewed display unless a fresh numerical fit is requested."""
    if COMPARISON_CACHE.is_file() and not recompute:
        with np.load(COMPARISON_CACHE, allow_pickle=False) as data:
            names = data["names"].tolist()
            targets = data["targets"].tolist()
            coordinates = data["embeddings"].copy()
            color = data["color"].copy()
        if len(names) != 6 or len(targets) != 6 or coordinates.shape != (6, len(color), 2):
            raise ValueError("The archived Figure 1.3 coordinates have inconsistent shapes.")
        return list(zip(names, targets, coordinates)), color
    return compute_nonlinear_comparison()


def nonlinear_comparison_figure(methods, color):
    """Build Figure 1.3 without changing its observations or fitted coordinates."""
    figure, axes = plt.subplots(2, 3, figsize=(10.25, 6.1), constrained_layout=True)
    for axis, (name, _target, coordinates) in zip(axes.flat, methods):
        axis.scatter(
            coordinates[:, 0], coordinates[:, 1], c=color, cmap="viridis",
            s=8, alpha=0.78, linewidths=0,
        )
        axis.set_title(name, color=NAVY, fontweight="bold", fontsize=12, pad=10)
        axis.set_xlabel("embedding coordinate 1", fontsize=8.5, fontweight="bold")
        axis.set_ylabel("embedding coordinate 2", fontsize=8.5, fontweight="bold")
        if name in ("LLE", "Laplacian eigenmaps"):
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(colors=MUTED, labelsize=7.5)
        for coordinate in (axis.xaxis, axis.yaxis):
            for label in coordinate.get_ticklabels():
                label.set_fontweight("bold")
            coordinate.get_offset_text().set_fontweight("bold")
    return figure


def save_nonlinear_method_comparison(output_dir=None, *, cmyk=True, recompute=False) -> Path:
    """Export only Figure 1.3, optionally as a CMYK publisher figure."""
    methods, color = load_nonlinear_comparison(recompute=recompute)
    output_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "intro_nonlinear_method_comparison.pdf"
    figure = nonlinear_comparison_figure(methods, color)
    try:
        with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
            if cmyk:
                ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
                    (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
                     if (path := shutil.which(name))), None
                )
                if ghostscript is None:
                    raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
                with tempfile.TemporaryDirectory(prefix=".figure13-", dir=output_dir) as temporary:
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
    finally:
        plt.close(figure)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--recompute", action="store_true", help="Refit the original six methods instead of using reviewed coordinates.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    print(save_nonlinear_method_comparison(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
