"""Reproduce approved Figure 1.2: PBMC 3K, PCA, and t-SNE.

Data: 10x Genomics PBMC 3K filtered count matrix.
Archived coordinates reproduce the approved plot without a data download.
Use --recompute to download the original counts and refit the pipeline.
Outputs use the publisher figures folder, or local outputs/ outside it. CMYK PDF
export requires Ghostscript; ``--rgb`` provides a screen-only alternative.
The plotted colors are unsupervised clusters, not cell-type annotations.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import Request, urlopen

import matplotlib

# Build vector figures without requiring a desktop display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import mmread
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
SHARED_DATA = PUBLISHER_DIR.parent / "notebooks/data/pbmc3k_10x_v1" if PUBLISHER_DIR else None
DATA_DIR = SHARED_DATA if SHARED_DATA is not None and SHARED_DATA.is_dir() else HERE / "data/raw"
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
EMBEDDING_CACHE = HERE / "data/intro_embedding_coordinates.npz"
ARCHIVE = DATA_DIR / "pbmc3k_filtered_gene_bc_matrices.tar.gz"
DATA_URL = (
    "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/pbmc3k/"
    "pbmc3k_filtered_gene_bc_matrices.tar.gz"
)
FALLBACK_DATA_URL = (
    "https://s3-us-west-2.amazonaws.com/10x.files/samples/cell/pbmc3k/"
    "pbmc3k_filtered_gene_bc_matrices.tar.gz"
)

NAVY = "#17365D"
MUTED = "#5F6B73"


def _matrix_path() -> Path:
    matches = list(DATA_DIR.rglob("matrix.mtx*"))
    if len(matches) != 1:
        raise FileNotFoundError("Could not locate one matrix.mtx file after extraction.")
    return matches[0]


def _safe_extract(archive: Path, destination: Path) -> None:
    """Copy only needed archive members into a project-owned data directory."""
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name)
            if not member.isfile() or name.name not in {
                "matrix.mtx", "matrix.mtx.gz", "genes.tsv", "genes.tsv.gz",
                "barcodes.tsv", "barcodes.tsv.gz",
            }:
                continue
            target = destination / name
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"Unsafe archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"Could not read archive member: {member.name}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def download_pbmc3k() -> Path:
    """Download and unpack the 10x PBMC 3K filtered count matrix if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return _matrix_path()
    except FileNotFoundError:
        pass

    for url in (DATA_URL, FALLBACK_DATA_URL):
        try:
            print(f"Downloading PBMC 3K from {url}")
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=120) as response, ARCHIVE.open("wb") as output:
                output.write(response.read())
            break
        except OSError as error:
            ARCHIVE.unlink(missing_ok=True)
            print(f"Download failed: {error}")
    else:
        raise RuntimeError("Could not download the PBMC 3K count matrix from 10x Genomics.")
    _safe_extract(ARCHIVE, DATA_DIR)
    return _matrix_path()


def preprocess_counts(matrix_path: Path, n_features: int = 2_000) -> np.ndarray:
    """Library-normalize, log transform, select variable genes, and run PCA."""
    counts = mmread(matrix_path).tocsr().transpose().astype(np.float32)
    library_size = np.asarray(counts.sum(axis=1)).ravel()
    if np.any(library_size == 0):
        raise ValueError("The filtered PBMC matrix unexpectedly contains empty cells.")

    normalized = counts.multiply((10_000.0 / library_size)[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)

    mean = np.asarray(normalized.mean(axis=0)).ravel()
    mean_square = np.asarray(normalized.multiply(normalized).mean(axis=0)).ravel()
    variance = mean_square - mean**2
    selected = np.argsort(variance)[-n_features:]
    dense = normalized[:, selected].toarray()

    return PCA(n_components=30, random_state=7).fit_transform(dense)


def compute_embedding():
    """Compute the original Figure 1.2 coordinates and cluster assignments."""
    matrix_path = download_pbmc3k()
    principal_components = preprocess_counts(matrix_path)
    clusters = KMeans(n_clusters=8, n_init=20, random_state=7).fit_predict(principal_components)
    embedding = TSNE(
        n_components=2,
        perplexity=35,
        learning_rate="auto",
        init="pca",
        max_iter=1_000,
        random_state=7,
    ).fit_transform(principal_components)
    return principal_components, clusters, embedding


def load_embedding_coordinates(*, recompute=False):
    """Use archived reviewed coordinates unless a fresh numerical fit is requested."""
    if EMBEDDING_CACHE.is_file() and not recompute:
        with np.load(EMBEDDING_CACHE, allow_pickle=False) as data:
            scores = data["pca_scores"].copy()
            clusters = data["clusters"].copy()
            embedding = data["tsne_coordinates"].copy()
        if scores.shape != embedding.shape or scores.shape != (len(clusters), 2):
            raise ValueError("The archived Figure 1.2 coordinates have inconsistent shapes.")
        return scores, clusters, embedding
    components, clusters, embedding = compute_embedding()
    return components[:, :2], clusters, embedding


def embedding_figure(principal_components, clusters, embedding):
    """Style Figure 1.2 without recomputing or modifying its numerical inputs."""
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), constrained_layout=True)
    palette = plt.get_cmap("tab10")

    for axis, coordinates, title, xlabel, ylabel in (
        (axes[0], principal_components[:, :2], "(a)", "PC 1", "PC 2"),
        (axes[1], embedding, "(b)", "t-SNE 1", "t-SNE 2"),
    ):
        for cluster in range(8):
            points = coordinates[clusters == cluster]
            axis.scatter(
                points[:, 0],
                points[:, 1],
                s=6,
                color=palette(cluster),
                alpha=0.72,
                linewidths=0,
                label=f"Cluster {cluster + 1}",
            )
        axis.set_title(title, color=NAVY, fontweight="bold", fontsize=10, pad=10)
        axis.set_xlabel(xlabel, fontweight="bold")
        axis.set_ylabel(ylabel, fontweight="bold")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(colors=MUTED, labelsize=8)
        for coordinate in (axis.xaxis, axis.yaxis):
            for label in coordinate.get_ticklabels():
                label.set_fontweight("bold")
            coordinate.get_offset_text().set_fontweight("bold")

    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.12),
        markerscale=3.0,
    )
    return figure


def save_embedding_figure(figure, output_dir, *, cmyk=True):
    """Export only Figure 1.2, retaining the publisher's CMYK PDF convention."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "intro_single_cell_embedding.pdf"
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        if cmyk:
            ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
                (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
                 if (path := shutil.which(name))), None
            )
            if ghostscript is None:
                raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
            with tempfile.TemporaryDirectory(prefix=".figure12-", dir=output_dir) as temporary:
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


def make_embedding_figure(output_dir=None, *, cmyk=True, recompute=False) -> Path:
    """Create the PCA versus t-SNE comparison using the original PBMC pipeline."""
    principal_components, clusters, embedding = load_embedding_coordinates(recompute=recompute)
    if output_dir is None:
        output_dir = FIGURE_DIR
    figure = embedding_figure(principal_components, clusters, embedding)
    try:
        output = save_embedding_figure(figure, output_dir, cmyk=cmyk)
    finally:
        plt.close(figure)
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--recompute", action="store_true", help="Refit the original pipeline instead of using the reviewed coordinates.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    make_embedding_figure(args.output_dir, cmyk=args.cmyk, recompute=args.recompute)
