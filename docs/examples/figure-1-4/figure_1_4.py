"""Reproduce approved Figure 1.4: PBMC 3K and t-SNE perplexity.

The reviewed coordinates reproduce the approved display without downloading
raw counts. Use --recompute to run the original preprocessing and three fits.
Colors are unsupervised clusters, not definitive cell-type annotations.
CMYK export requires Ghostscript; --rgb exports portable screen artwork.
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
SENSITIVITY_CACHE = HERE / "data/intro_tsne_sensitivity_coordinates.npz"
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


def compute_sensitivity_coordinates():
    """Refit the original PBMC sensitivity experiment without changing settings."""
    matrix_path = download_pbmc3k()
    principal_components = preprocess_counts(matrix_path)
    clusters = KMeans(n_clusters=8, n_init=20, random_state=7).fit_predict(principal_components)
    settings = [5, 35, 75]
    embeddings = [
        TSNE(
            n_components=2,
            perplexity=perplexity,
            learning_rate="auto",
            init="pca",
            max_iter=1_000,
            random_state=7,
        ).fit_transform(principal_components)
        for perplexity in settings
    ]
    return np.array(settings), clusters, np.stack(embeddings)


def load_sensitivity_coordinates(*, recompute=False):
    """Preserve the existing display unless a fresh numerical fit is requested."""
    if SENSITIVITY_CACHE.is_file() and not recompute:
        with np.load(SENSITIVITY_CACHE, allow_pickle=False) as data:
            settings = data["perplexities"].copy()
            clusters = data["clusters"].copy()
            embeddings = data["embeddings"].copy()
        if settings.shape != (3,) or embeddings.shape != (3, len(clusters), 2):
            raise ValueError("The archived Figure 1.4 coordinates have inconsistent shapes.")
        return settings, clusters, embeddings
    return compute_sensitivity_coordinates()


def sensitivity_figure(settings, clusters, embeddings):
    """Style the three displays without modifying coordinates or cluster colors."""
    figure, axes = plt.subplots(1, 3, figsize=(10.25, 3.65), constrained_layout=True)
    palette = plt.get_cmap("tab10")
    for axis, letter, perplexity, embedding in zip(axes, "abc", settings, embeddings):
        for cluster in range(8):
            points = embedding[clusters == cluster]
            axis.scatter(
                points[:, 0], points[:, 1], s=5.5, color=palette(cluster),
                alpha=0.72, linewidths=0, label=f"Cluster {cluster + 1}",
            )
        axis.set_title(f"({letter}) Perplexity = {perplexity}", color=NAVY,
                       fontweight="bold", fontsize=12, pad=10)
        axis.set_xlabel("t-SNE 1", fontsize=10, fontweight="bold")
        axis.set_ylabel("t-SNE 2", fontsize=10, fontweight="bold")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(colors=MUTED, labelsize=9)
        for coordinate in (axis.xaxis, axis.yaxis):
            for label in coordinate.get_ticklabels():
                label.set_fontweight("bold")
            coordinate.get_offset_text().set_fontweight("bold")
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9,
        bbox_to_anchor=(0.5, -0.17), markerscale=3.0, labelspacing=0.65,
    )
    return figure


def make_sensitivity_figure(output_dir=None, *, cmyk=True, recompute=False) -> Path:
    """Export only Figure 1.4, optionally using the publisher's CMYK convention."""
    settings, clusters, embeddings = load_sensitivity_coordinates(recompute=recompute)
    output_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "intro_tsne_sensitivity.pdf"
    figure = sensitivity_figure(settings, clusters, embeddings)
    try:
        with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
            if cmyk:
                ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
                    (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
                     if (path := shutil.which(name))), None
                )
                if ghostscript is None:
                    raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
                with tempfile.TemporaryDirectory(prefix=".figure14-", dir=output_dir) as temporary:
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
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--recompute", action="store_true", help="Refit the original pipeline instead of using reviewed coordinates.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    make_sensitivity_figure(args.output_dir, cmyk=args.cmyk, recompute=args.recompute)
