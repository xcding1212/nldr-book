"""Reproduce approved Figure 1.1; export CMYK artwork to bookpub/figures."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next(
    (parent for parent in HERE.parents
     if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None
)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR is not None else HERE / "outputs"
INK = "#202124"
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


def pca_scores(data: np.ndarray) -> np.ndarray:
    """Compute the first two principal-component scores without sklearn."""
    centered = data - data.mean(axis=0, keepdims=True)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    return centered @ right_vectors[:2].T


def swiss_roll_figure():
    """Build Figure 1.1 without exporting or changing its scientific inputs."""
    ambient, latent, color = swiss_roll()
    projected = pca_scores(ambient)

    figure = plt.figure(figsize=(10.25, 3.55))
    figure.subplots_adjust(left=0.04, right=0.99, bottom=0.12, top=0.88, wspace=0.26)
    axis_3d = figure.add_subplot(1, 3, 1, projection="3d")
    axis_pca = figure.add_subplot(1, 3, 2)
    axis_latent = figure.add_subplot(1, 3, 3)

    scatter_kwargs = dict(c=color, cmap="viridis", s=7, alpha=0.76, linewidths=0)
    axis_3d.scatter(ambient[:, 0], ambient[:, 1], ambient[:, 2], **scatter_kwargs)
    axis_3d.set_title("(a)", color=INK, pad=10)
    axis_3d.view_init(elev=16, azim=-67)
    axis_3d.set_box_aspect((1, 0.8, 0.9))

    axis_pca.scatter(projected[:, 0], projected[:, 1], **scatter_kwargs)
    axis_pca.set_title("(b)", color=INK, pad=10)

    axis_latent.scatter(latent[:, 0], latent[:, 1], **scatter_kwargs)
    axis_latent.set_title("(c)", color=INK, pad=10)

    for axis in (axis_pca, axis_latent):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(colors=MUTED, labelsize=8)

    for axis in (axis_3d, axis_pca, axis_latent):
        coordinates = [axis.xaxis, axis.yaxis]
        if axis is axis_3d:
            coordinates.append(axis.zaxis)
        for coordinate in coordinates:
            for tick_label in coordinate.get_ticklabels():
                tick_label.set_fontweight("bold")
            coordinate.get_offset_text().set_fontweight("bold")

    return figure


def save_swiss_roll(output_dir: Path | str | None = None, *, cmyk: bool = True) -> Path:
    """Export the approved PDF and screen preview; CMYK is the publisher default."""
    output_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "intro_swiss_roll.pdf"
    figure = swiss_roll_figure()
    try:
        with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
            if cmyk:
                ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
                    (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
                     if (path := shutil.which(name))), None
                )
                if ghostscript is None:
                    raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN.")
                with tempfile.TemporaryDirectory(prefix=".figure11-", dir=output_dir) as temporary:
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    print(save_swiss_roll(args.output_dir, cmyk=args.cmyk))
