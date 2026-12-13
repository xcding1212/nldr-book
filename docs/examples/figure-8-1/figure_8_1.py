"""Figure 8.1: exact affine reconstruction, not a fitted LLE embedding."""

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
from matplotlib.patches import FancyArrowPatch
import numpy as np

WIDTH, HEIGHT = 334, 144
NAVY, INK = "#17365D", "#1A3047"
COLORS = ("#007F86", "#CA7819", "#344F88")
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "stix",
         "pdf.fonttype": 42, "ps.fonttype": 42}


def make_data():
    """Map the neighbors and the reconstructed point by T(x) = A x + b."""
    neighbors = np.array([[0., 0.], [1., 0.], [0., 1.]])
    weights = np.array([0.45, 0.30, 0.25])
    A = np.array([[1.22, 0.58], [0.26, 1.00]])
    b = np.array([0.12, 0.05])
    # Each point occupies a row, so the linear map acts on the right by A.T.
    mapped = neighbors @ A.T + b
    point = weights @ neighbors
    mapped_point = A @ point + b
    np.testing.assert_allclose(weights.sum(), 1., rtol=0, atol=1e-14)
    np.testing.assert_allclose(mapped_point, weights @ mapped, rtol=0, atol=1e-14)
    return dict(neighbors=neighbors, weights=weights, A=A, b=b,
                mapped=mapped, point=point, mapped_point=mapped_point)


def draw(data):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT), aspect="equal")
    ax.set_axis_off()

    def label(x, y, text, size, color=INK, weight="normal"):
        ax.text(x, y, text, color=color, fontsize=size, weight=weight,
                ha="center", va="center", zorder=5)

    # Use one common scale and translate each diagram into its own panel.
    panels = (
        ("Original neighborhood", 76, data["neighbors"], data["point"], ""),
        ("Transformed neighborhood", 258, data["mapped"], data["mapped_point"], r"^{\prime}"),
    )
    for heading, cx, neighbors, point, prime in panels:
        scale = 82
        origin = np.array([cx - scale * np.ptp(neighbors[:, 0]) / 2, 34]) - scale * neighbors[0]
        vertices = origin + scale * neighbors
        star = origin + scale * point
        label(cx, 136, heading, 9.2, NAVY, "bold")
        ax.plot(*vertices[[0, 1, 2, 0]].T, color="#637E92", lw=1.05,
                solid_joinstyle="round", zorder=1)
        for j, (vertex, offset, color) in enumerate(zip(
                vertices, ((-12.0, -2.0), (12.5, -2.0), (-12.0, 3.0)), COLORS), 1):
            ax.plot(*np.stack([vertex, star]).T, lw=0.85, color="#7891A4",
                    linestyle=(0, (1.15, 2.1)), dash_capstyle="round", zorder=2)
            ax.scatter(*vertex, s=8.0**2, color=color, edgecolors="white",
                       linewidths=0.7, zorder=3)
            label(*(vertex + offset), rf"$X_{j}{prime}$", 11.3)
        ax.scatter(*star, marker="*", s=14.5**2, color=NAVY,
                   edgecolors="white", linewidths=0.55, zorder=4)
        label(*(star + (11.0, 9.0)), rf"$X_i{prime}$", 11.4, NAVY)
        terms = "+".join(f"{weight:.2f}X_{j}{prime}"
                         for j, weight in enumerate(data["weights"], 1))
        label(cx, 10.4, rf"$X_i{prime}={terms}$", 10.0)

    label(WIDTH / 2, 85, r"$T(x)=Ax+b$", 10.6, NAVY)
    ax.add_patch(FancyArrowPatch((138, 73), (196, 73), arrowstyle="-|>",
                                mutation_scale=11, lw=1.3, color=NAVY,
                                shrinkA=0, shrinkB=0))
    return fig


def report(data):
    return {
        "figure": "8.1", "construction": "Exact affine reconstruction",
        **{key: value.tolist() for key, value in data.items()},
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


def main(output_dir="outputs", *, cmyk=False):
    out = Path(output_dir)
    if (out / "data").resolve() == Path(__file__).resolve().parent / "data":
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    data = make_data()
    pdf = out / "lle_local_reconstruction.pdf"
    with plt.rc_context(STYLE):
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
    np.savez_compressed(out / "data/affine_reconstruction.npz", **data)
    (out / "data/affine_reconstruction.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk))
