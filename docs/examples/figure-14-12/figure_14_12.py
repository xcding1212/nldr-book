"""Figure 14.12: local neighborhood recovery at three fitting scales.

Recompute all overlaps from the archived coordinates, without fitting models.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = ROOT / "data" / "scale_comparison_12.npz"
STEM = "comparison_scale_sensitivity"
DATASETS = {"swiss": "Swiss roll", "digits": "Digits", "pbmc": "PBMC"}
METHODS = ("Isomap", "LLE", "LE", "t-SNE", "UMAP", "DM", "LTSA", "HLLE")
SCALES = (12, 24, 48)
K = 10
WIDTH, HEIGHT = 334, 240
NAVY, INK = "#16375B", "#253B50"
MARKS = (("o", "#007D80", 4.35), ("s", "#254E88", 4.0), ("D", "#D16B15", 3.95))


def neighbors(x, k=K):
    """Indices of the k nearest other rows, resolving ties by row index."""
    if not 0 < k < len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid neighbor count or nonfinite coordinates.")
    dist = squareform(pdist(x, "euclidean"))
    np.fill_diagonal(dist, np.inf)
    return np.argsort(dist, axis=1, kind="stable")[:, :k].copy()


def overlap(a, b):
    """Fraction of the original neighbor identities shared, averaged over rows."""
    if a.shape != b.shape:
        raise ValueError("Neighbor arrays must have the same dimensions.")
    return float((a[:, :, None] == b[:, None, :]).any(axis=2).mean())


def analyze(path=DATA):
    scores, between, seeds = {}, {}, {}
    with np.load(path, allow_pickle=False) as arrays:
        for dataset in DATASETS:
            ref = neighbors(arrays[dataset + "_reference"])
            scores[dataset], between[dataset], seeds[dataset] = {}, {}, {}
            for method in METHODS:
                graph = {q: neighbors(arrays[f"{dataset}_{method}_{q}_0"]) for q in SCALES}
                scores[dataset][method] = [overlap(ref, graph[q]) for q in SCALES]
                between[dataset][method] = {
                    f"{a}-{b}": overlap(graph[a], graph[b]) for a, b in combinations(SCALES, 2)
                }
                if method in ("t-SNE", "UMAP"):
                    runs = [graph[24]] + [
                        neighbors(arrays[f"{dataset}_{method}_24_{seed}"]) for seed in (1, 2)
                    ]
                    pairs = [overlap(a, b) for a, b in combinations(runs, 2)]
                    seeds[dataset][method] = {"pairs": pairs, "mean": float(np.mean(pairs))}
    return {"Q10": scores, "between_scales": between, "seed_agreement": seeds}


def draw(scores):
    """Only the horizontal coordinate encodes Q10; offset markers to avoid occlusion."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    for j, (dataset, title) in enumerate(DATASETS.items()):
        left = 40 + 99 * j
        ax = fig.add_axes([left / WIDTH, 54 / HEIGHT, 89 / WIDTH, 166 / HEIGHT])
        ax.set(xlim=(-.025, 1.025), ylim=(7.5, -.5))
        ax.set_title(title, color=NAVY, weight="bold", fontsize=9.2, pad=6)
        ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
        ax.set_yticks(range(len(METHODS)), METHODS)
        ax.tick_params(axis="both", length=0, pad=3, colors=INK, labelsize=6.6)
        ax.tick_params(axis="y", labelleft=(j == 0), pad=5, labelsize=7.7)
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), weight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color="#DCE4E9", linewidth=.48, zorder=0)
        for i in range(len(METHODS)+1):
            ax.axhline(i-.5, color="#A6B7C4" if i in (0, 8) else "#D3DEE6",
                       linewidth=.56 if i in (0, 8) else .40, clip_on=False)
        for row, method in enumerate(METHODS):
            xs = scores[dataset][method]
            ys = (row-.245, row, row+.245)
            ax.plot(xs, ys, color="#7D92A2", linewidth=.87, zorder=2)
            for x, y, (shape, color, size) in zip(xs, ys, MARKS):
                ax.plot(x, y, marker=shape, color=color, markersize=size,
                        markeredgewidth=.4, markeredgecolor="white", zorder=3)
    fig.text(183.5 / WIDTH, 30 / HEIGHT, r"Ten-neighbor overlap  $Q_{10}$",
             ha="center", va="center", color=INK, fontsize=8.3, weight="bold")
    keys = [Line2D([], [], color=c, marker=m, markersize=s+1.2, linestyle="none",
                   label=rf"$q = {q}$") for q, (m, c, s) in zip(SCALES, MARKS)]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(183.5/WIDTH, 11/HEIGHT),
               ncol=3, frameon=False, handlelength=1, handletextpad=.42,
               fontsize=8.2, columnspacing=2.3, labelcolor=INK)
    return fig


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
    folder = Path(output_dir)
    folder.mkdir(exist_ok=True, parents=True)
    report = analyze()
    review = json.loads(DATA.with_suffix(".json").read_text(encoding="utf-8"))
    for dataset in DATASETS:
        for method in METHODS:
            np.testing.assert_allclose(report["Q10"][dataset][method],
                                       review["Q10"][dataset][method], atol=1e-12, rtol=0)
    with (folder / "scale_scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset", "method", "Q10_q12", "Q10_q24", "Q10_q48",
                         "between_12_24", "between_12_48", "between_24_48"])
        for key in DATASETS:
            for m in METHODS:
                writer.writerow([key, m, *report["Q10"][key][m],
                                 *report["between_scales"][key][m].values()])
    pdf = folder / (STEM + ".pdf")
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42, "text.color": INK}):
        fig = draw(report["Q10"])
        try:
            fig.savefig(pdf.with_suffix(".png"), dpi=300, facecolor="white")
            if cmyk:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    rgb = Path(tmp) / "rgb.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf)
        finally:
            plt.close(fig)
    return pdf, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    pdf, report = main(args.output_dir, cmyk=args.cmyk)
    print(pdf)
    print(json.dumps(report, indent=2))
