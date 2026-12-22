"""Figure 15.4 and Table 15.1. Local geometry and graph diagnostics."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist,squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.optimize import brentq
import numpy as np


SEED = 20261022

NAVY, INK = "#15365C", "#233C50"
TEAL, ORANGE = "#007B7B", "#C65609"
GRID = "#DDE6EC"
W, H = 334, 190
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
         "pdf.fonttype":42, "axes.labelcolor":INK, "axes.labelweight":"bold",
         "axes.spines.right":False, "axes.spines.top":False,
         "axes.edgecolor":"#78909F", "axes.linewidth":.65,
         "xtick.color":INK, "ytick.color":INK, "axes.axisbelow":True}


def distances(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Use at least three finite observations in a matrix.")
    return squareform(pdist(x))


def support_graph(r, *, k=None, radius=None, mutual=False):
    r = np.asarray(r, float)
    if (r.ndim != 2 or r.shape[0] != r.shape[1]
            or not np.isfinite(r).all() or np.any(r < 0)
            or not np.allclose(r, r.T) or not np.allclose(np.diag(r), 0)):
        raise ValueError("Use a finite symmetric dissimilarity matrix with zero diagonal.")
    if (k is None) == (radius is None):
        raise ValueError("Specify exactly one neighborhood rule.")
    n = len(r)
    if radius is not None:
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Radius must be finite and positive.")
        a = r <= radius
    else:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k < n:
            raise ValueError("Neighbor count must be an integer between 1 and n-1.")
        work = r.copy()
        np.fill_diagonal(work, np.inf)
        order = np.argsort(work, axis=1, kind="stable")[:, :k]
        directed = np.zeros((n, n), bool)
        directed[np.arange(n)[:, None], order] = True
        a = directed & directed.T if mutual else directed | directed.T
    np.fill_diagonal(a, False)
    return a


def density_sample():
    rng = np.random.default_rng(SEED)
    u = np.r_[rng.uniform(size=150), rng.beta(2, 5, size=450)]
    rng.shuffle(u)
    s, h = 9*(u-.5), rng.uniform(0, 6, len(u))
    theta = s/3
    x = np.column_stack((3*np.sin(theta), h, 3*np.cos(theta)))
    normals = np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))
    return x, np.column_stack((s, h)), normals


def tangent_diagnostics(x, a, normals):
    """Use patch-centered PCA for estimation, center-relative offsets for coverage."""
    n = len(x)
    angle = np.full(n, np.nan)
    coverage = np.full(n, np.nan)
    for i in range(n):
        ids = np.r_[i, np.flatnonzero(a[i])]
        patch = x[ids] - x[ids].mean(axis=0)
        eigenvalues, vectors = np.linalg.eigh(patch.T @ patch / len(ids))
        if len(ids) < 3 or eigenvalues[1] <= 1e-12 * max(1.0, eigenvalues[2]):
            continue
        angle[i] = np.degrees(np.arccos(np.clip(abs(vectors[:, 0] @ normals[i]), 0, 1)))
        offsets = x[ids] - x[i]
        tangent = offsets - (offsets @ normals[i])[:, None] * normals[i]
        vals = np.linalg.eigvalsh(tangent.T @ tangent / len(ids))
        coverage[i] = max(vals[1], 0) / vals[2] if vals[2] > 0 else np.nan
    return angle, coverage


def graph_diagnostics(r, a, intrinsic, x, normals, cross=None):
    if np.any(r[a] <= 0):
        raise ValueError("Positive edge lengths required; duplicates need explicit treatment.")
    count = connected_components(csr_matrix(a), directed=False, return_labels=False)
    path = shortest_path(csr_matrix(np.where(a, r, 0)), directed=False)
    angles, coverage = tangent_diagnostics(x, a, normals)
    upper = np.triu(np.ones_like(a), 1).astype(bool)
    finite = upper & np.isfinite(path)
    summary = dict(components=int(count), edges=int(np.count_nonzero(np.triu(a, 1))),
                   cross_fold_edges=0 if cross is None else int(np.count_nonzero(np.triu(a & cross, 1))),
                   connected_pair_fraction=float(finite.sum() / upper.sum()),
                   median_path_ratio=float(np.median(path[finite] / intrinsic[finite])),
                   median_angle=float(np.nanmedian(angles)),
                   p90_angle=float(np.nanpercentile(angles, 90)),
                   invalid_patches=int(np.isnan(angles).sum()),
                   median_coverage=float(np.nanmedian(coverage)))
    return summary, angles, coverage


def folded_sample():
    lo, hi = 1.5*np.pi, 3.5*np.pi
    arc = lambda t: .5*(t*np.sqrt(1+t*t) + np.arcsinh(t))
    s = np.linspace(arc(lo), arc(hi), 60)
    t = np.array([brentq(lambda q: arc(q)-value, lo, hi) for value in s])
    tt, hh = np.meshgrid(t, np.linspace(0, 12, 9), indexing="ij")
    ss, _ = np.meshgrid(s-s[0], np.linspace(0, 12, 9), indexing="ij")
    tt, hh, ss = tt.ravel(), hh.ravel(), ss.ravel()
    x = np.column_stack((tt*np.cos(tt), hh, tt*np.sin(tt)))
    normal = np.column_stack((-(np.sin(tt)+tt*np.cos(tt)), np.zeros_like(tt),
                               np.cos(tt)-tt*np.sin(tt)))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return x, np.column_stack((ss, hh)), tt, normal


def study():
    data = {}
    records = []
    samples = []

    def compare(key, surface, rule, a, cross=None):
        rec, angles, eta = graph_diagnostics(r, a, intrinsic, x, normals, cross)
        keep = np.isfinite(angles)
        if not np.array_equal(keep, np.isfinite(eta)):
            raise ValueError("Angle and coverage must use the same valid patches.")
        rec.update(key=key, surface=surface, rule=rule, valid_patches=int(keep.sum()))
        records.append(rec)
        data[key+"_edges"] = np.column_stack(np.nonzero(np.triu(a, 1)))
        data[key+"_angle"] = angles
        data[key+"_coverage"] = eta
        return eta[keep], angles[keep]

    x, z, t, normals = folded_sample()
    data.update(folded_x=x, folded_z=z, folded_t=t, folded_normals=normals)
    r, intrinsic = distances(x), distances(z)
    cross = abs(t[:, None]-t[None, :]) > np.pi
    for key, e in (("fold24", 2.4), ("fold70", 7.0)):
        compare(key, "Folded surface", f"Radius {e:.1f}", support_graph(r, radius=e), cross)

    x, z, normals = density_sample()
    data.update(cylinder_x=x, cylinder_z=z, cylinder_normals=normals)
    r, intrinsic = distances(x), distances(z)
    for key, rule, a in (("radius07", "Radius 0.7", support_graph(r, radius=.7)),
                         ("union12", "Union 12-NN", support_graph(r, k=12)),
                         ("union48", "Union 48-NN", support_graph(r, k=48))):
        eta, angles = compare(key, "Cylindrical patch", rule, a)
        if not np.all((angles > .04) & (angles < 45)):
            raise ValueError("The angle axis would omit observations.")
        samples.append((eta, angles))
    return samples, data, dict(figure="15.4", table="15.1", seed=SEED, rows=records)


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Surface", "Graph rule", "Components", "Cross-fold edges",
                         "Median path ratio", "Median coverage", "Median error (degrees)",
                         "Failed patches"])
        for rec in rows:
            writer.writerow([rec["surface"], rec["rule"], rec["components"],
                             rec["cross_fold_edges"], f"{rec['median_path_ratio']:.3f}",
                             f"{rec['median_coverage']:.3f}", f"{rec['median_angle']:.2f}",
                             rec["invalid_patches"]])


def plot(samples):
    colors = (TEAL, ORANGE, NAVY)
    lines = ("-", (0, (3.7, 1.4)), (0, (1.25, 1.1)))
    names = (r"Radius $\varepsilon=0.7$", "Union 12-NN", "Union 48-NN")
    fig = plt.figure(figsize=(W/72, H/72), facecolor="white", dpi=144)
    for j, (left, title, xlabel) in enumerate((
            (32, "(a)  Directional coverage", r"Coverage ratio $\eta_i$"),
            (193, "(b)  Tangent-plane error", r"Largest principal angle ($^\circ$)"))):
        width = 134
        ax = fig.add_axes([left/W, 45/H, width/W, 111/H])
        fig.text((left+width/2)/W, 182/H, title, fontsize=8.6, fontweight="bold",
                 color=NAVY, ha="center", va="center")
        fig.text((left+1)/W, 168.3/H, "Median", color=INK, fontsize=7.1, va="center")
        ax.set_ylim(-.02, 1.025)
        ax.set_yticks([0,.25,.5,.75,1], ["0","0.25","0.50","0.75","1"])
        ax.tick_params(length=2.1, width=.62, pad=2, labelsize=6.85)
        if j == 0:
            low, high = 0., 1.
            ax.set_ylabel("Fraction of valid patches", fontsize=7.55, labelpad=3)
            ax.set_xticks(np.linspace(0,1,6), ["0","0.2","0.4","0.6","0.8","1"])
        else:
            low, high = .04, 45.
            ax.set_xscale("log")
            ticks = [.05,.2,1,5,20]
            ax.set_xticks(ticks, [str(x) for x in ticks])
            ax.minorticks_off()
        ax.set_xlim(low, high)
        ax.set_xlabel(xlabel, fontsize=7.6, labelpad=2.8)
        plt.setp(ax.get_xticklabels()+ax.get_yticklabels(), weight="bold")
        ax.grid(color=GRID, lw=.45)
        ax.axhline(.5, color="#778C9C", lw=.75, ls=(0,(3,2.7)), zorder=1.8)
        for index, (pair, hue, ls) in enumerate(zip(samples, colors, lines)):
            vals = np.sort(pair[j])
            cum = np.arange(1, len(vals)+1) / len(vals)
            ax.step(np.r_[low, vals, high], np.r_[0., cum, 1.], where="post",
                    color=hue, ls=ls, lw=1.21, dash_capstyle="butt", zorder=3+index)
            m = np.median(vals)
            label = f"{m:.3f}" if j == 0 else rf"{m:.2f}$^\circ$"
            fig.text((left+46+index*35)/W, 168.3/H, label, color=hue, va="center",
                     ha="center", fontsize=7.75, fontweight="bold")
    keys = [Line2D([],[], color=c, lw=1.65, linestyle=ls, label=label)
            for c, ls, label in zip(colors, lines, names)]
    fig.legend(handles=keys, ncol=3, frameon=False, loc="center",
               bbox_to_anchor=(.52, 9/H), fontsize=7.9, labelcolor=INK,
               handlelength=2.5, handletextpad=.55, columnspacing=2.3)
    fig.canvas.draw()
    for txt in fig.findobj(matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text():
            continue
        box = txt.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < box.x0 < box.x1 < 1 and 0 < box.y0 < box.y1 < 1, (txt.get_text(), box)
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
    out = Path(output_dir)
    if (out / "data").resolve() == Path(__file__).resolve().parent / "data":
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    pdf = out / "graph_geometry_local_patches.pdf"
    with plt.rc_context(STYLE):
        chart, data, info = study()
        fig = plot(chart)
        try:
            fig.savefig(pdf.with_suffix(".png"), dpi=300)
            if cmyk:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    rgb = Path(temp) / "source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf)
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data/patches.npz", **data)
    (out / "data/patches.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_table(out / "data/table_15_1.csv", info["rows"])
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
