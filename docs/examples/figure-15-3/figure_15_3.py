"""Figure 15.3. Graph neighborhoods under uneven sampling on a cylinder."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

SEED = 20261022
K, EPS = 12, 0.7
EDGES = np.linspace(-4.5, 4.5, 13)
NAVY, INK = "#15365C", "#233C50"
TEAL, ORANGE = "#007B7B", "#CE5B0C"
GRID = "#DDE6EC"
W, H = 334, 306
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


def neighbor_radii(r, k):
    support_graph(r, k=k)
    work = r.copy()
    np.fill_diagonal(work, np.inf)
    radii = np.sort(work, axis=1)[:, k - 1]
    if np.any(radii <= 0):
        raise ValueError("Zero local scale: inspect duplicated observations.")
    return radii


def affinities(r, a, *, sigma=None, local_radii=None):
    if (sigma is None) == (local_radii is None):
        raise ValueError("Choose a global or local scale, not both.")
    if a.shape != r.shape or not np.array_equal(a, a.T) or np.any(np.diag(a)):
        raise ValueError("Use symmetric loop-free support of the same shape.")
    if sigma is not None:
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Bandwidth must be finite and positive.")
        exponent = r**2 / (2 * sigma**2)
    else:
        rho = np.asarray(local_radii, float)
        if rho.shape != (len(r),) or not np.isfinite(rho).all() or np.any(rho <= 0):
            raise ValueError("Use one finite positive radius per observation.")
        exponent = r**2 / np.outer(rho, rho)
    w = np.zeros_like(r)
    w[a] = np.exp(-exponent[a])
    if np.any(w[a] == 0):
        raise ValueError("Underflow must not silently alter graph support.")
    return w


def density_sample():
    rng = np.random.default_rng(SEED)
    u = np.r_[rng.uniform(size=150), rng.beta(2, 5, size=450)]
    rng.shuffle(u)
    s, h = 9*(u-.5), rng.uniform(0, 6, len(u))
    theta = s/3
    x = np.column_stack((3*np.sin(theta), h, 3*np.cos(theta)))
    normals = np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))
    return x, np.column_stack((s, h)), normals


def study():
    x, z, _ = density_sample()
    r = distances(x)
    radius = support_graph(r, radius=EPS)
    union = support_graph(r, k=K)
    rho = neighbor_radii(r, K)
    weights = [affinities(r, union, sigma=np.median(rho)),
               affinities(r, union, local_radii=rho)]
    degrees = [a.sum(axis=1) for a in (radius, union)]
    weighted = [w.sum(axis=1) for w in weights]
    normalized = [d / d.mean() for d in weighted]
    components = [connected_components(csr_matrix(a), directed=False,
                                       return_labels=False) for a in (radius, union)]
    centers = [np.argmin(np.sum((z - [t, 3])**2, axis=1)) for t in (-2.5, 2.5)]
    selected = np.argsort(r[centers], axis=1, kind="stable")[:, 1:K+1]
    assert np.all(np.count_nonzero(r[centers], axis=1) == len(x)-1)
    assert np.all((r[centers, :] <= rho[centers, None]).sum(axis=1) == K+1)
    graph_edges = [np.column_stack(np.nonzero(np.triu(a, 1))) for a in (radius, union)]
    data = dict(points=x, unrolled=z, centers=centers, nearest=selected, rho=rho,
                radius_edges=graph_edges[0], union_edges=graph_edges[1],
                radius_degree=degrees[0], union_degree=degrees[1],
                global_degree=weighted[0], local_degree=weighted[1], bin_edges=EDGES)
    info = dict(figure="15.3", seed=SEED, sample_size=len(x), k=K, epsilon=EPS,
                bandwidth=float(np.median(rho)), bin_counts=np.histogram(z[:, 0], EDGES)[0].tolist(),
                centers=[dict(index=int(i), rho=float(rho[i]), radius_degree=int(degrees[0][i]),
                              union_degree=int(degrees[1][i])) for i in centers])
    for name, counts, edges, count in zip(("radius", "union"), degrees, graph_edges, components):
        info[name] = dict(edge_count=len(edges), components=int(count),
                          min_degree=int(counts.min()), max_degree=int(counts.max()))
    for name, values in zip(("global", "local"), weighted):
        info[name] = dict(mean_degree=float(values.mean()), cv=float(values.std()/values.mean()))
    return (z, r, rho, centers, degrees, normalized), data, info


def panel(fig, x, y, title, title_y, ylabel, ylim, yticks):
    width = 129
    ax = fig.add_axes([x/W, y/H, width/W, 87/H])
    fig.text((x + width/2)/W, title_y/H, title, ha="center", va="center",
             color=NAVY, fontsize=8.35, weight="bold")
    ax.set(xlim=(-4.7, 4.7), ylim=ylim, xticks=[-4, -2, 0, 2, 4], yticks=yticks)
    ax.set_xlabel(r"Arc length $s$", fontsize=7.45, labelpad=1.6)
    ax.set_ylabel(ylabel, fontsize=7.45, labelpad=2.8)
    ax.tick_params(labelsize=6.75, length=2.2, width=.65, pad=1.7)
    plt.setp(ax.get_xticklabels()+ax.get_yticklabels(), weight="bold")
    return ax


def neighborhood(ax, z, r, rho, i, color):
    # The horizontal distance in space is the chord, not the arc length.
    t = np.linspace(0, 2*np.pi, 361)
    s, h = z[i]
    u = s + 6*np.arcsin(rho[i]*np.cos(t)/6)
    v = h + rho[i]*np.sin(t)
    assert u.min() > -4.5 and u.max() < 4.5 and v.min() > 0 and v.max() < 6
    d2 = (6*np.sin((z[:, 0]-s)/6))**2 + (z[:, 1]-h)**2
    np.testing.assert_allclose(d2, r[i]**2, atol=1.e-12)
    neighbors = np.flatnonzero((d2 <= rho[i]**2 + 1.e-12) & (d2 > 0))
    assert len(neighbors) == K
    ax.fill(u, v, facecolor=color, alpha=.09, edgecolor="none")
    ax.plot(u, v, lw=.9, color=color, zorder=3)
    ax.scatter(*z[neighbors].T, s=6.3, color=color, linewidths=.18,
               edgecolors="white", zorder=4)


def summarize(ax, s, values, color, marker):
    edges = EDGES
    bins = np.digitize(s, edges[1:-1])
    mid = (edges[1:] + edges[:-1])/2
    lo, med, hi = np.array([np.percentile(values[bins == j], [25, 50, 75])
                            for j in range(len(mid))]).T
    ax.scatter(s, values, s=2.8, color=color, alpha=.17, edgecolors="none", zorder=1)
    ax.fill_between(mid, lo, hi, facecolor=color, alpha=.20, zorder=2)
    line, = ax.plot(mid, med, color=color, marker=marker, lw=1.35, ms=3,
                    mec="white", mew=.35, zorder=3)
    return line


def plot(z, r, rho, centers, degrees, normalized):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    a = panel(fig, 24, 189, "(a) Uneven sampling", 298, "Height", (-.17, 6.17), [0, 2, 4, 6])
    b = panel(fig, 196, 189, "(b) Neighborhood radii", 298, r"12th-neighbor radius $\rho_i$",
              (0, 2.9), [0, .5, 1, 1.5, 2, 2.5])
    c = panel(fig, 24, 53, "(c) Unweighted degrees", 152, "Degree", (-2, 56), [0, 10, 20, 30, 40, 50])
    d = panel(fig, 196, 53, "(d) Weighted degrees", 152,
              "Degree / mean degree", (0, 1.75), [0, .5, 1, 1.5])
    for ax in (b, c, d):
        ax.grid(axis="y", color=GRID, lw=.4)

    s = z[:, 0]
    a.set_aspect("equal")
    a.scatter(*z.T, s=4.1, c="#B2C0C9", edgecolors="none")
    b.scatter(s, rho, s=4.4, c="#45698E", edgecolors="none", alpha=.57)
    fixed = b.axhline(EPS, color=INK, lw=1.0, ls=(0, (3, 2)), zorder=3)
    b.legend([fixed], [r"Fixed radius $\varepsilon = 0.7$"], loc="lower center",
             bbox_to_anchor=(.5, 1.018), frameon=False, fontsize=7.3,
             borderaxespad=0, borderpad=0, handlelength=1.9, labelcolor=INK)
    for i, color, xpos in zip(centers, (TEAL, ORANGE), (56, 121)):
        neighborhood(a, z, r, rho, i, color)
        for ax, y in ((a, z[i, 1]), (b, rho[i])):
            ax.scatter(s[i], y, s=18 if ax is a else 33, marker="D",
                       color=color, edgecolors="white", linewidths=.7, zorder=6)
        fig.text(xpos/W, 285/H, rf"$\rho$ = {rho[i]:.3f}", color=color, ha="center",
                 va="center", fontsize=7.5, weight="bold")

    d.axhline(1., lw=.8, ls=(0, (3, 2)), color=INK, zorder=2.1)
    for ax, series, names in (
            (c, degrees, [r"Radius ($\varepsilon = 0.7$)", "Union 12-NN"]),
            (d, normalized, [f"{scale} Gaussian  (CV = {v.std():.3f})"
                             for scale, v in zip(("Global", "Local"), normalized)])):
        lines = [summarize(ax, s, v, color, marker)
                 for v, color, marker in zip(series, (TEAL, ORANGE), ("o", "s"))]
        ax.legend(lines, names, loc="upper center", bbox_to_anchor=(.5, -.328),
                  frameon=False, fontsize=7, labelcolor=INK, handlelength=2.05,
                  handletextpad=.65, borderpad=0, borderaxespad=0, labelspacing=.44,
                  markerscale=1.28)
    fig.canvas.draw()
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < box.x0 < box.x1 < 1 and 0 < box.y0 < box.y1 < 1, (text.get_text(), box)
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
    pdf = out / "graph_geometry_density.pdf"
    with plt.rc_context(STYLE):
        chart, data, info = study()
        fig = plot(*chart)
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
    np.savez_compressed(out / "data/density.npz", **data)
    (out / "data/density.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
