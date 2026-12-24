"""Figure 22.2: fixed noise energy on the circle, with two recovery targets."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import NullLocator
from scipy.linalg import eigh, svd
from scipy.spatial.distance import cdist


def validate_points(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or min(x.shape) < 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("A finite matrix with at least three observations is required.")
    return x


def gaussian_graph(x, bandwidth):
    x = validate_points(x)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Bandwidth b in exp(-distance_squared/b) must be positive.")
    w = np.exp(-cdist(x, x, metric="sqeuclidean")/bandwidth)
    np.fill_diagonal(w, 0)
    return w


def symmetric_operator(w):
    w = np.asarray(w, float)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("Finite nonnegative square weights are required.")
    if not np.allclose(w, w.T):
        raise ValueError("The graph must be symmetric.")
    degree = w.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("No isolated vertices are allowed.")
    return w/np.sqrt(degree[:, None]*degree[None, :]), degree


def spectral_fit(w, rank=2):
    s, degree = symmetric_operator(w)
    n = len(w)
    if not isinstance(rank, int) or not 1 <= rank < n-1:
        raise ValueError("Rank must be an integer leaving a following eigenvalue.")
    stationary = np.sqrt(degree/degree.sum())
    a = s-2*np.outer(stationary, stationary)
    values, vectors = eigh(a, subset_by_index=[n-rank-1, n-1])
    values, vectors = values[::-1], vectors[:, ::-1]
    u = vectors[:, :rank]
    residual = np.linalg.norm(a @ u-u*values[:rank], "fro")
    z = u/np.sqrt(degree[:, None])
    z -= z.mean(axis=0)
    z /= np.sqrt(np.mean(np.sum(z*z, axis=1)))
    return dict(coordinates=z, vectors=u, eigenvalues=values[:rank],
                cutoff_gap=float(values[rank-1]-values[rank]), residual=float(residual),
                operator=s, degree=degree)


def align(z, reference):
    z, reference = np.asarray(z, float), np.asarray(reference, float)
    if z.shape != reference.shape:
        raise ValueError("Matched configurations of the same shape are required.")
    a, b = z-z.mean(axis=0), reference-reference.mean(axis=0)
    a /= np.sqrt(np.mean(np.sum(a*a, axis=1)))
    b /= np.sqrt(np.mean(np.sum(b*b, axis=1)))
    left, _, right = svd(a.T @ b)
    aligned = a @ (left @ right)
    return aligned, float(np.sqrt(np.mean(np.sum((aligned-b)**2, axis=1))))


def neighbors(x, k=12):
    x = validate_points(x)
    if not 1 <= k < len(x):
        raise ValueError("Invalid neighbor count.")
    d = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def neighborhood_loss(x, clean, k=12):
    a, b = neighbors(x, k), neighbors(clean, k)
    return float(1-np.mean([len(set(i) & set(j))/k for i, j in zip(a, b)]))


def circle_study(seed=22042, replicates=6):
    rng = np.random.default_rng(seed)
    dimensions = np.array([40, 160, 640])
    n, tau, bandwidth = 300, 1.2, 2.
    # metric order: scaled affinity error, symmetric operator error,
    # aligned embedding error, neighborhood loss.
    errors = np.zeros((len(dimensions), replicates, 4))
    display = None
    residuals, gaps = [], []
    for repetition in range(replicates):
        theta = rng.uniform(0, 2*np.pi, n)
        clean = np.column_stack((np.cos(theta), np.sin(theta)))
        w0 = gaussian_graph(clean, bandwidth)
        clean_fit = spectral_fit(w0)
        for j, p in enumerate(dimensions):
            frame, _ = np.linalg.qr(rng.normal(size=(p, 2)))
            signal = clean @ frame.T
            observed = signal+tau/np.sqrt(p)*rng.normal(size=(n, p))
            w = gaussian_graph(observed, bandwidth)
            fitted = spectral_fit(w)
            kappa = np.exp(-2*tau*tau/bandwidth)
            affinity_error = np.linalg.norm((w-kappa*w0)/n, 2)
            operator_error = np.linalg.norm(fitted["operator"]-clean_fit["operator"], 2)
            aligned, error = align(fitted["coordinates"], clean_fit["coordinates"])
            errors[j, repetition] = (affinity_error, operator_error, error,
                                     neighborhood_loss(observed, clean))
            residuals.append(fitted["residual"])
            gaps.append(fitted["cutoff_gap"])
            if repetition == 0 and p == 640:
                display = dict(clean=clean, theta=theta, embedding=aligned,
                               clean_embedding=clean_fit["coordinates"])
    return dict(seed=seed, dimensions=dimensions, n=n, tau=tau, bandwidth=bandwidth,
                errors=errors, replicates=replicates, display=display,
                max_residual=max(residuals), min_gap=min(gaps))


W, H = 334, 151
NAVY, INK = "#15365C", "#233C50"
BLUE, AMBER = "#2368A1", "#CA680F"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "axes.labelcolor": INK, "axes.labelweight": "bold",
         "axes.labelsize": 7.75, "axes.labelpad": 2.55,
         "axes.spines.right": False, "axes.spines.top": False,
         "axes.edgecolor": "#78909F", "axes.linewidth": .65,
         "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
         "xtick.labelsize": 7.05, "ytick.labelsize": 7.05,
         "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
         "xtick.major.size": 2.15, "ytick.major.size": 2.15,
         "xtick.major.width": .65, "ytick.major.width": .65,
         "legend.fontsize": 7.3, "legend.handlelength": 1.95,
         "legend.handletextpad": .55, "legend.frameon": False,
         "legend.labelcolor": INK, "legend.borderaxespad": .1}


def box(fig, x, y, w, h):
    return fig.add_axes([x/W, y/H, w/W, h/H])


def title(fig, cx, y, name):
    fig.text(cx/W, y/H, name, weight="bold", color=NAVY,
             fontsize=7.9, ha="center", va="center")


STEEL, RUST, LIGHT = "#4B89AB", "#AC385D", "#B7D5E5"


def finish_axes(ax):
    ax.grid(axis="y", which="major", color="#D9E4EB", lw=.5)
    for tick in ax.get_xticklabels()+ax.get_yticklabels():
        tick.set_weight("bold")


def check_layout(fig, key):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts)+list(key.get_texts())
    for ax in fig.axes:
        if not ax.axison:
            continue
        labels.extend(ax.get_xticklabels()+ax.get_yticklabels()+[ax.xaxis.label, ax.yaxis.label]+list(ax.texts))
    previous = []
    for item in labels:
        if not item.get_visible() or not item.get_text():
            continue
        rect = item.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        if not (0 < rect.x0 < rect.x1 < 1 and 0 < rect.y0 < rect.y1 < 1):
            print("Check edge:", item.get_text(), rect)
        for name, other in previous:
            if rect.overlaps(other):
                print("Check overlap:", item.get_text(), name)
        previous.append((item.get_text(), rect))
    bounds = key.get_window_extent(renderer).transformed(fig.transFigure.inverted())
    assert 0 < bounds.x0 < bounds.x1 < 1 and 0 < bounds.y0 < bounds.y1 < 1, bounds
    return fig


def draw(result):
    fig = plt.figure(figsize=(W/72, H/72), dpi=180, facecolor="white")
    # Order the clean fit by angle only when drawing its reference curve.
    display = result["display"]
    theta = display["theta"]
    order = np.argsort(theta)
    clean = display["clean_embedding"][np.r_[order, order[0]]]
    fit = display["embedding"]
    ax = box(fig, 4., 39., 98., 98.)
    title(fig, 53., 142., "(a)  Spectral fit")
    ax.set(aspect="equal", xlim=(-1.24, 1.24), ylim=(-1.24, 1.24))
    ax.set_axis_off()
    ax.scatter(*fit.T, c=theta, cmap="viridis", vmin=0., vmax=2*np.pi, s=4.8,
               linewidths=.12, edgecolors="white", zorder=2)
    ax.plot(*clean.T, lw=1.29, color="white", zorder=3)
    ax.plot(*clean.T, lw=.70, color=NAVY, zorder=4)
    fig.text(53./W, 87./H, r"$p=640$", ha="center", va="center",
             fontsize=8.65, color=INK)
    dims = result["dimensions"]
    for j, label in enumerate(["(b)  Coordinate loss", "(c)  12-NN loss"]):
        x0 = (128., 246.)[j]
        ax = box(fig, x0, 44., 82.5, 88.)
        title(fig, x0+38., 142., label)
        ax.set_xscale("log")
        ax.set(xlim=(24, 1050), xlabel=r"Dimension $p$")
        ax.set_xticks(dims, [str(x) for x in dims])
        ax.xaxis.set_minor_locator(NullLocator())
        if j == 0:
            ax.set_ylim(0, .325)
            ax.set_yticks([0., .1, .2, .3], ["0", "0.1", "0.2", "0.3"])
        else:
            ax.set_ylim(0, 1.015)
            ax.set_yticks([0., .25, .5, .75, 1.], ["0", "25%", "50%", "75%", "100%"])
        finish_axes(ax)
        raw = result["errors"][:, :, j+2]
        med = np.median(raw, axis=1)
        ax.plot(dims, med, color=AMBER, lw=1.27, zorder=2)
        ax.plot(dims, med, "D", ms=4.8, mfc=AMBER, mec="white", mew=.5, zorder=4)
        offsets = ([(3.25, 5.8), (7., 6.4), (-2.5, -5.75)] if j == 0 else
                   [(3.65, 5.6), (1., 6.), (-2.6, 5.6)])
        for x, y, offset in zip(dims, med, offsets):
            ax.annotate(f"{y:.1%}" if j else f"{y:.3f}", xy=(x, y), xytext=offset,
                        textcoords="offset points", ha="center",
                        va="bottom" if offset[1] > 0 else "top",
                        fontsize=6.9, fontweight="bold", color="#934806",
                        bbox=dict(facecolor="white", edgecolor="none", pad=.2))

    dots = tuple(Line2D([], [], marker="o", ls="none", color=plt.cm.viridis(t), ms=3.7)
                 for t in (.08, .5, .92))
    handles = [Line2D([], [], color=NAVY, lw=1.), dots,
               Line2D([], [], color=AMBER, marker="D", ms=3.8, lw=1.2)]
    key = fig.legend(handles, ["Clean spectral fit", "Noisy fit", "Median of six runs"],
                     handler_map={tuple: HandlerTuple(ndivide=None, pad=.06)},
                     loc="center", bbox_to_anchor=(.5, 8.8/H), ncol=3, columnspacing=1.9,
                     handlelength=2.0, handletextpad=.64, borderpad=0., fontsize=7.3)
    return check_layout(fig, key)


def export(folder, result):
    panel = result["display"]
    dims, errors = result["dimensions"], result["errors"]
    np.savez_compressed(folder/"circle.npz", dimensions=dims, errors=errors, **panel)
    fields = ["affinity_error", "operator_error", "coordinate_loss", "neighbor_loss"]
    info = {k:v for k,v in result.items() if k not in ("dimensions", "errors", "display")}
    info.update(dimensions=dims.tolist(), k=12, display_dimension=640, display_run=1,
                measures=fields, medians=np.median(errors, axis=1).tolist())
    (folder/"circle.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    with (folder/"circle_runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["p", "run"]+fields)
        for j, p in enumerate(dims):
            for i, values in enumerate(errors[j]):
                writer.writerow([p, i+1, *values])
    with (folder/"coordinates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "angle", "target_1", "target_2", "aligned_1", "aligned_2"])
        for i, t in enumerate(panel["theta"]):
            writer.writerow([i+1, t, *panel["clean_embedding"][i], *panel["embedding"][i]])


def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.4", "-dPDFSETTINGS=/prepress",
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
    pdf = out / "highdim_circle.pdf"
    result = circle_study()
    with plt.rc_context(STYLE):
        fig = draw(result)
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
    export(out / "data", result)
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
