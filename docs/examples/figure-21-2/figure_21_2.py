"""Figure 21.2. Paired normal and tangential perturbations on a circle."""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import json

import numpy as np
from scipy.linalg import eigh, svd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def points(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("A finite point matrix with at least three rows is required.")
    return x


def neighbors(x, k):
    x = points(x)
    if not isinstance(k, (int, np.integer)) or not 1 <= k < len(x):
        raise ValueError("k must be an integer between 1 and n-1.")
    d2 = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(d2, np.inf)
    return np.argsort(d2, axis=1, kind="stable")[:, :k]


def local_lines(x, k=24):
    """One pass, using only the original observed sample; exclude each center."""
    x = points(x)
    index = neighbors(x, k)
    patch = x[index]
    mean = patch.mean(axis=1)
    centered = patch-mean[:, None, :]
    covariance = np.einsum("nki,nkj->nij", centered, centered)/k
    values, vectors = np.linalg.eigh(covariance)
    tangent = vectors[:, :, -1]
    projected = mean+np.sum((x-mean)*tangent, axis=1)[:, None]*tangent
    return projected, tangent, values


def gaussian_graph(x, h=.25, k=None):
    x = points(x)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("A positive finite bandwidth is required.")
    w = np.exp(-cdist(x, x, metric="sqeuclidean")/(2*h*h))
    np.fill_diagonal(w, 0)
    if k is not None:
        index = neighbors(x, k)
        mask = np.zeros((len(x), len(x)), dtype=bool)
        mask[np.arange(len(x))[:, None], index] = True
        w *= mask | mask.T
    return w


def density_correct(w, alpha=1):
    w = np.asarray(w, dtype=float)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or not np.isfinite(w).all():
        raise ValueError("A finite square graph is required.")
    if np.min(w) < 0 or not np.allclose(w, w.T):
        raise ValueError("Weights must be nonnegative and symmetric.")
    q = w.sum(axis=1)
    scale = np.zeros_like(q)
    positive = q > 0
    scale[positive] = q[positive]**(-alpha)
    return w*scale[:, None]*scale[None, :]


def spectral_coordinates(w, rank=2):
    """Right Markov eigenvectors; remove exactly the global constant function.

    Every nonisolated component contributes a constant mode. Component contrasts
    are retained, not silently dropped. A cut through the exact eigenvalue-one
    multiplicity is rejected. Finite nonconstant cutoff gaps are recorded.
    """
    w = np.asarray(w, float)
    if not 1 <= rank < len(w)-1:
        raise ValueError("Rank must leave a following eigenvalue.")
    degree = w.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("Remove isolated vertices explicitly before embedding.")
    components, _ = connected_components(w > 0, directed=False)
    if rank < components-1:
        raise ValueError("Requested coordinates split the constant eigenspace.")
    s = w/np.sqrt(degree[:, None]*degree[None, :])
    stationary = np.sqrt(degree/degree.sum())
    # Deflate the known global mode, rather than dropping an arbitrary eigenvector.
    deflated = s-2*np.outer(stationary, stationary)
    values, vectors = eigh(deflated, subset_by_index=[len(w)-rank-1, len(w)-1])
    values, vectors = values[::-1], vectors[:, ::-1]
    selected = vectors[:, :rank]
    residual = np.linalg.norm(deflated @ selected-selected*values[:rank], "fro")
    coordinates = selected/np.sqrt(degree[:, None])
    coordinates -= coordinates.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum(coordinates**2, axis=1)))
    if rms <= 1e-12:
        raise ValueError("Degenerate coordinate normalization.")
    coordinates /= rms
    return coordinates, dict(components=int(components), eigenvalues=values.tolist(),
                             cutoff_gap=float(values[rank-1]-values[rank]),
                             solver_residual=float(residual))


def align_to(z, reference):
    z, reference = np.asarray(z, float), np.asarray(reference, float)
    if z.shape != reference.shape:
        raise ValueError("Matched configurations of the same shape are required.")
    target = reference-reference.mean(axis=0)
    target /= np.sqrt(np.mean(np.sum(target**2, axis=1)))
    z = z-z.mean(axis=0)
    z /= np.sqrt(np.mean(np.sum(z**2, axis=1)))
    left, _, right = svd(z.T @ target)
    aligned = z @ (left @ right)
    error = float(np.sqrt(np.mean(np.sum((aligned-target)**2, axis=1))))
    return aligned, error


def neighborhood_loss(x, clean, k=12):
    estimated, target = neighbors(x, k), neighbors(clean, k)
    recall = np.array([len(set(a) & set(b))/k for a, b in zip(estimated, target)])
    return float(1-recall.mean())


def tangent_loss(tangent, target):
    # Operator norm of the difference of rank-one orthogonal projectors.
    return float(np.sqrt(np.maximum(0, 1-np.sum(tangent*target, axis=1)**2)).mean())


def circle_noise_sample(n, rng):
    theta = rng.uniform(0, 2*np.pi, n)
    y = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))
    tangent = np.column_stack((-np.sin(theta), np.cos(theta), np.zeros(n)))
    u = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2*np.pi, n)
    normal = np.cos(phi)[:, None]*y
    normal[:, 2] = np.sin(phi)
    return y, tangent, u[:, None]*normal, u[:, None]*tangent, theta


def experiment(seed=21031):
    rng = np.random.default_rng(seed)
    amplitudes = np.array([0., .04, .08, .12, .18, .26])
    n, replicates = 360, 6
    # Index by noise direction, preprocessing, amplitude, replicate and metric.
    errors = np.empty((2, 2, len(amplitudes), replicates, 3))
    draws = []
    residuals, gaps = [], []
    for rep in range(replicates):
        clean, tangent, normal_step, tangent_step, _ = circle_noise_sample(n, rng)
        draws.append((clean, normal_step, tangent_step))
        for d, step in enumerate((normal_step, tangent_step)):
            for j, sigma in enumerate(amplitudes):
                noisy = clean + sigma * step
                projected = local_lines(noisy, 24)[0]
                for p, cloud in enumerate((noisy, projected)):
                    # Refit the tangents in the cloud under evaluation.
                    _, fitted, _ = local_lines(cloud, 24)
                    w = density_correct(gaussian_graph(cloud, .22), alpha=1)
                    z, diagnostics = spectral_coordinates(w)
                    _, error = align_to(z, clean[:, :2])
                    errors[d, p, j, rep] = (neighborhood_loss(cloud, clean, 12),
                                             tangent_loss(fitted, tangent), error)
                    residuals.append(diagnostics["solver_residual"])
                    gaps.append(diagnostics["cutoff_gap"])
    clean, normal_step, tangent_step = map(np.stack, zip(*draws))
    info = dict(seed=seed, n=n, replicates=replicates, amplitudes=amplitudes.tolist(),
                line_neighbors=24, evaluation_neighbors=12, bandwidth=.22, alpha=1,
                directions=["Normal", "Tangential"], procedures=["Raw", "Projected"],
                losses=["loss_12nn", "tangent_loss", "embedding_loss"],
                median_errors=np.median(errors, axis=3).tolist(),
                max_solver_residual=max(residuals), min_cutoff_gap=min(gaps))
    data = dict(amplitudes=amplitudes, circle_errors=errors,
                clean=clean, normal_step=normal_step, tangent_step=tangent_step)
    return info, data


def verify(info, data):
    errors = data["circle_errors"]
    assert errors.shape == (2, 2, 6, 6, 3) and np.isfinite(errors).all()
    assert (errors >= 0).all() and (errors[..., :2] <= 1).all()
    np.testing.assert_array_equal(errors[0, :, 0], errors[1, :, 0])
    np.testing.assert_array_equal(errors[:, 0, 0, :, 0], 0.)
    np.testing.assert_allclose(np.linalg.norm(data["normal_step"], axis=2),
                               np.linalg.norm(data["tangent_step"], axis=2), atol=1e-14)
    np.testing.assert_allclose(info["median_errors"], np.median(errors, axis=3))
    assert info["max_solver_residual"] < 1e-11 and info["min_cutoff_gap"] > 0.
    print(f"Verified {errors.size} loss values from {info['replicates']} paired replicates.")


W, H = 334, 166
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
             fontsize=8.05, ha="center", va="center")


PANELS = [
    ("(a)  12-NN loss", .705, [0, .2, .4, .6]),
    ("(b)  Tangent error", .285, [0, .05, .10, .15, .20, .25]),
    ("(c)  Embedding loss", .17, [0, .05, .10, .15]),
]
SERIES = [
    ("Normal, raw", BLUE, 0, 0),
    ("Normal, projected", BLUE, 0, 1),
    ("Tangential, raw", AMBER, 1, 0),
    ("Tangential, projected", AMBER, 1, 1),
]


def curve_style(color, projected):
    return dict(color=color, lw=1.12 if projected else 1.21,
                ls=(0, (3.1, 2.35)) if projected else "-",
                marker="s" if projected else "o",
                ms=(5.95 if color == BLUE else 4.6) if projected else 3.15,
                mfc="none" if projected else color,
                mec=color if projected else "white",
                mew=.78 if projected else .32)


def draw(info, data):
    sigma = np.asarray(data["amplitudes"])
    medians = np.asarray(info["median_errors"])
    fig = plt.figure(figsize=(W/72, H/72), dpi=180, facecolor="white")
    for j, (title_text, high, ticks) in enumerate(PANELS):
        left, width = 22.5+111.*j, 83.5
        ax = box(fig, left, 48., width, 98.)
        title(fig, left+width/2-1.8, 156., title_text)
        ax.set(xlim=(-.015, .275), ylim=(-.045*high, high))
        ax.set_xticks([0, .08, .18, .26], ["0", "0.08", "0.18", "0.26"])
        ax.set_xticks([.04, .12], minor=True)
        ax.tick_params(which="minor", length=1.6, color="#78909F", width=.48)
        ax.tick_params(axis="x", pad=2.5, labelsize=6.8)
        ax.tick_params(axis="y", labelsize=6.85)
        ax.set_yticks(ticks, [f"{y:.0%}" if j == 0 else (f"{y:.2f}" if y else "0")
                              for y in ticks])
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            tick.set_weight("bold")
        ax.grid(axis="y", which="major", color="#D7E1E8", lw=.54)
        for name, color, direction, projected in SERIES:
            values = medians[direction, projected, :, j]
            style = curve_style(color, projected)
            # Draw markers separately so coincident paths cannot cover them.
            marker = style.pop("marker")
            ax.plot(sigma, values, marker="none", **style, zorder=2)
            if projected:
                ax.plot(sigma, values, marker="s", ms=style["ms"]-.4, mfc="white",
                        mew=0, ls="none", zorder=3)
            style["ls"] = "none"
            ax.plot(sigma, values, marker=marker, **style, zorder=4 if projected else 5)

    fig.text(.52, 24.5/H, r"Noise amplitude $\sigma$", weight="bold",
             ha="center", va="center", fontsize=8.3, color=INK)
    handles = [Line2D([], [], label=name, **curve_style(color, projected))
               for name, color, _, projected in SERIES]
    key = fig.legend(handles=handles, loc="center", ncol=4, fontsize=7.,
                     bbox_to_anchor=(.5, 8./H), handlelength=1.95,
                     borderpad=0., handletextpad=.42, columnspacing=1.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts)+list(key.get_texts())
    for ax in fig.axes:
        labels.extend(ax.get_xticklabels()+ax.get_yticklabels())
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


def write_tables(folder, info, data):
    with (folder / "replicates.csv").open("w", encoding="utf-8", newline="") as raw, \
         (folder / "medians.csv").open("w", encoding="utf-8", newline="") as summary:
        runs = csv.writer(raw, lineterminator="\n")
        medians = csv.writer(summary, lineterminator="\n")
        factors = ["direction", "procedure", "sigma"]
        runs.writerow([*factors, "replicate", *info["losses"]])
        medians.writerow([*factors, *info["losses"]])
        for d, direction in enumerate(info["directions"]):
            for p, procedure in enumerate(info["procedures"]):
                for j, sigma in enumerate(data["amplitudes"]):
                    group = [direction, procedure, sigma]
                    for idx, row in enumerate(data["circle_errors"][d, p, j], start=1):
                        runs.writerow([*group, idx, *row])
                    medians.writerow([*group, *info["median_errors"][d][p][j]])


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
    pdf = out / "noise_circle_metrics.pdf"
    info, data = experiment()
    verify(info, data)
    with plt.rc_context(STYLE):
        fig = draw(info, data)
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
    np.savez_compressed(out / "data/metrics.npz", **data)
    (out / "data/metrics.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_tables(out / "data", info, data)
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
