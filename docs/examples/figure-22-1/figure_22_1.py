"""Figure 22.1: Gaussian sample spectra, eigenvalues, and loading recovery."""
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
from matplotlib.ticker import NullLocator
from scipy.linalg import eigh


def spike_limits(beta, gamma, variance=1.):
    beta = np.asarray(beta, float)
    if np.any(beta <= 0) or gamma <= 0 or variance <= 0:
        raise ValueError("Positive spike, aspect ratio, and noise variance are required.")
    separated = beta > np.sqrt(gamma)
    eigenvalue = variance*np.where(separated, (1+beta)*(1+gamma/beta), (1+np.sqrt(gamma))**2)
    overlap = np.where(separated, (1-gamma/beta**2)/(1+gamma/beta), 0.)
    return eigenvalue, overlap


def mp_density(x, gamma, variance=1.):
    x = np.asarray(x, float)
    if gamma <= 0 or variance <= 0:
        raise ValueError("Positive gamma and variance are required.")
    a, b = variance*(1-np.sqrt(gamma))**2, variance*(1+np.sqrt(gamma))**2
    density = np.zeros_like(x)
    interior = (x > max(a, 0)) & (x < b)
    density[interior] = (np.sqrt((b-x[interior])*(x[interior]-a))
                         /(2*np.pi*gamma*variance*x[interior]))
    return density


def spike_calibration(seed=22041, replicates=10):
    rng = np.random.default_rng(seed)
    n, p = 600, 300
    betas = np.array([.2, .4, .6, .85, 1.2, 2., 4.])
    values = np.zeros((len(betas), replicates))
    overlaps = np.zeros_like(values)
    noise = rng.normal(size=(n, p))
    pure_eigenvalues = np.linalg.eigvalsh(noise.T @ noise/n)
    for repetition in range(replicates):
        base = rng.normal(size=(n, p))
        for j, beta in enumerate(betas):
            x = base.copy()
            x[:, 0] *= np.sqrt(1+beta)
            eigenvalues, vectors = eigh(x.T @ x/n, subset_by_index=[p-1, p-1])
            values[j, repetition] = eigenvalues[0]
            overlaps[j, repetition] = vectors[0, 0]**2
    return dict(seed=seed, n=n, p=p, gamma=p/n, betas=betas,
                eigenvalues=values, overlaps=overlaps, pure_eigenvalues=pure_eigenvalues,
                replicates=replicates)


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
    gamma = result["gamma"]
    beta = result["betas"]
    edge = np.sqrt(gamma)
    a, b = (1-edge)**2, (1+edge)**2
    ax = box(fig, 20., 44., 83., 88.)
    title(fig, 55., 142., "(a)  Noise spectrum")
    ax.hist(result["pure_eigenvalues"], bins=np.linspace(0., 3., 26), density=True,
            color=LIGHT, edgecolor="white", linewidth=.37)
    grid = np.linspace(a, b, 1601)
    ax.plot(grid, mp_density(grid, gamma), color=NAVY, lw=1.35)
    ax.set(xlim=(0, 3.06), ylim=(0, 1.04), xlabel="Eigenvalue")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, .3, .6, .9], ["0", "0.3", "0.6", "0.9"])
    finish_axes(ax)

    fine = np.sort(np.r_[np.geomspace(.17, 4.45, 800), edge])
    limits = spike_limits(fine, gamma)
    panels = [("(b)  Top eigenvalue", result["eigenvalues"], 128., (2.64, 6.24), [3, 4, 5, 6]),
              ("(c)  Squared overlap", result["overlaps"], 245., (-.055, 1.), [0, .25, .5, .75, 1])]
    for j, (name, matrix, x0, ylim, ticks) in enumerate(panels):
        ax = box(fig, x0, 44., 84., 88.)
        title(fig, x0+39., 142., name)
        ax.set_xscale("log")
        ax.set(xlim=(.17, 4.45), ylim=ylim, xlabel=r"Spike strength $\beta$")
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_xticks([.2, .5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4"])
        ax.xaxis.set_minor_locator(NullLocator())
        finish_axes(ax)
        ax.axvline(edge, color=RUST, lw=1.05, ls=(0, (3., 2.1)), zorder=2)
        ax.scatter(np.repeat(beta, matrix.shape[1]), matrix.ravel(),
                   s=7.4, color=STEEL, linewidths=.21, edgecolors="white", zorder=3)
        ax.plot(fine, limits[j], color=NAVY, lw=1.23, zorder=4)
        ax.plot(beta, np.median(matrix, axis=1), "D", ms=4.25,
                mfc=AMBER, mec="white", mew=.45, zorder=5)
    handles = [
        Line2D([], [], color=NAVY, lw=1.3, label="Asymptotic limit"),
        Line2D([], [], marker="o", color=STEEL, ms=3.5, ls="none", label="Replicate"),
        Line2D([], [], marker="D", color=AMBER, ms=4., ls="none", label="Median"),
        Line2D([], [], color=RUST, lw=1.05, ls=(0, (3., 2.1)), label=r"Threshold $\sqrt{\gamma}$")]
    key = fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 8.8/H),
                     ncol=4, columnspacing=1.68, handlelength=1.62, handletextpad=.46,
                     borderpad=0., fontsize=7.3)
    return check_layout(fig, key)


def export(folder, result):
    fields = ["pure_eigenvalues", "betas", "eigenvalues", "overlaps"]
    np.savez_compressed(folder/"spike.npz", **{k:result[k] for k in fields})
    info = {k:v for k, v in result.items() if k not in fields}
    beta = result["betas"]
    gamma = result["gamma"]
    limits = spike_limits(beta, gamma)
    info.update(betas=beta.tolist(), threshold=float(np.sqrt(gamma)),
                median_top=np.median(result["eigenvalues"], axis=1).tolist(),
                median_overlap=np.median(result["overlaps"], axis=1).tolist())
    (folder/"spike.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    with (folder/"spectrum.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["index", "noise_eigenvalue"])
        writer.writerows(enumerate(result["pure_eigenvalues"], 1))
    with (folder/"spike_runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["beta", "run", "top", "overlap", "limit_top", "limit_overlap"])
        for j, b in enumerate(beta):
            for i in range(result["replicates"]):
                writer.writerow([b, i+1, result["eigenvalues"][j, i], result["overlaps"][j, i],
                                 limits[0][j], limits[1][j]])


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
    pdf = out / "highdim_spike_calibration.pdf"
    result = spike_calibration()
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
