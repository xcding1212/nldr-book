"""Figure 19.1. One observed parabola under two latent parameterizations."""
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
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
from scipy.integrate import quad


def warp(t):
    return np.expm1(2 * np.asarray(t)) / np.expm1(2)


def unwarp(u):
    return np.log1p(np.expm1(2) * np.asarray(u)) / 2


def curve(t):
    x = 2 * np.asarray(t) - 1
    return np.column_stack((x, x*x))


def density(u):
    return np.expm1(2) / (2 * (1 + np.expm1(2) * np.asarray(u)))


def identifiability_example():
    t = np.linspace(0, 1, 201)
    u = warp(t)
    x = curve(t)
    recovered = curve(unwarp(u))
    j = len(t) // 2
    half = float(u[j])
    grid = np.unique(np.r_[np.linspace(0, 1, 1601), half])
    report = dict(observations=len(t), t_mid=float(t[j]), u_mid=half,
                  observed_mid=x[j].tolist(),
                  max_observation_difference=float(np.max(np.abs(x-recovered))),
                  max_coordinate_difference=float(np.max(np.abs(t-u))),
                  shaded_probability=quad(density, 0, half, epsabs=1e-13)[0],
                  total_probability=quad(density, 0, 1, epsabs=1e-13)[0])
    arrays = dict(t=t, u=u, x=x, reconstructed=recovered, grid=grid, density=density(grid))
    return report, arrays


def verify(report, data):
    np.testing.assert_allclose(data["x"], data["reconstructed"], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(report["observed_mid"], [0., 0.])
    np.testing.assert_allclose(report["u_mid"], 1/(1+np.e), atol=1e-14, rtol=0)
    np.testing.assert_allclose([report["shaded_probability"], report["total_probability"]],
                               [.5, 1.], atol=1e-13, rtol=0)
    np.testing.assert_allclose(density(data["u"])*2*np.exp(2*data["t"])/np.expm1(2),
                               1., atol=1e-14, rtol=0)


W, H = 334, 298
NAVY, INK = "#15365C", "#233C50"
TEAL, GOLD, GRAY, BLACK = "#007E81", "#B75C09", "#687F8D", "#111B25"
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
             fontsize=9.1, ha="center", va="center")


def mark(ax, x, y, face):
    ax.scatter(x, y, s=43, c="white", linewidths=0, zorder=7)
    ax.scatter(x, y, s=26, c=[face], edgecolors=BLACK, linewidths=1.02, zorder=8)


def parabola(ax, x, values, cmap, symbol, text):
    ax.set(xlim=(-1.08, 1.08), ylim=(-.105, 1.075), xlabel="Observed x",
           ylabel="Observed y", aspect="equal")
    ax.set_xticks([-1, -.5, 0, .5, 1], ["\u22121", "\u22120.5", "0", "0.5", "1"])
    ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
    # Adjacent observations are joined only to render the continuous parabola.
    segments = np.stack((x[:-1], x[1:]), axis=1)
    ax.add_collection(LineCollection(segments, colors=cmap((values[1:]+values[:-1])/2),
                                     linewidths=2.8, capstyle="round"))
    j = len(x)//2
    mark(ax, *x[j], cmap(values[j]))
    ax.annotate(symbol+text+"$", xy=x[j], xytext=(0, .56), ha="center",
                va="center", fontsize=8.9, color=INK,
                arrowprops=dict(arrowstyle="-", lw=.75, color=GRAY, shrinkA=2, shrinkB=5.1))


def transformation(ax, report, data):
    t, u = data["t"], data["u"]
    a, b = report["t_mid"], report["u_mid"]
    ax.set(xlim=(0, 1.035), ylim=(0, 1.045),
           xlabel=r"Original coordinate $t$", ylabel=r"New coordinate $u$")
    ax.plot(t, u, lw=1.7, color=TEAL, label=r"$g(t)$", zorder=3)
    ax.plot(t, t, ls=(0, (3, 2)), color=GRAY, lw=1.05, label="Identity")
    ax.plot([0, a, a], [b, b, 0], color=INK, lw=.83, ls=(0, (1.25, 1.7)), zorder=2)
    mark(ax, a, b, TEAL)
    ax.text(.57, .165, r"$(0.5,\,0.269)$", ha="left", va="center", fontsize=7.1, color=INK)
    ax.legend(loc="upper left")
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])


def densities(ax, report, data):
    x, p = data["grid"], data["density"]
    b = report["u_mid"]
    ax.set(xlim=(0, 1.035), ylim=(0, 3.36), xlabel="Latent value", ylabel="Density")
    ax.fill_between(x, p, 0, where=x <= b, color="#F8D9AC", lw=0)
    ax.vlines(b, 0, density(b), lw=.9, color=GOLD, zorder=2)
    ax.plot(x, p, lw=1.65, color=GOLD, label=r"Density of $U$")
    ax.axhline(1., color=GRAY, lw=1.05, ls=(0, (3, 2)), label=r"Density of $T$")
    ax.annotate("50% probability", xy=(.122, 1.32), xytext=(.39, 1.75),
                fontsize=7.1, weight="bold", color="#924506", va="center", ha="left",
                arrowprops=dict(arrowstyle="->", color=GOLD, lw=.86,
                                shrinkA=1, shrinkB=0, mutation_scale=7))
    ax.legend(loc="upper right")
    ax.set_yticks([0, 1, 2, 3])


def draw(report, data):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    cmap = plt.get_cmap("viridis")
    left, right, width = 37., 201.5, 122.5
    for pos, heading, name in [(left, "(a)  Original coordinate", "(c)  Coordinate change"),
                               (right, "(b)  Relabeled coordinate", "(d)  Latent densities")]:
        title(fig, pos+width/2, 289., heading)
        title(fig, pos+width/2, 132., name)
    a, b = [box(fig, pos, 206.5, width, 71.1) for pos in (left, right)]
    parabola(a, data["x"], data["t"], cmap, r"$t", r"=0.5")
    parabola(b, data["reconstructed"], data["u"], cmap, r"$u",
             r"\approx "+format(report["u_mid"], ".3f"))
    color_ax = box(fig, 108., 163., 177., 6.25)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
                       cax=color_ax, orientation="horizontal")
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    bar.set_ticks([0, .25, .5, .75, 1], labels=["0", "0.25", "0.5", "0.75", "1"])
    fig.text(98.5/W, 166.1/H, "Latent value", ha="right", va="center",
             fontsize=7.8, weight="bold", color=INK)

    c, d = [box(fig, pos, 26., width, 92.) for pos in (left, right)]
    transformation(c, report, data)
    densities(d, report, data)
    for ax in (c, d):
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    for ax in (a, b, c, d, color_ax):
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            tick.set_weight("bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts)
    for ax in (a, b, c, d, color_ax):
        labels.extend([ax.xaxis.label, ax.yaxis.label])
        labels.extend(ax.get_xticklabels()+ax.get_yticklabels())
        if ax.get_legend() is not None:
            labels.extend(ax.get_legend().get_texts())
    checked = []
    for item in labels:
        if not item.get_visible() or not item.get_text():
            continue
        rect = item.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        assert 0 < rect.x0 < rect.x1 < 1 and 0 < rect.y0 < rect.y1 < 1, (item.get_text(), rect)
        for prev, name in checked:
            assert not rect.overlaps(prev), (item.get_text(), name)
        checked.append((rect, item.get_text()))
    return fig


def write_tables(path, report, data):
    observations = np.column_stack((data["t"], data["u"], data["x"], data["reconstructed"]))
    np.savetxt(path / "observations.csv", observations, delimiter=",", fmt="%.17g",
               header="t,u,x,y,x_from_u,y_from_u", comments="")
    grid = data["grid"]
    values = np.column_stack((grid, np.ones_like(grid), data["density"],
                              unwarp(grid), grid <= report["u_mid"]))
    np.savetxt(path / "densities.csv", values, delimiter=",", fmt="%.17g",
               header="value,p_T,p_U,cdf_U,shaded", comments="")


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
    pdf = out / "statistical_consistency_identifiability.pdf"
    with plt.rc_context(STYLE):
        info, data = identifiability_example()
        verify(info, data)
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
    np.savez_compressed(out / "data/identifiability.npz", **data)
    (out / "data/identifiability.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
