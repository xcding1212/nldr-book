"""Figure 16.2. Two relaxation scales across a graph bottleneck."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
import numpy as np
from scipy.linalg import eigh, expm
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

NAVY, INK = "#15365C", "#233C50"
TEAL, ORANGE = "#007B7B", "#C65609"
GRID = "#DDE6EC"
W, H = 334, 287
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
         "pdf.fonttype":42, "axes.labelcolor":INK, "axes.labelweight":"bold",
         "axes.spines.right":False, "axes.spines.top":False,
         "axes.edgecolor":"#78909F", "axes.linewidth":.65,
         "xtick.color":INK, "ytick.color":INK, "axes.axisbelow":True}


def operator_data(weights, clock=1.0):
    w = np.asarray(weights, float)
    if (w.ndim != 2 or len(w) < 2 or w.shape[0] != w.shape[1]
            or not np.isfinite(w).all() or np.any(w < 0)
            or not np.allclose(w, w.T, rtol=1e-12, atol=1e-14)):
        raise ValueError("Use finite symmetric nonnegative weights on at least two states.")
    if not np.isfinite(clock) or clock <= 0:
        raise ValueError("Clock must be finite and positive.")
    degree = w.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("Zero degrees require a separate convention.")
    pi = degree / degree.sum()
    p = w / degree[:, None]
    symmetric = np.eye(len(w)) - w/np.sqrt(np.outer(degree, degree))
    values, vectors = eigh(symmetric)
    tolerance = 1e-13
    if np.min(values) < -tolerance or np.max(values) > 2+tolerance:
        raise ValueError("Unexpected normalized-Laplacian spectrum.")
    values[np.abs(values) < tolerance] = 0
    components = connected_components(csr_matrix(w > 0), directed=False, return_labels=False)
    return dict(w=w, degree=degree, pi=pi, p=p, symmetric=symmetric,
                values=values, vectors=vectors, clock=float(clock), components=int(components))


def checked_times(times):
    times = np.atleast_1d(np.asarray(times, float))
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("Use finite nonnegative times.")
    return times


def heat_profiles(op, initial, times):
    times = checked_times(times)
    f = np.asarray(initial, float)
    if f.shape != op["pi"].shape or not np.isfinite(f).all():
        raise ValueError("Use one finite function value per state.")
    sqrt_pi = np.sqrt(op["pi"])
    coefficients = op["vectors"].T @ (sqrt_pi*f)
    factors = np.exp(-np.outer(times, op["clock"]*op["values"]))
    return (factors*coefficients) @ op["vectors"].T / sqrt_pi


def heat_matrix(op, time):
    time = checked_times([time])[0]
    u = op["vectors"]
    symmetric = (u*np.exp(-time*op["clock"]*op["values"])) @ u.T
    return symmetric*np.sqrt(op["pi"])[None, :] / np.sqrt(op["pi"])[:, None]


def energy(op, profiles):
    f = np.atleast_2d(profiles)
    af = f - f @ op["p"].T
    return op["clock"]*np.sum(op["pi"]*f*af, axis=1)


def audit_heat(op, initial, time):
    h = heat_matrix(op, time)
    pi = op["pi"]
    density = np.asarray(initial, float)
    return dict(row_sum_error=float(np.max(abs(h.sum(axis=1)-1))),
                stationary_error=float(np.max(abs(pi @ h-pi))),
                minimum_entry=float(h.min()),
                mass_density_error=float(np.max(abs(h.T @ (pi*density)-pi*(h @ density)))),
                expm_error=float(np.max(abs(h-expm(-time*op["clock"]*(np.eye(len(pi))-op["p"]))))))


def bottleneck_weights(size, bridge):
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 3:
        raise ValueError("Use at least three states per group.")
    if not np.isfinite(bridge) or bridge <= 0:
        raise ValueError("Bridge weight must be finite and positive.")
    block = np.ones((size, size))-np.eye(size)
    w = np.zeros((2*size, 2*size))
    w[:size, :size] = block; w[size:, size:] = block
    w[0, size] = w[size, 0] = bridge
    return w


def group_variation(op, profiles, size):
    residual = profiles.copy()
    means = []
    for sl in (slice(0, size), slice(size, 2*size)):
        mean = profiles[:, sl] @ op["pi"][sl] / op["pi"][sl].sum()
        residual[:, sl] -= mean[:, None]
        means.append(mean)
    return np.sqrt(np.sum(residual**2*op["pi"], axis=1)), (means[0]-means[1])/2


def bottleneck_example():
    size = 20
    bridges = (1., .1, .01)
    times = np.r_[0, np.logspace(-2, 6, 241)]
    summaries, results, arrays = {}, {}, {}
    for bridge in bridges:
        op = operator_data(bottleneck_weights(size, bridge))
        density0 = np.r_[np.full(size, 2.), np.zeros(size)]
        density = heat_profiles(op, density0, times)
        left_mass = density[:, :size] @ op["pi"][:size]
        sign = np.r_[np.ones(size), -np.ones(size)]
        initial = sign*np.tile(1+.6*np.cos(2*np.pi*np.arange(size)/size), 2)
        initial -= initial @ op["pi"]
        profiles = heat_profiles(op, initial, times)
        within, contrast = group_variation(op, profiles, size)
        gap = float(op["values"][1])
        cut_bound = 4*bridge/op["degree"].sum()
        half_time = brentq(lambda t: float(heat_profiles(op, density0, [t])[0, :size]
                                         @ op["pi"][:size]-.75), 0, 1e6)
        summaries[str(bridge)] = dict(gap=gap, cut_bound=float(cut_bound),
                                     half_excess_mass_time=float(half_time),
                                     left_stationary_mass=float(op["pi"][:size].sum()),
                                     heat_audit=audit_heat(op, density0, 5.0))
        summaries[str(bridge)].update(relative_excess_pct=100*(cut_bound/gap-1),
                                       gap_times_half=gap*half_time)
        results[bridge] = (op, within, contrast, left_mass)
        prefix = f"bridge_{bridge:g}".replace(".", "p")
        arrays.update({prefix+"_weights": op["w"], prefix+"_profiles": profiles,
                       prefix+"_left_mass": left_mass, prefix+"_pi": op["pi"],
                       prefix+"_within": within, prefix+"_contrast": contrast})
    arrays["bottleneck_times"] = times
    report = dict(figure="16.2", table="16.1", group_size=size, clock=1.0, bridges=summaries)
    return (size, bridges, times, results, summaries), report, arrays


def verify(size, bridges, times, results, summaries):
    # On antisymmetric signals constant on each set of nonbridge vertices,
    # the generator reduces to a two-state block (bridge, other vertices).
    q = size-1
    for beta in bridges:
        rec = summaries[str(beta)]
        tr = 1 + beta/(q+beta) + 1/q
        det = 2*beta/(q*(q+beta))
        fast = .5*(tr+np.sqrt(tr*tr-4*det))
        slow = det/fast
        bound = 2*beta/(size*q+beta)
        weight = (bound-slow)/(fast-slow)
        def mass(t):
            return .5*(1+(1-weight)*np.exp(-slow*t)+weight*np.exp(-fast*t))
        np.testing.assert_allclose(rec["gap"], slow, rtol=1e-9)
        np.testing.assert_allclose(rec["cut_bound"], bound, rtol=1e-13)
        np.testing.assert_allclose(results[beta][3], mass(times), atol=1e-10, rtol=0)
        np.testing.assert_allclose(mass(rec["half_excess_mass_time"]), .75, atol=1e-10, rtol=0)
        print(f"beta={beta:g}, gap={slow:.10g}, bound={bound:.10g}, "
              f"half-time={rec['half_excess_mass_time']:.5f}, product={rec['gap_times_half']:.8f}, "
              f"excess={rec['relative_excess_pct']:.6f}%")


def text_at(fig, x, y, value, size=8.45, hue=NAVY, weight="bold"):
    fig.text(x/W, y/H, value, fontsize=size, color=hue, weight=weight,
             va="center", ha="center")


def schematic(fig, size):
    text_at(fig, 82, 278, "(a)  Graph bottleneck")
    ax = fig.add_axes([2/W, 158/H, 160/W, 108/H])
    ax.set(xlim=(0,160), ylim=(0,108), aspect="equal")
    ax.axis("off")
    phi = np.arange(size)*2*np.pi/size
    pairs = np.column_stack(np.triu_indices(size, 1))
    endpoints = []
    for center, sign, color, edge, label in (
            (33, 1, NAVY, "#C4D2E0", "L"), (127, -1, TEAL, "#ABD6D2", "R")):
        points = np.column_stack((center+sign*28.8*np.cos(phi), 65+28.8*np.sin(phi)))
        ax.add_collection(LineCollection(points[pairs], colors=edge, linewidths=.33))
        ax.scatter(*points[1:].T, color=color, s=28, zorder=3,
                   edgecolors="white", linewidths=.45)
        endpoints.append(points[0])
        ax.text(center, 20, rf"$B_{label}$", ha="center", va="center",
                color=color, fontsize=9.7)
        ax.text(center, 8, rf"$m={size}$", ha="center", va="center",
                color=INK, fontsize=7.55)
    ax.plot(*np.array(endpoints).T, lw=2.25, color=ORANGE, marker="o",
            mec="white", mew=.6, ms=6.9, zorder=4)
    ax.text(80,73,r"$\beta$", ha="center", va="center", color=ORANGE, fontsize=10.7)


def panel(fig, left, bottom, height, ylabel, xlabel):
    ax = fig.add_axes([left/W, bottom/H, (122 if left == 36 else 128)/W, height/H])
    ax.set_ylabel(ylabel, fontsize=7.55, labelpad=2.3)
    ax.set_xlabel(xlabel, fontsize=7.6, labelpad=2.85)
    ax.tick_params(labelsize=6.8, length=2.1, width=.64, pad=2)
    ax.grid(axis="y", color=GRID, lw=.42)
    return ax


def plot(size, bridges, times, results, summaries):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    schematic(fig, size)
    text_at(fig, 262, 278, r"(b)  Two time scales ($\beta=0.1$)")
    text_at(fig, 97, 134, "(c)  Probability mass transfer")
    text_at(fig, 262, 134, "(d)  Spectral bound accuracy")
    b = panel(fig,198,170,79,"Relative magnitude",r"Time $t$")
    c = panel(fig,36,27,84,r"Left-group mass $M_L(t)$",r"Time $t$")
    d = panel(fig,198,27,84,"Relative excess (%)",r"Bridge weight $\beta$")
    for ax in (b,c):
        ax.set_xscale("log")
        ax.set_xlim(.01,1.e6)
        ax.set_xticks([1.e-2,1,100,1.e4,1.e6],
                      [r"$\mathbf{10^{-2}}$","1",r"$\mathbf{10^2}$",r"$\mathbf{10^4}$",r"$\mathbf{10^6}$"])
        ax.minorticks_off()
    b.set_ylim(-.035,1.04)
    b.set_yticks([0,.25,.5,.75,1], ["0","0.25","0.50","0.75","1"])
    _, within, contrast, _ = results[.1]
    b.plot(times[1:],within[1:]/within[0], lw=1.56, color=NAVY, label="Within-group variation")
    b.plot(times[1:],contrast[1:]/contrast[0], lw=1.56, color=ORANGE,
           ls=(0,(4,1.45)), label="Between-group contrast")
    b.legend(frameon=False, loc="center", bbox_to_anchor=(.5,1.166),
             borderpad=0, labelspacing=.24, handlelength=2.45,
             fontsize=7.1, labelcolor=INK, handletextpad=.68)

    # The marked times are roots of the heat evolution, not rounded time-grid values.
    c.set_ylim(.46,1.035)
    c.set_yticks([.5,.6,.75,.9,1],["0.50","0.60","0.75","0.90","1"])
    c.axhline(.75, color="#607684", lw=.71, ls=(0,(3,2.25)), zorder=1)
    c.axhline(.5, color="#607684", lw=.74, ls=(0,(3,2.25)), zorder=4)
    keys = []
    colors = (NAVY, ORANGE, TEAL)
    markers = ("o","s","^")
    for beta, hue, mark in zip(bridges,colors,markers):
        mass = results[beta][3]
        half = summaries[str(beta)]["half_excess_mass_time"]
        c.plot(times[1:],mass[1:],color=hue,lw=1.32)
        c.scatter(half,.75,marker=mark,color=hue,s=24,edgecolors="white",linewidths=.65,zorder=5)
        keys.append(Line2D([],[],lw=1.25,color=hue,marker=mark,ms=4.1,
                           label=rf"$\beta={beta:g}$"))
    c.legend(handles=keys,ncol=3,frameon=False,loc="center",bbox_to_anchor=(.5,1.12),
             labelcolor=INK,fontsize=7.05,handlelength=1.26,handletextpad=.44,
             columnspacing=.96,borderpad=0)

    text_at(fig,262,121,r"Cut bound relative to the spectral gap",6.7,INK,"normal")
    d.set_xscale("log")
    d.set_yscale("log")
    d.set(xlim=(.0056,1.77),ylim=(.05,17))
    d.set_xticks([.01,.1,1],["0.01","0.1","1"])
    d.set_yticks([.1,1,10],["0.1","1","10"])
    d.minorticks_off()
    excess = [summaries[str(beta)]["relative_excess_pct"] for beta in bridges]
    d.plot(bridges,excess,ls=(0,(2,2)),lw=.95,color="#78909F")
    for beta,hue,mark,val in zip(bridges,colors,markers,excess):
        d.scatter(beta,val,color=hue,s=29,marker=mark,edgecolors="white",linewidths=.65,zorder=5)
        dx,dy,ha = (-6,-1,"right") if beta==1 else (6,-1,"left")
        d.annotate(f"{val:.3f}%", (beta,val), xytext=(dx,dy), textcoords="offset points",
                   ha=ha,va="center",fontsize=7.55,weight="bold",color=hue)
    for ax in (b,c,d):
        plt.setp(ax.get_xticklabels()+ax.get_yticklabels(), weight="bold")
    fig.canvas.draw()
    for txt in fig.findobj(matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text():
            continue
        box=txt.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < box.x0 < box.x1 < 1 and 0 < box.y0 < box.y1 < 1, (txt.get_text(),box)
    return fig


def write_table(path, info):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["beta", "spectral_gap", "cut_bound", "half_excess_time", "gap_times_half"])
        for beta, rec in info["bridges"].items():
            writer.writerow([f"{float(beta):g}", f"{rec['gap']:.4e}", f"{rec['cut_bound']:.4e}",
                             f"{rec['half_excess_mass_time']:.1f}", f"{rec['gap_times_half']:.4f}"])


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
    pdf = out / "graph_operator_bottleneck.pdf"
    with plt.rc_context(STYLE):
        chart, info, data = bottleneck_example()
        verify(*chart)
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
    np.savez_compressed(out / "data/bottleneck.npz", **data)
    (out / "data/bottleneck.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_table(out / "data/table_16_1.csv", info)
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
