"""Figure 16.1. Heat flow on a cycle calibrated to the unit circle."""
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
from matplotlib.lines import Line2D
import numpy as np
from scipy.linalg import eigh, expm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

NAVY, INK = "#15365C", "#233C50"
TEAL, ORANGE = "#007B7B", "#C65609"
GRID = "#DDE6EC"
RED = "#B53F2D"
W, H = 334, 308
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


def cycle_weights(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 5:
        raise ValueError("Use an integer cycle size at least five.")
    w = np.zeros((n, n))
    i = np.arange(n)
    w[i, (i+1) % n] = 1
    w[(i+1) % n, i] = 1
    return w


def circle_example():
    n = 128
    theta = 2*np.pi*np.arange(n)/n
    spacing = 2*np.pi/n
    clock = 2/spacing**2
    op = operator_data(cycle_weights(n), clock)
    times = np.linspace(0, 1, 201)
    initial = np.cos(theta) + .4*np.cos(8*theta)
    profiles = heat_profiles(op, initial, times)
    rates = {k: 2*(1-np.cos(k*spacing))/spacing**2 for k in (1, 8)}
    exact_graph = (np.exp(-rates[1]*times[:, None])*np.cos(theta)
                   + .4*np.exp(-rates[8]*times[:, None])*np.cos(8*theta))
    continuum = (np.exp(-times[:, None])*np.cos(theta)
                  + .4*np.exp(-64*times[:, None])*np.cos(8*theta))
    # The initial signal has zero mean, which the heat evolution preserves.
    variance = np.sum(profiles**2*op["pi"], axis=1)
    energies = energy(op, profiles)
    variance_formula = .5*np.exp(-2*rates[1]*times)+.08*np.exp(-2*rates[8]*times)
    energy_formula = .5*rates[1]*np.exp(-2*rates[1]*times)+.08*rates[8]*np.exp(-2*rates[8]*times)
    relative_error = np.sqrt(np.sum((profiles-continuum)**2*op["pi"], axis=1)/variance[0])
    amplitudes = np.column_stack([2*profiles @ (op["pi"]*np.cos(k*theta)) for k in (1, 8)])
    report = dict(n=n, spacing=float(spacing), clock=float(clock),
                  rates={str(k): float(v) for k, v in rates.items()},
                  maximum_reference_error=float(relative_error.max()),
                  graph_formula_error=float(np.max(abs(profiles-exact_graph))),
                  variance_formula_error=float(np.max(abs(variance-variance_formula))),
                  energy_formula_error=float(np.max(abs(energies-energy_formula))),
                  mean_error=float(np.max(abs(profiles @ op["pi"]))),
                  heat_audit=audit_heat(op, np.ones(n)+.5*np.cos(theta), .05))
    j = np.flatnonzero(np.isclose(times, .05))[0]
    report.update(figure="16.1", time_count=len(times), peak_time=float(times[relative_error.argmax()]),
                  marked_time=float(times[j]), variance_remaining=float(variance[j]/variance[0]),
                  energy_remaining=float(energies[j]/energies[0]))
    arrays = dict(theta=theta, times=times, weights=op["w"], pi=op["pi"],
                  profiles=profiles, exact_graph=exact_graph, circle_reference=continuum,
                  amplitudes=amplitudes, variance=variance, energy=energies,
                  relative_error=relative_error)
    return arrays, report


def write_series(path, data):
    times = data["times"]
    var, energy = data["variance"], data["energy"]
    columns = np.column_stack((times, np.abs(data["amplitudes"]), np.exp(-times),
                               .4*np.exp(-64*times), 100*var/var[0], 100*energy/energy[0],
                               data["relative_error"]))
    header = ("time,graph_mode_1,graph_mode_8,circle_mode_1,circle_mode_8,"
              "variance_percent,energy_percent,relative_rms_error")
    np.savetxt(path, columns, delimiter=",", header=header, comments="", fmt="%.15g")


def panel(fig, left, bottom, title, xlabel, ylabel):
    width, height = 122, 96
    ax = fig.add_axes([left/W, bottom/H, width/W, height/H])
    fig.text((left + width/2)/W, (bottom+height+23)/H, title, color=NAVY,
             fontsize=8.55, weight="bold", ha="center", va="center")
    ax.set_xlabel(xlabel, fontsize=7.55, labelpad=2.2)
    ax.set_ylabel(ylabel, fontsize=7.55, labelpad=2.6)
    ax.tick_params(labelsize=6.65, pad=2, width=.64, length=2.25)
    ax.grid(axis="y", which="major", color=GRID, lw=.44)
    return ax


def legend(ax, keys, gap=1.15):
    ax.legend(handles=keys, ncol=len(keys), loc="center", bbox_to_anchor=(.5,1.104),
              handlelength=1.68, columnspacing=gap, handletextpad=.48,
              labelcolor=INK, fontsize=7.05, borderpad=0, frameon=False)


def plot(theta, times, profiles, amplitudes, variance, energies, relative_error):
    fig = plt.figure(figsize=(W/72,H/72), dpi=144, facecolor="white")
    a = panel(fig, 35, 180, "(a)  Signal smoothing", r"Angle $\theta$ (radians)", "Function value")
    b = panel(fig, 201, 180, "(b)  Spectral decay", r"Time $t$", "Absolute amplitude")
    c = panel(fig, 35, 27, "(c)  Energy dissipation", r"Time $t$", "Percentage remaining")
    d = panel(fig, 201, 27, "(d)  Discretization error", r"Time $t$", r"Relative RMS error ($10^{-3}$)")

    # Repeat vertex zero only to close the periodic plot.
    lines = []
    for t, hue, dash in ((0, NAVY, "-"), (.05, ORANGE, (0,(4,1.35))), (.8, TEAL, (0,(1.5,1.3)))):
        values = profiles[np.flatnonzero(np.isclose(times,t))[0]]
        line, = a.plot(np.r_[theta,2*np.pi], np.r_[values,values[0]], color=hue,
                       linestyle=dash, lw=1.28, label=rf"$t={t:g}$")
        lines.append(line)
    a.set(xlim=(0,2*np.pi), ylim=(-1.5,1.5), yticks=[-1.5,-1,-.5,0,.5,1,1.5])
    a.set_xticks(np.arange(5)*np.pi/2,
                 ["0",r"$\mathbf{\pi/2}$",r"$\mathbf{\pi}$",r"$\mathbf{3\pi/2}$",r"$\mathbf{2\pi}$"])
    legend(a, lines, .79)

    # Compare the continuum curves with graph amplitudes at every fourth time step.
    dense = np.linspace(0,.2,401)
    indices = np.flatnonzero(times <= .2)[::4]
    b.set_yscale("log")
    for j, (k, amplitude, hue) in enumerate(((1,1.,TEAL), (8,.4,ORANGE))):
        b.plot(dense, amplitude*np.exp(-k*k*dense), color=hue, lw=1.28)
        b.plot(times[indices], np.abs(amplitudes[indices,j]), ls="none", marker="o",
               ms=3.35, mec=hue, mfc="white", mew=.91, clip_on=False)
    b.set(xlim=(-.004,.204), ylim=(3.5e-7,2.8))
    b.set_xticks([0,.05,.10,.15,.20], ["0","0.05","0.10","0.15","0.20"])
    b.set_yticks([1,1e-2,1e-4,1e-6],
                 ["1", r"$\mathbf{10^{-2}}$", r"$\mathbf{10^{-4}}$", r"$\mathbf{10^{-6}}$"])
    b.minorticks_off()
    b.text(.145,.12, r"$k=1$", color=TEAL, fontsize=7.6, va="center")
    b.text(.133,.0026, r"$k=8$", color=ORANGE, fontsize=7.6, va="center")
    legend(b, [Line2D([],[],color=INK,lw=1.2,label="Circle"),
               Line2D([],[],color=INK,ls="none",marker="o",ms=3.8,mfc="white",label="Cycle graph")], 1.55)

    j = np.flatnonzero(np.isclose(times,.05))[0]
    c.set_yscale("log")
    c.set(xlim=(0,1), ylim=(.88,126))
    c.set_yticks([1,2,5,10,20,50,100], ["1","2","5","10","20","50","100"])
    c.minorticks_off()
    c.set_xticks([0,.25,.50,.75,1], ["0","0.25","0.50","0.75","1"])
    c.axvline(times[j], lw=.72, color="#72889B", ls=(0,(3,2.6)))
    c.text(.099,24,r"$t=0.05$",fontsize=7.35,va="center",color=INK)
    lines = []
    for values,hue,ls,name in ((variance,NAVY,"-","Variance"),
                                (energies,ORANGE,(0,(4,1.5)),"Dirichlet energy")):
        frac = 100*values/values[0]
        line, = c.plot(times,frac,ls=ls,lw=1.38,color=hue,label=name)
        lines.append(line)
        c.scatter(times[j],frac[j],s=23,color=hue,edgecolors="white",linewidths=.68,zorder=4)
        c.annotate(f"{frac[j]:.1f}%",(times[j],frac[j]),xytext=(10,3.5),textcoords="offset points",
                   color=hue,fontsize=7.6,weight="bold",va="center")
    legend(c,lines,1.3)

    scale = 1000*relative_error
    i = int(np.argmax(scale))
    use = times <= .1
    d.plot(times[use],scale[use],lw=1.44,color=RED)
    d.scatter(times[i],scale[i],s=23,color=RED,edgecolors="white",linewidths=.7,zorder=4)
    d.set(xlim=(0,.1),ylim=(-.035,1.95))
    d.set_yticks([0,.5,1,1.5],["0","0.5","1","1.5"])
    d.set_xticks(np.linspace(0,.1,6), ["0","0.02","0.04","0.06","0.08","0.10"])
    peak = rf"Peak: $ {scale[i]:.3f}\times 10^{{-3}}$ at $t={times[i]:.3f}$"
    d.text(.5,1.104,peak,transform=d.transAxes,color=RED,fontsize=7.2,ha="center",va="center")
    inset = d.inset_axes([.585,.592,.392,.345])
    inset.plot(times,scale,lw=.91,color=RED)
    inset.set(xlim=(0,1),ylim=(0,2),yticks=[0,2],xticks=[0,.5,1])
    inset.set_xticklabels(["0","0.5","1"])
    inset.tick_params(labelsize=5.8,length=1.65,pad=1.45,width=.53)
    inset.text(.62,.68,"Full range",color=INK,fontsize=6.05,weight="bold",
               transform=inset.transAxes,ha="center",va="center")
    for ax in (a,b,c,d,inset):
        plt.setp(ax.get_xticklabels()+ax.get_yticklabels(),weight="bold")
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
    pdf = out / "graph_operator_circle.pdf"
    with plt.rc_context(STYLE):
        data, info = circle_example()
        fig = plot(data["theta"], data["times"], data["profiles"], data["amplitudes"],
                   data["variance"], data["energy"], data["relative_error"])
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
    np.savez_compressed(out / "data/circle.npz", **data)
    (out / "data/circle.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_series(out / "data/heat_flow.csv", data)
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
