"""Figure 18.1: Circle discretization and the effect of a basis rotation."""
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
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular, svd


def align_basis(estimate, reference, weights=None):
    estimate, reference = np.asarray(estimate, float), np.asarray(reference, float)
    if estimate.shape != reference.shape or estimate.ndim != 2:
        raise ValueError("Bases must have equal matrix shapes.")
    weights = np.ones(len(estimate)) if weights is None else np.asarray(weights, float)
    if (weights.shape != (len(estimate),) or not np.isfinite(weights).all()
            or np.any(weights <= 0)):
        raise ValueError("Use positive finite quadrature weights.")
    cross = estimate.T @ (weights[:, None]*reference)
    left, values, right = svd(cross)
    q = left @ right
    error = float(np.sqrt(np.sum(weights[:, None]*(estimate @ q-reference)**2)))
    return q, values, error


def subspace_errors(reference, estimate, weights=None):
    weights = np.ones(len(reference)) if weights is None else np.asarray(weights, float)
    for basis in (reference, estimate):
        if not np.allclose(basis.T @ (weights[:, None]*basis), np.eye(basis.shape[1]), atol=2e-10):
            raise ValueError("Subspace bases must be orthonormal in the stated metric.")
    cross = reference.T @ (weights[:, None]*estimate)
    remainder = estimate-reference @ cross
    sine_f = float(np.sqrt(np.sum(weights[:, None]*remainder**2)))
    _, cosines, aligned = align_basis(estimate, reference, weights)
    if cosines.min() < -1e-12 or cosines.max() > 1+2e-10:
        raise ValueError("Invalid principal-angle cosines.")
    return dict(sine_f=sine_f, projector_f=np.sqrt(2)*sine_f,
                aligned_f=aligned, cosines=cosines)


def circle_fem(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 8:
        raise ValueError("Use an integer circle mesh size at least eight.")
    h = 2*np.pi/n
    adjacency = np.zeros((n, n))
    i = np.arange(n)
    adjacency[i, (i+1) % n] = 1
    adjacency[(i+1) % n, i] = 1
    stiffness = (2*np.eye(n)-adjacency)/(h*2*np.pi)
    mass = h*(4*np.eye(n)+adjacency)/(6*2*np.pi)
    return stiffness, mass, h


def circle_lift(nodal, quadrature_order=12):
    nodal = np.asarray(nodal, float)
    if nodal.ndim != 2 or len(nodal) < 8 or not np.isfinite(nodal).all():
        raise ValueError("Use a finite nodal function matrix on at least eight points.")
    n = len(nodal)
    h = 2*np.pi/n
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    t, w = (nodes+1)/2, weights/2
    theta = (h*(np.arange(n)[:, None]+t)).ravel()
    qw = np.broadcast_to(w[None, :]/n, (n, len(w))).ravel()
    lifted = ((1-t)[None, :, None]*nodal[:, None, :]
              +t[None, :, None]*np.roll(nodal, -1, axis=0)[:, None, :]).reshape(-1, nodal.shape[1])
    return theta, qw, lifted


def circle_run(n):
    stiffness, mass, h = circle_fem(n)
    values, vectors = eigh(stiffness, mass)
    nodal = vectors[:, 1:3]
    theta, weights, functions = circle_lift(nodal)
    reference = np.sqrt(2)*np.column_stack((np.cos(theta), np.sin(theta)))
    diagnostics = subspace_errors(reference, functions, weights)
    q, _, _ = align_basis(functions, reference, weights)
    chol = cholesky(mass, lower=True)
    residual = solve_triangular(chol, stiffness @ nodal-(mass @ nodal)*values[1:3], lower=True)
    solver_abs = float(np.linalg.norm(residual, "fro"))
    solver_relative = solver_abs/(max(1., abs(values).max())*np.sqrt(2))
    formula = 6*(1-np.cos(h))/(h*h*(2+np.cos(h)))
    report = dict(n=n, spacing=h, eigenvalues=values[1:3].tolist(),
                  eigenvalue_error=float(abs(values[1:3]-1).max()),
                  eigenvalue_formula_error=float(abs(values[1:3]-formula).max()),
                  projector_hs=diagnostics["projector_f"], aligned_l2_f=diagnostics["aligned_f"],
                  solver_absolute_f=solver_abs, solver_relative_f=float(solver_relative),
                  lifted_orthogonality_error=float(abs(functions.T @ (weights[:, None]*functions)-np.eye(2)).max()))
    arrays = dict(theta=theta, weights=weights, reference=reference,
                  functions=functions, aligned=functions @ q, nodal_aligned=nodal @ q,
                  stiffness=stiffness, mass=mass)
    return report, arrays


def circle_example():
    sizes = [12, 24, 48, 96, 192]
    runs, arrays = [], {}
    selected = None
    for n in sizes:
        report, data = circle_run(n)
        runs.append(report)
        for key, value in data.items():
            arrays[f"circle_{n}_{key}"] = value
        if n == 24:
            selected = data
    rotations = np.linspace(0., np.pi/2, 81)
    unaligned, aligned = [], []
    for angle in rotations:
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        rotated = selected["aligned"] @ rotation
        unaligned.append(np.sqrt(np.sum(selected["weights"][:, None]*(rotated-selected["reference"])**2)))
        aligned.append(align_basis(rotated, selected["reference"], selected["weights"])[2])
    arrays.update(circle_rotations=rotations, circle_unaligned_errors=np.asarray(unaligned),
                  circle_aligned_errors=np.asarray(aligned))
    report = dict(runs=runs, quadrature_points_per_cell=12, measure="dtheta/(2*pi)",
                  basis_rotation_mesh=24, maximum_solver_relative_f=max(r["solver_relative_f"] for r in runs),
                  rotation_aligned_error_spread=float(np.ptp(aligned)),
                  unaligned_error_at_90=float(unaligned[-1]))
    return report, arrays


W, H = 334, 311
NAVY, INK = "#15365C", "#233C50"
ORANGE, MUTED = "#C65509", "#516D80"
RULE = "#D5E0E7"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "axes.labelcolor": INK, "axes.labelweight": "bold",
         "axes.spines.right": False, "axes.spines.top": False,
         "axes.edgecolor": "#78909F", "axes.linewidth": .65,
         "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True}


def verify(report, arrays):
    runs = report["runs"]
    assert [r["n"] for r in runs] == [12, 24, 48, 96, 192]
    assert max(r["eigenvalue_formula_error"] for r in runs) < 1.e-11
    assert report["maximum_solver_relative_f"] < 1.e-14
    for key in ["eigenvalue_error", "projector_hs"]:
        errors = np.array([r[key] for r in runs])
        order = np.log2(errors[:-1]/errors[1:])
        print(key, errors, "observed orders", order)
        np.testing.assert_allclose(order, 2., rtol=0, atol=.06)
    raw, aligned = arrays["circle_unaligned_errors"], arrays["circle_aligned_errors"]
    angle = arrays["circle_rotations"]
    # Initial alignment makes the weighted cross-Gram matrix symmetric.
    np.testing.assert_allclose(raw**2, 4-(4-aligned[0]**2)*np.cos(angle), atol=2.e-13, rtol=0)
    np.testing.assert_allclose(aligned, runs[1]["aligned_l2_f"], atol=1.e-13, rtol=0)
    print("Verified all mesh sizes and rotations. Aligned error:", aligned[0],
          "raw at 90 degrees:", raw[-1])


def label(ax, x, y, s, size=8., ink=INK, bold=False, ha="center"):
    return ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=ink,
                   weight="bold" if bold else "normal", zorder=8)


def unit(degrees):
    t = np.deg2rad(degrees)
    return np.array([np.cos(t), np.sin(t)])


def arrow(ax, p, q, ink, width=1.6, head=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head,
                                lw=width, color=ink, shrinkA=0, shrinkB=0, zorder=4))


def mesh(ax, n):
    origin = np.array([71., 236.])
    radius = 45.5
    step = 360/n
    nodes = (origin[:, None]+radius*unit(step*np.arange(n))).T
    # h is measured along the arc, not along a chord.
    ax.add_patch(Circle(origin, radius, facecolor="#F5F9FC", edgecolor=NAVY, lw=1.28))
    theta = np.linspace(step, 2*step, 65)
    arc = (origin[:, None]+radius*unit(theta)).T
    ax.add_patch(Polygon(np.vstack([origin, arc]), fc="#FCE6D4", ec="none"))
    for idx in (1, 2):
        ax.plot(*np.array([origin, nodes[idx]]).T, color=ORANGE, lw=.83, ls=(0, (3, 2)))
    ax.plot(*arc.T, lw=2.45, color=ORANGE, zorder=3)
    for j, p in enumerate(nodes):
        ax.add_patch(Circle(p, 3.05, facecolor=ORANGE if j in [1,2] else NAVY,
                            edgecolor="white", lw=.68, zorder=5))
    ax.plot(*np.array([origin, nodes[6]]).T, color=MUTED, lw=.86)
    ax.add_patch(Circle(origin, 1.65, fc=NAVY, ec="white", lw=.3, zorder=6))
    label(ax, 48.25, 242, r"$1$", 8.5, MUTED)
    label(ax, *(origin+(radius+8.5)*unit(step*1.5)), r"$h$", 10.7, ORANGE)
    label(ax, 72, 172, rf"$N={n},\quad h=2\pi/N$", 9.25, NAVY)


def bases(ax, alpha):
    o = np.array([60., 49.])
    r = 62.
    # A front view of the two-dimensional space preserves the right angles.
    for a, hue, names in [(0, NAVY, (r"$\phi_1$", r"$\phi_2$")),
                          (alpha, ORANGE, (r"$\widetilde{\phi}_1$", r"$\widetilde{\phi}_2$"))]:
        v, w = unit(a), unit(a+90)
        for direction, name in zip([v,w], names):
            arrow(ax, o, o+r*direction, hue, 1.7, 9.6)
            label(ax, *(o+(r+9.5)*direction), name, 10.2, hue)
    for a in (0, 90):
        ts = np.linspace(a, a+alpha, 72)
        curve = o[:, None]+28.*unit(ts)
        ax.plot(*curve, color=MUTED, lw=.8)
        arrow(ax, curve[:, -8], curve[:, -1], MUTED, .8, 5.2)
        label(ax, *(o+37.*unit(a+alpha/2)), r"$\alpha$", 9.3, MUTED)
    ax.add_patch(Circle(o, 2.18, fc=INK, ec="white", lw=.55, zorder=7))
    label(ax, 71., 24., r"$\widetilde{\Phi}=\Phi Q_\alpha$", 9.3, NAVY)
    label(ax, 71., 8.5, r"$\widetilde{\Phi}\widetilde{\Phi}^{*}=\Phi\Phi^{*}$", 9.3, NAVY)


def plot_box(fig, bottom, xlabel, ylabel):
    ax = fig.add_axes([194/W, bottom/H, 132/W, 94/H])
    ax.set_yscale("log")
    ax.tick_params(which="major", length=2.15, width=.65, pad=2.2, labelsize=7.1)
    ax.set_xlabel(xlabel, fontsize=7.95, labelpad=3.)
    ax.set_ylabel(ylabel, fontsize=7.95, labelpad=2.8)
    ax.grid(axis="y", lw=.48, color=RULE)
    return ax


def finish(ax, ticks, ylabels, levels):
    ax.minorticks_off()
    ax.set_xticks(ticks, [str(n) for n in ticks], weight="bold")
    ax.set_yticks(levels, ylabels, weight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.026), frameon=False,
              borderaxespad=0, borderpad=0, handlelength=2.5, handletextpad=.64,
              fontsize=7.25, labelcolor=INK, labelspacing=.26)


def draw(report, arrays):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    art = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(0, H), aspect="equal")
    art.set_axis_off()
    for x, y, caption in [(72, 303, "(a)  Periodic circle mesh"),
                          (248, 303, "(b)  Spectral approximation"),
                          (72, 145, "(c)  Basis rotation"),
                          (248, 145, r"(d)  Alignment at $N=24$")]:
        label(art, x, y, caption, 9.2, NAVY, True)
    mesh(art, report["runs"][0]["n"])
    bases(art, np.rad2deg(arrays["circle_rotations"][32]))

    runs = report["runs"]
    sizes = [row["n"] for row in runs]
    b = plot_box(fig, 180., r"Mesh nodes $N$", "Absolute error")
    b.set_xscale("log", base=2)
    b.set_xlim(10.4, 222.)
    b.set_ylim(5.e-5, .038)
    b.plot(sizes, [row["eigenvalue_error"] for row in runs], color=NAVY, lw=1.16,
           marker="o", ms=6.15, mec=NAVY, mfc="white", mew=1.08, label="Eigenvalue error")
    b.plot(sizes, [row["projector_hs"] for row in runs], color=ORANGE, lw=1.05,
           ls=(0,(3.2,2)), marker="s", ms=3.25, mec="white", mew=.42,
           label="Lifted projector error")
    # The slope triangle doubles N and divides the plotted error by four.
    xx, yy = 70., .0108
    b.plot([xx, 2*xx, 2*xx, xx], [yy, yy, yy/4, yy], color=MUTED, lw=.83)
    label(b, xx*np.sqrt(2), yy*1.57, r"Slope $-2$", 7.35, MUTED, True)
    finish(b, sizes, [r"$\mathbf{10^{-2}}$", r"$\mathbf{10^{-3}}$",
                      r"$\mathbf{10^{-4}}$"], [1.e-2, 1.e-3, 1.e-4])

    d = plot_box(fig, 25., r"Rotation $\alpha$ (degrees)", r"Basis error in $L^2$")
    d.set_xlim(-2, 92)
    d.set_ylim(.00195, 3.6)
    angles = np.rad2deg(arrays["circle_rotations"])
    raw = arrays["circle_unaligned_errors"]
    aligned = arrays["circle_aligned_errors"]
    d.plot(angles, raw, lw=1.55, color=ORANGE, label="Before alignment")
    d.plot(angles, aligned, lw=1.55, color=NAVY, snap=False, label="After alignment")
    label(d, 45, aligned[0]*1.55, f"{aligned[0]:.5f}", 7.5, NAVY, True)
    finish(d, [0, 30, 60, 90], ["1", r"$\mathbf{10^{-1}}$",
                                r"$\mathbf{10^{-2}}$"], [1., .1, .01])
    fig.canvas.draw()
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = t.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < box.x0 < box.x1 < 1 and 0 < box.y0 < box.y1 < 1, (t.get_text(), box)
        for prev, name in boxes:
            assert not box.overlaps(prev), (t.get_text(), name)
        boxes.append((box, t.get_text()))
    return fig


def write_tables(path, report, arrays):
    mesh = [[r["n"], r["spacing"], r["eigenvalue_error"], r["projector_hs"],
             r["aligned_l2_f"]] for r in report["runs"]]
    np.savetxt(path/"mesh_errors.csv", mesh, fmt=["%d"]+["%.17g"]*4, delimiter=",",
               header="N,h,eigenvalue_error,projector_hs,aligned_l2", comments="")
    rotation = np.column_stack((np.rad2deg(arrays["circle_rotations"]),
                                arrays["circle_unaligned_errors"], arrays["circle_aligned_errors"]))
    np.savetxt(path/"basis_rotation.csv", rotation, fmt="%.17g", delimiter=",",
               header="angle_degrees,raw_l2,aligned_l2", comments="")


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
    pdf = out / "spectral_approximation_circle.pdf"
    with plt.rc_context(STYLE):
        info, data = circle_example()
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
    np.savez_compressed(out / "data/circle.npz", **data)
    (out / "data/circle.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
