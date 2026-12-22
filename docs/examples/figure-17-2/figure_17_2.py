"""Figure 17.2. One cylinder patch, two coordinate descriptions."""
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle
import numpy as np


def positive_scale(h):
    if not np.isscalar(h) or not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive patch scale.")
    return float(h)


def cylinder_coordinates(u, z, alpha=.25):
    u, z = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float))
    theta = u + alpha*u**3
    q = 1 + 3*alpha*u**2
    qp = 6*alpha*u
    return dict(u=u, z=z, theta=theta, q=q, qp=qp,
                points=np.stack((np.cos(theta), np.sin(theta), z), axis=-1))


def central_derivatives(values, hu, hz):
    """Fourth-order central differences; remove two boundary layers on both axes."""
    hu, hz = positive_scale(hu), positive_scale(hz)
    f = np.asarray(values, float)
    if f.ndim != 2 or min(f.shape) < 5 or not np.isfinite(f).all():
        raise ValueError("Use a finite rectangular function grid with at least five points per axis.")
    c1 = np.array([1., -8., 0., 8., -1.])/12
    c2 = np.array([-1., 16., -30., 16., -1.])/12
    nu, nz = f.shape[0]-4, f.shape[1]-4
    fu = sum(c1[a]*f[a:a+nu, 2:-2] for a in range(5))/hu
    fuu = sum(c2[a]*f[a:a+nu, 2:-2] for a in range(5))/hu**2
    fzz = sum(c2[b]*f[2:-2, b:b+nz] for b in range(5))/hz**2
    fuz = sum(c1[a]*c1[b]*f[a:a+nu, b:b+nz]
              for a in range(5) for b in range(5))/(hu*hz)
    return fu, fuu, fuz, fzz


def intrinsic_hessian(fu, fuu, fuz, fzz, q, qp):
    """Components in the orthonormal (theta,z) frame, not raw (u,z) components."""
    q = np.asarray(q, float)
    if not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError("The chart derivative must be finite and positive.")
    htt = (fuu-(qp/q)*fu)/q**2
    htz = fuz/q
    hzz = fzz
    norm = np.sqrt(htt**2+2*htz**2+hzz**2)
    return htt, htz, hzz, norm


def cylinder_example():
    u, z = np.linspace(-1., 1., 81), np.linspace(-.7, .7, 29)
    U, Z = np.meshgrid(u, z, indexing="ij")
    data = cylinder_coordinates(U, Z)
    theta, q, qp = (data[key] for key in ("theta", "q", "qp"))
    sl = np.s_[2:-2, 2:-2]
    fields = dict(angle=theta, angle_squared=theta**2, mixed=theta*Z, height_squared=Z**2)
    expected = dict(angle=(0., 0., 0.), angle_squared=(2., 0., 0.),
                    mixed=(0., 1., 0.), height_squared=(0., 0., 2.))
    components, raw = {}, {}
    errors, norm_errors = {}, {}
    for name, field in fields.items():
        derivatives = central_derivatives(field, u[1]-u[0], z[1]-z[0])
        h = intrinsic_hessian(*derivatives, q[sl], qp[sl])
        components[name] = np.stack(h)
        raw[name] = derivatives[1]/q[sl]**2
        target = expected[name]
        errors[name] = float(max(np.max(abs(h[j]-target[j])) for j in range(3)))
        norm_errors[name] = float(np.max(abs(h[3]-np.sqrt(target[0]**2+2*target[1]**2+target[2]**2))))
    natural_points = np.stack((np.cos(theta), np.sin(theta), Z), axis=-1)
    # Analytic transformation identity is independent of the finite differences.
    exact_first = dict(angle=q, angle_squared=2*theta*q, mixed=q*Z, height_squared=np.zeros_like(U))
    exact_second = dict(angle=qp, angle_squared=2*q*q+2*theta*qp,
                        mixed=qp*Z, height_squared=np.zeros_like(U))
    exact_error = max(float(np.max(abs((exact_second[name]-(qp/q)*exact_first[name])/q**2-expected[name][0])))
                      for name in fields)
    report = dict(grid_shape=list(U.shape), interior_shape=list(q[sl].shape), alpha=.25,
                  chart_derivative_min=float(q.min()), boundary_layers_removed=2,
                  identical_point_error=float(np.max(abs(data["points"]-natural_points))),
                  analytic_transformation_error=exact_error, numerical_component_errors=errors,
                  numerical_hessian_norm_errors=norm_errors,
                  uncorrected_angle_component_max=float(np.max(abs(raw["angle"]))),
                  uncorrected_quadratic_component_error=float(np.max(abs(raw["angle_squared"]-2))))
    arrays = dict(cylinder_u=u, cylinder_z=z, cylinder_points=data["points"], cylinder_theta=theta,
                  cylinder_q=q, cylinder_qp=qp)
    for name in fields:
        arrays[f"cylinder_{name}_hessian"] = components[name]
        arrays[f"cylinder_{name}_uncorrected"] = raw[name]
    return report, arrays


W, H = 334, 285
NAVY, INK = "#15365C", "#233C50"
ORANGE, RULE = "#C65609", "#D7E2E9"
POINTS = ["#563C82", "#2363A0", "#008379", "#CA8308", "#AE3C40"]
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "axes.labelcolor": INK, "axes.labelweight": "bold",
         "axes.spines.right": False, "axes.spines.top": False,
         "axes.edgecolor": "#78909F", "axes.linewidth": .65,
         "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True}


def verify(report, arrays):
    assert report["grid_shape"] == [81, 29] and report["interior_shape"] == [77, 25]
    assert report["identical_point_error"] == 0
    assert report["analytic_transformation_error"] < 1.e-14
    for name, err in report["numerical_component_errors"].items():
        assert err < (2.e-7 if name == "angle_squared" else 1.e-11)
    mid = arrays["cylinder_z"].size//2
    assert np.isclose(arrays["cylinder_z"][mid], 0.)
    q = arrays["cylinder_q"][2:-2, mid]
    qp = arrays["cylinder_qp"][2:-2, mid]
    angle = arrays["cylinder_theta"][2:-2, mid]
    for key, curve in [("angle", qp/q**2), ("angle_squared", 2+2*angle*qp/q**2)]:
        vals = arrays["cylinder_"+key+"_uncorrected"][:, mid-2]
        np.testing.assert_allclose(vals, curve, rtol=0, atol=2.e-7)
    print("Verified both angular curves and all four Hessian checks.")



def put(ax, x, y, label, size=8., color=INK, bold=False, ha="center"):
    return ax.text(x, y, label, color=color, fontsize=size,
                   weight="bold" if bold else "normal", ha=ha, va="center", zorder=8)


def point(ax, x, y, color):
    ax.add_patch(Circle((x, y), 3.65, facecolor=color, edgecolor="white",
                        linewidth=.75, zorder=7))


def cylinder(ax, sample):
    # Orthographic projection: x2 runs rightward, and the view is from above x1.
    elev = np.deg2rad(38.)
    scale = 61.
    def screen(xyz):
        x1, x2, z = np.moveaxis(xyz, -1, 0)
        return 72.5 + scale*x2, 240.5 + scale*(z*np.cos(elev)-x1*np.sin(elev))
    def surface(theta, z):
        t, z = np.broadcast_arrays(theta, z)
        return screen(np.stack((np.cos(t), np.sin(t), z), axis=-1))

    angle = np.linspace(-1.25, 1.25, 181)
    x, bottom = surface(angle, -.7)
    _, top = surface(angle, .7)
    shade = LinearSegmentedColormap.from_list("ceramic",
            ["#9FC4D0", "#D7E9ED", "#EAF3F4", "#BDDDE0", "#89B7C3"])
    colors = shade(np.linspace(0, 1, len(x)-1))
    strips = [[(x[j], bottom[j]), (x[j+1], bottom[j+1]), (x[j+1], top[j+1]),
               (x[j], top[j])] for j in range(len(x)-1)]
    ax.add_collection(PolyCollection(strips, facecolors=colors, edgecolors=colors,
                                    linewidths=.25, zorder=1))
    for a in np.linspace(-1.25, 1.25, 11):
        ax.plot(*surface(a, [-.7, .7]), color="#FFFFFF", lw=.48, zorder=2)
    for z in np.linspace(-.7, .7, 9):
        ax.plot(*surface(angle, z), color="#FFFFFF", lw=.48, zorder=2)
    for z in (-.7, .7):
        ax.plot(*surface(angle, z), color="#5F899B", lw=.68, zorder=3)
    for a in (-1.25, 1.25):
        ax.plot(*surface(a, [-.7, .7]), color="#5F899B", lw=.68, zorder=3)
    ax.plot(*surface(angle, 0.), color=NAVY, lw=1.3, zorder=4)
    px, py = screen(sample)
    for x, y, color in zip(px, py, POINTS):
        point(ax, x, y, color)
    ax.plot([px[-1], px[-1]+8], [py[-1]]*2, color=INK, lw=.65, zorder=3)
    put(ax, px[-1]+10, py[-1], r"$z=0$", 8.1, ha="left")


def charts(ax, u, theta):
    put(ax, 251.5, 251.5, r"$\theta=u+\frac{1}{4}u^3$", 11., NAVY)
    # The rulers have identical lengths per unit, not identical endpoint positions.
    center, unit = 254., 52.8
    xu, xt = center+unit*u, center+unit*theta
    yu, yt = 222., 182.
    for a, b in zip(xu, xt):
        ax.plot([a, b], [yu, yt], color="#92AABA", lw=.9, zorder=3)
    for y, label, xs, values, sign in ((yu, "u", xu, u, 1), (yt, r"\theta", xt, theta, -1)):
        ax.plot([xs[0], xs[-1]], [y, y], lw=.95, color=INK, zorder=4)
        put(ax, xs[0]-12, y, "$"+label+"$", 10.3, NAVY)
        for x, value, color in zip(xs, values, POINTS):
            label = f"{value:g}".replace("-", "\N{MINUS SIGN}")
            put(ax, x, y+11*sign, label, 7.1, INK, True)
            point(ax, x, y, color)


def draw(data):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    art = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(0, H), aspect="equal")
    art.set_axis_off()
    put(art, 80, 277, "(a)  Cylindrical patch", 9.4, NAVY, True)
    put(art, 251.5, 277, "(b)  Two coordinate systems", 9.4, NAVY, True)
    mid = len(data["cylinder_z"])//2
    pick = np.arange(0, 81, 20)
    u = data["cylinder_u"]
    theta = data["cylinder_theta"][pick, mid]
    cylinder(art, data["cylinder_points"][pick, mid])
    charts(art, u[pick], theta)
    for j, (key, title, left, ticks, limits) in enumerate([
            ("angle", r"(c)  $f=\theta$", 36., [-.6, -.3, 0, .3, .6], (-.715, .715)),
            ("angle_squared", r"(d)  $f=\theta^2$", 204., [2., 2.4, 2.8, 3.2], (1.8, 3.35))]):
        width = 122.
        put(art, left+width/2, 147., title, 9.6, NAVY, True)
        ax = fig.add_axes([left/W, 44/H, width/W, 91/H])
        xx = u[2:-2]
        raw = data["cylinder_"+key+"_uncorrected"][:, mid-2]
        corrected = data["cylinder_"+key+"_hessian"][0, :, mid-2]
        ax.set_xlim(-1, 1)
        ax.set_ylim(*limits)
        ax.set_xticks([-1, -.5, 0, .5, 1])
        ax.set_yticks(ticks)
        fmt = lambda v: f"{v:g}".replace("-", "\N{MINUS SIGN}")
        ax.set_xticklabels([fmt(v) for v in ax.get_xticks()], weight="bold")
        ax.set_yticklabels([fmt(v) for v in ticks], weight="bold")
        ax.grid(axis="y", color=RULE, lw=.48)
        ax.tick_params(length=2.3, width=.6, pad=2.1, labelsize=7.15)
        ax.set_xlabel(r"Chart coordinate $u$", fontsize=7.85, labelpad=2.8)
        ax.set_ylabel("Angular component", fontsize=7.85, labelpad=3.5)
        dashed, = ax.plot(xx, raw, color=ORANGE, lw=1.55, ls=(0, (4, 1.95)),
                          label=r"Uncorrected  $f_{uu}/q^2$")
        solid, = ax.plot(xx, corrected, color=NAVY, snap=False, lw=1.55, label=r"Intrinsic  $H_{\theta\theta}$")
    fig.legend(handles=[dashed, solid], ncol=2, loc="center", bbox_to_anchor=(.5, 9/H),
               frameon=False, borderpad=0, handlelength=2.75, columnspacing=2.9,
               handletextpad=.6, fontsize=8.1, labelcolor=INK)
    fig.canvas.draw()
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = t.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < box.x0 < box.x1 < 1 and 0 < box.y0 < box.y1 < 1, (t.get_text(), box)
        for prev, label in boxes:
            assert not box.overlaps(prev), (t.get_text(), label, box, prev)
        boxes.append((box, t.get_text()))
    return fig


def write_curves(path, data):
    mid = len(data["cylinder_z"]) // 2
    columns = [data["cylinder_u"][2:-2], data["cylinder_theta"][2:-2, mid]]
    for name in ("angle", "angle_squared"):
        columns.append(data[f"cylinder_{name}_uncorrected"][:, mid-2])
        columns.append(data[f"cylinder_{name}_hessian"][0, :, mid-2])
    labels = ("u,theta,theta_uncorrected,theta_intrinsic,"
              "theta_squared_uncorrected,theta_squared_intrinsic")
    np.savetxt(path, np.column_stack(columns), fmt="%.17g", delimiter=",",
               header=labels, comments="")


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
    pdf = out / "local_reconstruction_cylinder.pdf"
    with plt.rc_context(STYLE):
        info, data = cylinder_example()
        verify(info, data)
        fig = draw(data)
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
    np.savez_compressed(out / "data/cylinder.npz", **data)
    (out / "data/cylinder.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_curves(out / "data/angular_curves.csv", data)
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
