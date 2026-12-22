"""Figure 17.1. Reproduction on a nine-point flat patch."""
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
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.linalg import qr


def positive_scale(h):
    if not np.isscalar(h) or not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive patch scale.")
    return float(h)


def patch_operators(points):
    """Affine residual and quadratic contrasts in physical coordinates.

    Full-rank quadratic designs are required. Orthonormal contrast energies
    are invariant to invertible changes of quadratic basis modulo affine terms;
    their scores are not raw derivatives.
    """
    x = np.asarray(points, float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 6 or not np.isfinite(x).all():
        raise ValueError("Use at least six finite two-dimensional patch locations.")
    m = len(x)
    affine = np.column_stack((np.ones(m), x))
    quadratic = np.column_stack((x[:, 0]**2, x[:, 0]*x[:, 1], x[:, 1]**2))
    design = np.column_stack((affine, quadratic))
    if np.linalg.matrix_rank(design, tol=1e-12) != 6:
        raise ValueError("Quadratic patch design is rank deficient.")
    q, _ = qr(affine, mode="economic")
    residual = np.eye(m) - q @ q.T
    hq, triangular = qr(residual @ quadratic, mode="economic")
    return dict(points=x, affine=affine, quadratic=quadratic, design=design,
                projector=residual, contrasts=hq.T, triangular=triangular)


def flat_patch(h):
    h = positive_scale(h)
    u, v = np.meshgrid([-h, 0., h], [-h, 0., h], indexing="ij")
    points = np.column_stack((u.ravel(), v.ravel()))
    op = patch_operators(points)
    center = 4
    neighbors = np.array([1, 3, 5, 7])
    r = np.zeros(9)
    r[center] = 1
    r[neighbors] = -.25
    op.update(h=h, reconstruction=r, center=center, neighbors=neighbors)
    return op


def flat_functions(points):
    u, v = np.asarray(points).T
    return np.column_stack((np.ones(len(u)), u, v, u*u, u*v, u*u-v*v, u*u*v))


def response_matrix(op):
    values = flat_functions(op["points"])
    return np.vstack((abs(op["reconstruction"] @ values),
                      np.linalg.norm(op["projector"] @ values, axis=0)/3,
                      np.linalg.norm(op["contrasts"] @ values, axis=0)/3))


def physical_hessian(op, values):
    coefficients, *_ = np.linalg.lstsq(op["design"], values, rcond=None)
    return np.array([[2*coefficients[3], coefficients[4]],
                     [coefficients[4], 2*coefficients[5]]])


def check_scores(op, scores):
    expected = np.zeros((3, 7))
    expected[:, 3] = [.5, np.sqrt(2)/3, np.sqrt(2)/3]
    expected[1:, 4:6] = 2/3
    expected[1, 6] = 2/np.sqrt(27)
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-13)
    assert np.count_nonzero(scores > 1.e-11) == 8
    assert np.allclose(op["points"][op["center"]], 0.)
    assert np.allclose(op["reconstruction"][op["neighbors"]], -.25)
    print("Verified the 21 entries:", np.round(scores, 3), sep="\n")


W, H = 334, 270
NAVY = "#15365C"
INK = "#253C50"
TEAL = "#007A7B"
MUTED = "#516777"
CORNER = "#94A6B5"
RULE = "#C3D0D8"
ACTIVE = "#CDEAE7"
STYLE = {"font.family": "DejaVu Sans", "pdf.fonttype": 42,
         "mathtext.fontset": "dejavusans", "savefig.facecolor": "white"}


def draw(op, values):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(0, H), aspect="equal")
    ax.set_axis_off()

    def text(x, y, s, size=8, color=INK, weight="normal", ha="center"):
        return ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
                       fontweight=weight, zorder=6)

    def line(x, y, xx, yy, color=RULE, lw=.55, **kw):
        ax.plot([x, xx], [y, yy], color=color, lw=lw, solid_capstyle="butt", **kw)

    def dot(x, y, role):
        radius, color = [(4.9, NAVY), (4.05, TEAL), (3.45, CORNER)][role]
        ax.add_patch(Circle((x, y), radius, facecolor=color,
                            edgecolor="white", lw=.72, zorder=5))

    text(2, 262, "(a)  Nine-point patch", 9.6, NAVY, "bold", "left")
    x0, y0, step = 76, 191, 44
    left, right, top, bottom = x0-step, x0+step, y0+step, y0-step
    for y in (bottom, top):
        line(left, y, right, y, "#B4C4CD", .7, ls=(0,(2.5,2.0)))
    for x in (left, right):
        line(x, bottom, x, top, "#B4C4CD", .7, ls=(0,(2.5,2.0)))

    for x, y, label, dx, dy in [(right, y0, "u", 17, 0), (x0, top, "v", 0, 12)]:
        ax.annotate("", xy=(x+dx, y+dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=.65,
                                    mutation_scale=6.2, shrinkA=0, shrinkB=0))
        text(x+dx+(6 if dx else 7), y+dy+(0 if dx else -1), "$"+label+"$", 9.6)

    for i, (u, v) in enumerate(op["points"]):
        x, y = x0+u*step, y0+v*step
        if i == op["center"]:
            dot(x, y, 0)
        elif i in op["neighbors"]:
            line(x0, y0, x, y, TEAL, 1.45)
            weight = -op["reconstruction"][i]
            text(x0+u*step/2+10*abs(v), y0+v*step/2+8.0*abs(u),
                 rf"$1/{round(1/weight)}$", 8.15, TEAL)
            dot(x, y, 1)
        else:
            dot(x, y, 2)

    for i, tick in zip((-1, 0, 1), (r"$-h$", r"$0$", r"$h$")):
        text(x0+step*i, bottom-12, tick, 8.2, MUTED)
        text(left-15, y0+step*i, tick, 8.2, MUTED)

    for j, (name, note) in enumerate([
            ("Center", r"Value to reconstruct: $f(0,0)$"),
            ("Axial neighbors", r"Each has weight $1/4$."),
            ("Corner points", "Used by LTSA and Hessian LLE,\nnot by the center reconstruction.")]):
        y = 230-34*j
        dot(165, y, j)
        text(176, y, name, 8.6, NAVY, "bold", "left")
        text(176, y-(16 if j==2 else 12), note, 7.95, INK, ha="left")

    text(2, 111, r"(b)  Local residuals at $h=1$", 9.6, NAVY, "bold", "left")
    # Column widths reserve extra space for the longer quadratic label.
    bounds = np.array([84, 112, 140, 168, 206, 244, 292, 332])
    centers = (bounds[1:]+bounds[:-1])/2
    for start, stop, label in [(0, 3, "Affine"), (3, 6, "Quadratic"), (6, 7, "Cubic")]:
        a, b = bounds[start], bounds[stop]
        text((a+b)/2, 93, label, 7.95, NAVY, "bold")
        line(a+2, 86, b-2, 86, "#839BAC", .65)
    text(3, 76, "Residual", 8.1, INK, "bold", "left")
    for x, name in zip(centers, [r"$1$", r"$u$", r"$v$", r"$u^2$",
                                 r"$uv$", r"$u^2-v^2$", r"$u^2v$"]):
        text(x, 76, name, 9.0, INK)
    line(2, 66, 332, 66, NAVY, .75)
    for row, name in enumerate(["Reconstruction", "LTSA RMS", "HLLE RMS"]):
        y = 56-20*row
        text(3, y, name, 8.0, INK, "bold", "left")
        for j, value in enumerate(values[row]):
            x = centers[j]
            if value > 1.e-11:
                ax.add_patch(Rectangle((bounds[j]+.45, y-9.5), bounds[j+1]-bounds[j]-.9, 19,
                                       facecolor=ACTIVE, edgecolor="none"))
                text(x, y, f"{value:.3f}", 8.3, "#005D5D", "bold")
            else:
                text(x, y, "0", 8.25, MUTED)
        line(2, y-10, 332, y-10, RULE if row < 2 else NAVY, .45 if row < 2 else .75)
    cells = [p for p in ax.patches if isinstance(p, Rectangle)]
    assert len(cells) == 8
    for row, scores in enumerate(values):
        for j, score in enumerate(scores):
            covered = sum(p.get_bbox().contains(centers[j], 56-20*row) for p in cells)
            assert covered == int(score > 1.e-11)
    fig.canvas.draw()
    boxes = []
    for t in ax.texts:
        if not t.get_text():
            continue
        box = t.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < box.x0 < box.x1 < 1 and 0 < box.y0 < box.y1 < 1, t.get_text()
        for prev, label in boxes:
            assert not box.overlaps(prev), (t.get_text(), label)
        boxes.append((box, t.get_text()))
    return fig


FUNCTIONS = ("1", "u", "v", "u^2", "uv", "u^2-v^2", "u^2v")
METHODS = ("Reconstruction", "LTSA RMS", "HLLE RMS")


def flat_example():
    op = flat_patch(1.)
    responses = response_matrix(op)
    scales = np.geomspace(.04, 1., 31)
    scores, hessians = [], []
    for h in scales:
        patch = flat_patch(h)
        scores.append(response_matrix(patch)[:, 3])
        hessians.append(physical_hessian(patch, patch["points"][:, 0]**2))
    scores, hessians = np.asarray(scores), np.asarray(hessians)
    one_sided = np.array([1., 2.])
    signed, convex = np.array([2., -1.]), np.array([.5, .5])
    check_scores(op, responses)
    np.testing.assert_allclose(scores/scales[:, None]**2, np.broadcast_to(responses[:, 3], scores.shape),
                               rtol=0, atol=1.e-12)
    np.testing.assert_allclose(hessians, np.broadcast_to(np.diag([2., 0.]), hessians.shape),
                               rtol=0, atol=1.e-12)
    report = dict(figure="17.1", h=1.0, display_threshold=1.e-11,
                  functions=FUNCTIONS, methods=METHODS, scales_tested=len(scales),
                  points=9, patch_design_rank=int(np.linalg.matrix_rank(op["design"])),
                  responses=responses.tolist(),
                  constant_affine_max_residual=float(responses[:, :3].max()),
                  quadratic_scaling_error=float(abs(scores/scales[:, None]**2-responses[:, 3]).max()),
                  calibrated_hessian_error=float(abs(hessians-np.diag([2., 0.])).max()),
                  reconstruction_harmonic_residual=float(responses[0, 5]),
                  ltsa_harmonic_rms=float(responses[1, 5]),
                  hlle_cubic_rms=float(responses[2, 6]),
                  ltsa_cubic_rms=float(responses[1, 6]),
                  one_sided_signed_first_moment=float(signed @ one_sided),
                  one_sided_convex_first_moment=float(convex @ one_sided),
                  one_sided_signed_l1=float(abs(signed).sum()))
    arrays = dict(flat_points=op["points"], flat_responses=responses, flat_scales=scales,
                  flat_scores=scores, flat_hessians=hessians,
                  flat_reconstruction=op["reconstruction"], flat_projector=op["projector"],
                  flat_contrasts=op["contrasts"])
    return op, report, arrays


def write_scores(path, info):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["residual", *info["functions"]])
        for label, row in zip(info["methods"], info["responses"]):
            writer.writerow([label, *(f"{x:.15g}" if x > info["display_threshold"] else "0"
                                      for x in row)])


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
    pdf = out / "local_reconstruction_flat.pdf"
    with plt.rc_context(STYLE):
        op, info, data = flat_example()
        fig = draw(op, data["flat_responses"])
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
    np.savez_compressed(out / "data/flat_patch.npz", **data)
    (out / "data/flat_patch.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_scores(out / "data/residuals.csv", info)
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
