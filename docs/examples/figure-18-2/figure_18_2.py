"""Figure 18.2. Fixed perturbation and changing external gap."""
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
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
from scipy.linalg import eigh, svd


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


def cluster_bound(epsilon, gap, k):
    if (epsilon < 0 or gap <= 0 or not np.isfinite([epsilon, gap]).all()
            or isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1):
        raise ValueError("Use nonnegative error, positive gap, and positive cluster rank.")
    if epsilon >= gap/2:
        return None
    return float(np.sqrt(2*k)*epsilon/(gap-epsilon))


def three_group_graph(b, m=12):
    if not np.isfinite(b) or not 0 < b < 1 or not isinstance(m, int) or m < 3:
        raise ValueError("Use 0 < between-group weight < 1 and integer group size >= 3.")
    n = 3*m
    groups = np.repeat(np.arange(3), m)
    w = np.where(groups[:, None] == groups[None, :], 1., b)
    np.fill_diagonal(w, 0)
    a = (np.diag(w.sum(axis=1))-w)/m
    group_basis = np.eye(3)[groups]/np.sqrt(m)
    contrasts = np.column_stack((np.array([1., -1., 0.])/np.sqrt(2),
                                 np.array([1., 1., -2.])/np.sqrt(6)))
    return dict(w=w, a=a, groups=groups, reference=group_basis @ contrasts, m=m)


def edge_perturbation(m=12, strength=.05):
    if not isinstance(m, int) or m < 3 or not np.isfinite(strength) or not 0 < strength < 1:
        raise ValueError("Use integer group size >= 3 and 0 < strength < 1.")
    n = 3*m
    dw = np.zeros((n, n))
    dw[0, m] = dw[m, 0] = strength
    dw[0, 1] = dw[1, 0] = -strength
    e = (np.diag(dw.sum(axis=1))-dw)/m
    return dw, e


def graph_run(b, m=12, strength=.05):
    data = three_group_graph(b, m)
    dw, e = edge_perturbation(m, strength)
    if np.min(data["w"]+dw) < -1e-14:
        raise ValueError("The perturbation would make an affinity negative.")
    a, reference = data["a"], data["reference"]
    ahat = a+e
    values, vectors = eigh(ahat)
    estimate = vectors[:, 1:3]
    if abs(values[0]) > 1e-12 or values[1] <= 0:
        raise ValueError("Expected a connected graph with one known constant mode.")
    diag = subspace_errors(reference, estimate)
    q, _, aligned = align_basis(estimate, reference)
    epsilon = float(np.linalg.norm(e, 2))
    gap = 1-b  # Both operators are compared on the known constant's orthogonal complement.
    bound = cluster_bound(epsilon, gap, 2)
    reference_values = np.r_[0., 3*b, 3*b, np.repeat(1+2*b, 3*m-3)]
    residual = a @ estimate-estimate*values[1:3]
    residual_gap = float(np.min(abs(1+2*b-values[1:3])))
    n = 3*m
    y, yhat = np.sqrt(n)*reference, np.sqrt(n)*estimate @ q
    row_errors = np.linalg.norm(yhat-y, axis=1)
    report = dict(b=float(b), external_gap=gap, epsilon=epsilon, ratio=epsilon/gap,
                  projector_f=diag["projector_f"], aligned_basis_f=aligned,
                  projector_bound=bound, bound_certified=bound is not None,
                  eigenvalue_error=float(abs(values-reference_values).max()),
                  approximate_cluster=values[1:3].tolist(),
                  solver_residual_f=float(np.linalg.norm(ahat @ estimate-estimate*values[1:3], "fro")),
                  reference_residual_f=float(np.linalg.norm(residual, "fro")),
                  residual_gap=residual_gap,
                  residual_projector_bound=float(np.sqrt(2)*np.linalg.norm(residual, "fro")/residual_gap),
                  coordinate_rmse=float(np.linalg.norm(yhat-y, "fro")/np.sqrt(n)),
                  maximum_row_error=float(row_errors.max()))
    return report, dict(a=a, ahat=ahat, perturbation=e, groups=data["groups"],
                        reference=reference, estimate=estimate, aligned_coordinates=yhat,
                        reference_coordinates=y, row_errors=row_errors)


def graph_example():
    bs = np.unique(np.r_[1-np.geomspace(.95, .0001, 70), .2, .98, .9999])
    runs, arrays = [], {}
    for i, b in enumerate(bs):
        report, data = graph_run(float(b))
        runs.append(report)
        for key, value in data.items():
            arrays[f"graph_{i}_{key}"] = value
    examples = [graph_run(b) for b in (.2, .9999)]
    certified = np.array([r["bound_certified"] for r in runs])
    epsilons = np.array([r["epsilon"] for r in runs])
    report = dict(group_size=12, total_vertices=36, strength=.05, runs=runs,
                  epsilon=float(epsilons[0]), epsilon_spread=float(np.ptp(epsilons)),
                  analytical_epsilon=float(np.sqrt(3)*.05/12),
                  plotted_examples=[entry[0] for entry in examples],
                  certified_runs=int(certified.sum()),
                  certified_bound_max_excess=float(max(r["projector_f"]-r["projector_bound"]
                                                    for r in runs if r["bound_certified"])))
    return report, arrays


W, H = 334, 299
NAVY, INK = "#15365C", "#233C50"
BLUE, GOLD, TEAL = "#3266A6", "#CC800A", "#008280"
COLORS = [BLUE, GOLD, TEAL]
ORANGE, MUTED = "#C65509", "#506979"
RULE = "#DAE4EA"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "axes.labelcolor": INK, "axes.labelweight": "bold",
         "axes.spines.right": False, "axes.spines.top": False,
         "axes.edgecolor": "#78909F", "axes.linewidth": .65,
         "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True}


def example_data(report, arrays, j):
    r = report["plotted_examples"][j]
    idx = next(i for i, item in enumerate(report["runs"]) if item["b"] == r["b"])
    return r, {k: arrays[f"graph_{idx}_{k}"] for k in
               ("groups", "reference_coordinates", "aligned_coordinates", "row_errors")}


def verify(report, arrays):
    assert report["epsilon_spread"] < 1.e-14
    np.testing.assert_allclose(report["epsilon"], np.sqrt(3)*.05/12, rtol=1.e-13)
    for i, r in enumerate(report["runs"]):
        assert r["bound_certified"] == (r["ratio"] < .5)
        if r["bound_certified"]:
            assert r["projector_f"] <= r["projector_bound"]
        assert r["eigenvalue_error"] <= report["epsilon"]+1.e-12
        prefix = f"graph_{i}_"
        v = arrays[prefix+"reference"]
        w = arrays[prefix+"estimate"]
        dist = np.linalg.norm(v@v.T-w@w.T, "fro")
        np.testing.assert_allclose(dist, r["projector_f"], atol=1.e-13, rtol=0)
        np.testing.assert_array_equal(arrays[prefix+"perturbation"], arrays["graph_0_perturbation"])
    for j, expected in enumerate((.0040479850433, 1.4088002670)):
        r, data = example_data(report, arrays, j)
        np.testing.assert_allclose(r["projector_f"], expected, atol=1.e-10, rtol=0)
        assert r["solver_residual_f"] < 1.e-13
        print("b =",r["b"],"ratio =",r["ratio"],"projector error =",r["projector_f"])
    # Two distinct stacks are less than one print pixel apart.
    y = data["aligned_coordinates"]
    assert np.allclose(y[2:12], y[2]) and np.allclose(y[13:24], y[13])
    assert 0. < y[2,0]-y[13,0] < .004 and abs(y[2,1]-y[13,1]) < 1.e-9
    print("Verified",len(report["runs"]),"gaps and",report["certified_runs"],"certified bounds.")


def label(ax, x, y, s, size=8., ink=INK, bold=False, ha="center"):
    return ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=ink,
                   weight="bold" if bold else "normal", zorder=12)


def schematic(ax, report):
    # All 36 vertices are drawn. Only selected unchanged edges are shown.
    centers = np.array([[117., 248.], [32., 248.], [74.5, 196.]])
    phi = np.arange(12)*np.pi/6
    phi[[1, 6]] = phi[[6, 1]]
    nodes = []
    for group, (center, hue) in enumerate(zip(centers, COLORS)):
        angles = phi + (np.pi if group==0 else 0.)
        p = center+19.75*np.column_stack((np.cos(angles),np.sin(angles)))
        nodes.append(p)
        edges = np.column_stack(np.triu_indices(12,1))
        ax.add_collection(LineCollection(p[edges], colors=["#C5D7EB", "#ECDAC0", "#B6DBD8"][group],
                                         lw=.4, zorder=1))
    for i, j in [(0,2),(1,2)]:
        distance = np.linalg.norm(nodes[i][:,None,:]-nodes[j][None,:,:],axis=-1)
        p, q = np.unravel_index(np.argmin(distance),distance.shape)
        ax.plot(*np.array([nodes[i][p],nodes[j][q]]).T,color="#92A5B0",lw=1.05,zorder=2)
    p = np.vstack(nodes)
    for i, j, hue, style in [(0,12,ORANGE,"-"), (0,1,NAVY,(0,(3.3,1.4)))]:
        ax.plot(*p[[i,j]].T, color="white", lw=3.5, zorder=2)
        ax.plot(*p[[i,j]].T, color=hue, lw=1.85, ls=style, zorder=3)
    for i, hue in enumerate(COLORS):
        ax.scatter(*nodes[i].T, s=34, color=hue, edgecolors="white", linewidths=.55, zorder=4)
    for k in [0, 1, 12]:
        ax.add_patch(Circle(p[k], 4.15, fc="none", ec=INK, lw=.73, zorder=5))
    label(ax, 74.5, 256., r"$+t$", 10.3, ORANGE)
    tag=label(ax, 117., 256., r"$-t$", 10.3, NAVY)
    tag.set_bbox(dict(facecolor="white",edgecolor="none",pad=.35))
    label(ax, 74.5, 166., r"Within: $1$     Between: $b$", 7.95, INK, True)
    label(ax, 74.5, 153., r"$t=0.05,\quad \delta=1-b$", 8.65, NAVY)


def axes_style(ax):
    ax.minorticks_off()
    ax.tick_params(length=2.1, width=.65, pad=2.0, labelsize=7.1)
    plt.setp(ax.get_xticklabels()+ax.get_yticklabels(),fontweight="bold")
    ax.grid(axis="y", lw=.46, color=RULE)


def sweep(fig, report):
    ax = fig.add_axes([192/W, 170/H, 134/W, 91/H])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(.006,135.)
    ax.set_ylim(.0024,3.2)
    ax.axvspan(.5,135.,color="#EAF0F4",zorder=0)
    ax.axvline(.5,color=MUTED,lw=.88,ls=(0,(2,2)))
    runs = report["runs"]
    valid = [r for r in runs if r["bound_certified"]]
    ax.plot([r["ratio"] for r in runs],[r["projector_f"] for r in runs], lw=1.55,
            color=NAVY, label="Projector error")
    ax.plot([r["ratio"] for r in valid],[r["projector_bound"] for r in valid],
            color=ORANGE, lw=1.4, ls=(0,(3.7,1.55)), label="Theoretical bound")
    for j, r in enumerate(report["plotted_examples"]):
        x, y = r["ratio"], r["projector_f"]
        ax.plot(x, y, marker="o", mfc=NAVY, mec="white", mew=.65, ms=6.1, zorder=6)
        ax.annotate(["(c)", "(d)"][j], (x,y), xytext=[(11,0),(-3,-11)][j],
                    ha="center", va="center", textcoords="offset points", fontsize=7.6,
                    fontweight="bold", color=NAVY, zorder=7)
    label(ax,8.,.018,r"$\varepsilon/\delta\geq 1/2$",7.95,MUTED)
    label(ax,8.,.007,"Bound not\napplicable",7.0,MUTED)
    ax.set_xticks([.01,.1,1,10,100], [r"$\mathbf{10^{-2}}$",r"$\mathbf{10^{-1}}$","1","10","100"])
    ax.set_yticks([.01,.1,1], [r"$\mathbf{10^{-2}}$",r"$\mathbf{10^{-1}}$","1"])
    axes_style(ax)
    ax.set_xlabel(r"Perturbation-to-gap ratio $\varepsilon/\delta$", fontsize=7.55, labelpad=2.)
    ax.set_ylabel("Frobenius error", fontsize=7.85, labelpad=2.6)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.03),frameon=False,
              borderaxespad=0,borderpad=0, labelspacing=.22, handlelength=2.55,
              handletextpad=.65,fontsize=7.25,labelcolor=INK)


def coordinates(fig, art, j, report, arrays):
    r, data = example_data(report, arrays, j)
    ref, y, groups = (data[k] for k in ("reference_coordinates","aligned_coordinates","groups"))
    x0 = 28. if j==0 else 192.
    mid = x0+67.
    ax = fig.add_axes([x0/W, 43/H, 134/W, 67/H])
    ax.set(xlim=(-4.4,5.6), ylim=(-2.35,2.65), aspect="equal")
    ax.set_xticks([-4,-2,0,2,4])
    ax.set_yticks([-2,0,2])
    axes_style(ax)
    ax.set_xlabel("Aligned axis 1", fontsize=7.7, labelpad=2.4)
    ax.set_ylabel("Aligned axis 2", fontsize=7.55, labelpad=2.4)
    title = [r"(c)  Large gap: $b=0.2$",r"(d)  Small gap: $b=0.9999$"][j]
    label(art, mid, 133, title, 8.95, NAVY, True)
    error = format(r["projector_f"], ".5f" if j==0 else ".3f")
    label(art, mid, 119., "Projector error = "+error, 7.65, INK)
    if j == 1:
        for idx, bend in [(0,.48),(1,.0),(2,-.38),(13,.38)]:
            ax.add_patch(FancyArrowPatch(ref[idx], y[idx], connectionstyle=f"arc3,rad={bend}",
                           arrowstyle="-|>", mutation_scale=6.5, linewidth=.9,
                           color=COLORS[groups[idx]], shrinkA=5.6, shrinkB=3.9, zorder=3))
    # Do not jitter: each half-marker is centered at its actual estimated coordinate.
    for i, color in enumerate(COLORS):
        rows = np.flatnonzero(groups==i)
        if j == 1 and i in (0,1):
            stack = rows[2:] if i==0 else rows[1:]
            rows = rows[:2] if i==0 else rows[:1]
            ax.plot(*y[stack].T, ls="none", marker="o", ms=7.65, mec="none",
                    mfc=color, mfcalt="none", fillstyle="right" if i==0 else "left",zorder=6)
        ax.scatter(*y[rows].T, s=30, color=color, edgecolors="white", linewidths=.42,zorder=5)
    ax.scatter(*ref[::12].T,s=55,marker="D",facecolors="none",edgecolors="#202C37",
               linewidths=.94,zorder=7)


def draw(report, arrays):
    fig = plt.figure(figsize=(W/72,H/72),dpi=144,facecolor="white")
    art = fig.add_axes((0,0,1,1), xlim=(0,W), ylim=(0,H), aspect="equal")
    art.set_axis_off()
    label(art,74.5,291,"(a)  Graph perturbation",9.2,NAVY,True)
    label(art,248,291,"(b)  Spectral stability",9.2,NAVY,True)
    schematic(art, report)
    sweep(fig, report)
    for j in (0,1):
        coordinates(fig,art,j,report,arrays)
    handles = [Line2D([],[],ls="none",marker="o",ms=6.4,mec="none",mfc=hue,label=f"Group {i+1}")
               for i,hue in enumerate(COLORS)]
    handles.append(Line2D([],[],ls="none",marker="D",ms=5.9,mec=INK,mfc="none",label="Reference"))
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,8/H),
               frameon=False, ncol=4, handletextpad=.46, handlelength=1.1,
               columnspacing=1.75, fontsize=7.8, borderpad=0, labelcolor=INK)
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
    columns = ["b", "external_gap", "epsilon", "ratio", "projector_f", "projector_bound",
               "bound_certified", "eigenvalue_error", "coordinate_rmse", "maximum_row_error",
               "solver_residual_f"]
    with (path / "gap_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for run in report["runs"]:
            writer.writerow([run[key] for key in columns])
    with (path / "coordinates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["panel", "b", "vertex", "group", "reference_1", "reference_2",
                         "aligned_1", "aligned_2", "row_error"])
        for j, panel in enumerate(("c", "d")):
            run, data = example_data(report, arrays, j)
            for vertex, group in enumerate(data["groups"]):
                writer.writerow([panel, run["b"], vertex, int(group)+1,
                                 *data["reference_coordinates"][vertex],
                                 *data["aligned_coordinates"][vertex], data["row_errors"][vertex]])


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
    pdf = out / "spectral_approximation_groups.pdf"
    with plt.rc_context(STYLE):
        info, data = graph_example()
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
    np.savez_compressed(out / "data/groups.npz", **data)
    (out / "data/groups.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
