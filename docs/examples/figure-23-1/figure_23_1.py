"""Figure 23.1. Bootstrap basis alignment and the rank-two projector."""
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
from scipy.linalg import svd
from scipy.spatial.distance import cdist
from scipy.special import i0e
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def circle_points(theta):
    theta = np.asarray(theta, float)
    return np.column_stack((np.cos(theta), np.sin(theta)))


def kernel_features(x, anchors, bandwidth):
    x, anchors = np.asarray(x, float), np.asarray(anchors, float)
    if (x.ndim != 2 or anchors.ndim != 2 or x.shape[1] != anchors.shape[1]
            or len(anchors) < 4 or not np.isfinite(x).all()
            or not np.isfinite(anchors).all() or not np.isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("Finite matched coordinates, at least four anchors, and b > 0 are required.")
    return np.exp(-cdist(x, anchors, metric="sqeuclidean")/bandwidth)/np.sqrt(len(anchors))


def circle_moment(angles, bandwidth):
    angles = np.asarray(angles, float)
    if angles.ndim != 1 or len(angles) < 4 or not np.isfinite(angles).all() or bandwidth <= 0:
        raise ValueError("Finite anchor angles and positive bandwidth are required.")
    argument = 4*np.cos((angles[:, None]-angles[None, :])/2)/bandwidth
    return np.exp(np.abs(argument)-4/bandwidth)*i0e(argument)/len(angles)


def block_projector(matrix, start=1, rank=2):
    matrix = np.asarray(matrix, float)
    if (matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]
            or not np.isfinite(matrix).all() or not np.allclose(matrix, np.swapaxes(matrix, -1, -2))):
        raise ValueError("Finite symmetric square matrices are required.")
    m = matrix.shape[-1]
    if not isinstance(start, int) or not isinstance(rank, int) or start < 0 or rank < 1 or start+rank > m:
        raise ValueError("Invalid eigenvalue block.")
    values, vectors = np.linalg.eigh(matrix)
    values, vectors = values[..., ::-1], vectors[..., :, ::-1]
    u = vectors[..., :, start:start+rank]
    return u@np.swapaxes(u, -1, -2), u, values


def bootstrap_projectors(phi, rng, draws=299):
    phi = np.asarray(phi, float)
    if phi.ndim != 2 or len(phi) < 3 or not np.isfinite(phi).all() or draws < 2:
        raise ValueError("Finite features and at least two bootstrap draws are required.")
    n, m = phi.shape
    counts = rng.multinomial(n, np.ones(n)/n, size=draws)
    products = np.einsum("ni,nj->nij", phi, phi).reshape(n, m*m)
    matrices = (counts@products/n).reshape(draws, m, m)
    projectors, frames, values = block_projector(matrices)
    return projectors, frames, values


def circle_study(seed=23041, repetitions=160, draws=299):
    rng = np.random.default_rng(seed)
    sizes = np.array([80, 240, 720])
    angles = np.arange(8)*2*np.pi/8
    anchors = circle_points(angles)
    bandwidth = 1.2
    moment = circle_moment(angles, bandwidth)
    target, _, values = block_projector(moment)
    analytic_frame = np.sqrt(2/8)*np.column_stack((np.cos(angles), np.sin(angles)))
    np.testing.assert_allclose(target, analytic_frame@analytic_frame.T, atol=1e-12)
    errors, radii = np.zeros((3, repetitions)), np.zeros((3, repetitions))
    display = None
    for j, n in enumerate(sizes):
        print(f"Circle calibration: n={n}, {repetitions} datasets, {draws} resamples")
        for repetition in range(repetitions):
            theta = rng.uniform(0, 2*np.pi, n)
            phi = kernel_features(circle_points(theta), anchors, bandwidth)
            fitted, frame, sample_values = block_projector(phi.T@phi/n)
            boot, frames, _ = bootstrap_projectors(phi, rng, draws)
            norms = np.linalg.norm(boot-fitted, axis=(-2, -1))
            errors[j, repetition] = np.linalg.norm(fitted-target, "fro")
            radii[j, repetition] = np.quantile(norms, .95, method="inverted_cdf")
            if n == 240 and repetition == 0:
                query_angles = np.linspace(0, 2*np.pi, 160, endpoint=False)
                qphi = kernel_features(circle_points(query_angles), anchors, bandwidth)
                reference = qphi@analytic_frame
                raw, aligned = [], []
                for u in frames[:12]:
                    z = qphi@u
                    z *= np.where(np.sum(z*reference, axis=0) < 0, -1., 1.)
                    raw.append(z[:, 0])
                    left, _, right = svd(u.T@analytic_frame)
                    aligned.append((qphi@u@(left@right))[:, 0])
                display = dict(theta=theta, anchors=anchors, query_angles=query_angles,
                               raw=np.array(raw), aligned=np.array(aligned), reference=reference[:, 0],
                               norms=norms, radius=radii[j, repetition], error=errors[j, repetition])
    covered = errors <= radii
    return dict(seed=seed, sizes=sizes, repetitions=repetitions, draws=draws,
                bandwidth=bandwidth, anchors=anchors, target=target,
                population_eigenvalues=values, errors=errors, radii=radii,
                coverage=covered.mean(axis=1), covered=covered, display=display)


NAVY, INK = "#15365C", "#233C50"
BLUE, GOLD, ROSE = "#629ABD", "#C2630F", "#B33452"
W, H = 334, 148
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
         "pdf.fonttype":42, "axes.labelcolor":INK,"axes.labelweight":"bold",
         "axes.labelsize":7.5, "axes.labelpad":2.5, "axes.axisbelow":True,
         "axes.spines.right":False, "axes.spines.top":False,
         "axes.edgecolor":"#78909F", "axes.linewidth":.6,
         "xtick.color":INK,"ytick.color":INK,"xtick.labelsize":7.05,"ytick.labelsize":7.05,
         "xtick.major.size":2.2,"ytick.major.size":2.2, "xtick.major.pad":2.2,"ytick.major.pad":2.1,
         "xtick.major.width":.6, "ytick.major.width":.6}


def draw(result):
    fig = plt.figure(figsize=(W/72,H/72), dpi=180, facecolor="white")
    data = result["display"]
    axes = []
    for j, (title, x, width) in enumerate([
            ("(a)  Sign matching", 25, 81.5),
            ("(b)  Block alignment", 122., 81.5),
            ("(c)  Bootstrap counts", 233., 96.)]):
        ax = fig.add_axes([x/W, 44/H, width/W, 85/H])
        axes.append(ax)
        fig.text((x+width/2-1.0)/W,139./H,title,ha="center",va="center",
                 weight="bold",fontsize=7.8,color=NAVY)
        ax.grid(axis="y",color="#DCE6ED",lw=.5)

    # Close each periodic curve at the same angle without interpolating the data.
    theta = np.r_[data["query_angles"],2*np.pi]
    for j, key in enumerate(["raw", "aligned"]):
        ax = axes[j]
        for row in data[key]:
            ax.plot(theta,np.r_[row,row[0]],color=BLUE,lw=.60)
        ref = data["reference"]
        ax.plot(theta,np.r_[ref,ref[0]],color=GOLD,lw=1.32)
        ax.set(xlim=(0,2*np.pi), ylim=(-.39,.39),xlabel=r"Angle $\theta$")
        ax.set_xticks(np.arange(5)*np.pi/2,["0",r"$\pi/2$",r"$\pi$",r"$3\pi/2$",r"$2\pi$"])
        ax.set_yticks([-.3,0,.3],["-0.3","0","0.3"])
        if j:
            ax.tick_params(axis="y",labelleft=False)

    ax = axes[2]
    upper = .05*np.ceil(data["norms"].max()/.05)
    ax.hist(data["norms"],bins=np.linspace(0,upper,21),color="#B1D2E5",edgecolor="white",lw=.32)
    ax.set(xlim=(0,upper),xlabel="Frobenius distance")
    ax.set_ylim(0,44)
    ax.set_yticks([0,10,20,30,40])
    ax.set_xticks(np.arange(0,upper+.001,.1),[f"{t:.1f}" if t else "0" for t in np.arange(0,upper+.001,.1)])
    ax.axvline(data["error"],lw=1.2,color=ROSE,ls=(0,(3.,1.8)))
    ax.axvline(data["radius"],lw=1.3,color=NAVY)
    for ax in axes:
        for item in ax.get_xticklabels()+ax.get_yticklabels():
            item.set_weight("bold")
    handles = [Line2D([],[],color=BLUE,lw=1.05,label="Bootstrap fit"),
               Line2D([],[],color=GOLD,lw=1.35,label="Population basis"),
               Line2D([],[],color=ROSE,lw=1.2,ls=(0,(3.,1.8)),label="Actual error"),
               Line2D([],[],color=NAVY,lw=1.3,label="95% radius")]
    key = fig.legend(handles=handles,ncol=4,loc="center",bbox_to_anchor=(.5,8.5/H),
                     frameon=False,fontsize=7.15,labelcolor=INK,borderpad=0.,
                     columnspacing=1.35,handlelength=1.85,handletextpad=.45)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    seen = []
    for item in [*fig.texts,*key.get_texts(),*(u for a in axes for u in
                 [*a.get_xticklabels(),*a.get_yticklabels(),a.xaxis.label,a.yaxis.label])]:
        if not item.get_text() or not item.get_visible():
            continue
        box = item.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        if not (0<box.x0<box.x1<1 and 0<box.y0<box.y1<1):
            print("Check edge",ascii(item.get_text()),box)
        for other, rect in seen:
            if box.overlaps(rect):
                print("Check overlap",ascii(other),ascii(item.get_text()))
        seen.append((item.get_text(),box))
    return fig


def export(folder, result):
    summary, runs = [], []
    for j, n in enumerate(result["sizes"]):
        c = result["coverage"][j]
        summary.append([n, result["covered"][j].sum(), result["repetitions"], c,
                        np.sqrt(c*(1-c)/result["repetitions"]),
                        np.median(result["radii"][j]), np.median(result["errors"][j])])
        for i in range(result["repetitions"]):
            runs.append([n, i+1, result["radii"][j,i], result["errors"][j,i],
                         int(result["covered"][j,i])])
    d = result["display"]
    datasets = [
        ("table_23_1", ["n", "covered", "datasets", "coverage", "mcse", "median_radius",
                        "median_error"], summary),
        ("circle_runs", ["n", "replicate", "radius", "error", "covered"], runs),
        ("bootstrap", ["draw", "frobenius_distance"], enumerate(d["norms"], 1)),
    ]
    for name, columns, rows in datasets:
        with (folder/(name+".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
    np.savez_compressed(folder/"circle.npz", **d, **{k: v for k, v in result.items()
                        if k not in ("display", "anchors")})
    info = {k: result[k] for k in ("seed", "bandwidth", "draws", "repetitions")}
    info.update(sizes=result["sizes"].tolist(), sample_n=len(d["theta"]), replicate=1,
                radius=float(d["radius"]), error=float(d["error"]), confidence=.95,
                quantile="inverted_cdf", n_anchors=len(d["anchors"]),
                rank=2, eigenvalue_indices_one_based=[2, 3], coverage=result["coverage"].tolist())
    (folder/"circle.json").write_text(json.dumps(info, indent=2)+"\n",encoding="utf-8")
    print("Table 23.1: n, covered, coverage, MCSE (pp), median radius, median error")
    for n, count, reps, coverage, mcse, radius, error in summary:
        print(f"{n:3d}  {count}/{reps}  {coverage:.1%}  {100*mcse:.1f}  {radius:.3f}  {error:.3f}")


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
    pdf = out / "stability_circle_basis.pdf"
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
