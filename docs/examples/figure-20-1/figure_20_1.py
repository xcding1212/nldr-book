"""Figure 20.1. Finite-sample generator errors on the unit sphere."""
import argparse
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
from scipy.special import eval_legendre
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle
from matplotlib.ticker import NullLocator


def gaussian(x, y, h):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(h) or h <= 0):
        raise ValueError("Finite point matrices and a positive bandwidth are required.")
    d2 = np.maximum(np.sum(x*x, axis=1)[:, None] + np.sum(y*y, axis=1)[None, :]
                    - 2*x @ y.T, 0)
    return np.exp(-d2/(2*h*h))


def sphere_sample(n, rng):
    x = rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sphere_quadrature(order=24, azimuths=48):
    z, w = np.polynomial.legendre.leggauss(order)
    phi = 2*np.pi*np.arange(azimuths)/azimuths
    z = np.repeat(z, azimuths)
    phi = np.tile(phi, order)
    x = np.column_stack((np.sqrt(1-z*z)*np.cos(phi),
                         np.sqrt(1-z*z)*np.sin(phi), z))
    return x, np.repeat(w/(2*azimuths), azimuths)


def harmonic2(x):
    return np.sqrt(5)*(3*x[:, 2]**2-1)/2


def sphere_multiplier(h, degree=2):
    """Exact Funk--Hecke multiplier for the untruncated chordal Gaussian."""
    if h <= 0:
        raise ValueError("Positive h required.")
    a = 1/(h*h)
    if degree == 1:
        return 1/np.tanh(a)-1/a
    if degree == 2:
        return 1-3/(a*np.tanh(a))+3/a**2
    denominator = quad(lambda t: np.exp(a*(t-1)), -1, 1, epsabs=1e-13)[0]
    return quad(lambda t: np.exp(a*(t-1))*eval_legendre(degree, t),
                -1, 1, epsabs=1e-13)[0]/denominator


def weighted_norm(f, weights):
    return float(np.sqrt(np.sum(weights*np.asarray(f)**2)))


def fit_spectral(x, h, rank=3):
    x = np.asarray(x, float)
    if not 1 <= rank < len(x)-1:
        raise ValueError("Rank must leave room for the constant and a following mode.")
    k = gaussian(x, x, h)
    q = k.mean(axis=1)
    s = k / np.sqrt(q[:, None]*q[None, :]) / len(x)
    values, vectors = eigh(s, subset_by_index=[len(x)-rank-2, len(x)-1])
    values, vectors = values[::-1], vectors[:, ::-1]
    residual = np.linalg.norm(s @ vectors-vectors*values)/np.linalg.norm(s, "fro")
    if values[rank] <= 1e-8:
        raise ValueError("Nystrom extension is ill-conditioned at the requested rank.")
    return dict(x=x, h=h, degree=q, values=values, vectors=vectors,
                residual=float(residual))


def extend(model, query, rank):
    k = gaussian(query, model["x"], model["h"])
    q = k.mean(axis=1)
    s = k / np.sqrt(q[:, None]*model["degree"][None, :])
    return (s @ model["vectors"][:, 1:rank+1]
            / (np.sqrt(len(model["x"]))*model["values"][1:rank+1]))


def orthonormalize(f, weights):
    values, vectors = eigh(f.T @ (weights[:, None]*f))
    if values.min() <= 1e-10:
        raise ValueError("Functions do not span the requested rank.")
    return f @ ((vectors/np.sqrt(values)) @ vectors.T)


def align(f, target, weights):
    f = orthonormalize(f, weights)
    target = orthonormalize(target, weights)
    left, _, right = svd(f.T @ (weights[:, None]*target))
    return f @ (left @ right), target


# %% Example 1: an exact sphere target separates bias and sampling
def sphere_example(seed=20031, replicates=8):
    sizes = np.array([150, 400, 1000])
    bandwidths = np.array([.16, .22, .30, .36, .42, .50, .58, .80, 1.10])
    query, weights = sphere_quadrature(32, 64)
    finer, finer_weights = sphere_quadrature(48, 96)
    finer_function = harmonic2(finer)
    norm_refinement_errors = []
    fquery = harmonic2(query)
    bias = np.array([abs((1-sphere_multiplier(h))/h**2-3) for h in bandwidths])
    total = np.zeros((len(sizes), len(bandwidths), replicates))
    sampling = np.zeros_like(total)
    rng = np.random.default_rng(seed)
    displayed = None
    for i, n in enumerate(sizes):
        for repetition in range(replicates):
            x = sphere_sample(int(n), rng)
            fx = harmonic2(x)
            if n == 400 and repetition == 0:
                displayed = x
            for j, h in enumerate(bandwidths):
                k = gaussian(query, x, h)
                estimated = (fquery-(k @ fx)/k.sum(axis=1))/h**2
                population = (1-sphere_multiplier(h))/h**2*fquery
                sampling[i, j, repetition] = weighted_norm(estimated-population, weights)
                total[i, j, repetition] = weighted_norm(estimated-3*fquery, weights)
                if repetition == 0:
                    finer_kernel = gaussian(finer, x, h)
                    finer_estimated = (finer_function-(finer_kernel @ fx)/finer_kernel.sum(axis=1))/h**2
                    for target_value, coarse_error in (
                        ((1-sphere_multiplier(h))/h**2, sampling[i, j, repetition]),
                        (3, total[i, j, repetition])):
                        fine_error = weighted_norm(finer_estimated-target_value*finer_function, finer_weights)
                        norm_refinement_errors.append(abs(coarse_error-fine_error)/max(fine_error, 1e-12))
    h_display = .42
    model = fit_spectral(displayed, h_display, rank=3)
    embedding, target = align(extend(model, query, 3), np.sqrt(3)*query, weights)
    generator_eigenvalues = (1-model["values"][1:4])/h_display**2
    benchmark_q, benchmark_w = sphere_quadrature(36, 72)
    k = gaussian(query[::53], benchmark_q, h_display)
    benchmark = (k @ (benchmark_w*harmonic2(benchmark_q))) / (k @ benchmark_w)
    exact = sphere_multiplier(h_display)*harmonic2(query[::53])
    benchmark_error = float(np.max(np.abs(benchmark-exact)))
    report = dict(seed=seed, replicates=replicates, sample_sizes=sizes.tolist(),
        bandwidths=bandwidths.tolist(), exact_bias=bias.tolist(),
        median_sampling=np.median(sampling, axis=-1).tolist(),
        median_total=np.median(total, axis=-1).tolist(),
        median_grid_minimizers=[float(bandwidths[j]) for j in np.argmin(np.median(total, axis=-1), axis=1)],
        quadrature_shape=[32, 64], population_refinement_shape=[36, 72],
        empirical_norm_refinement_shape=[48, 96],
        empirical_norm_refinement_max_relative_difference=float(max(norm_refinement_errors)),
        population_multiplier_check=benchmark_error,
        display_bandwidth=h_display, display_generator_eigenvalues=generator_eigenvalues.tolist(),
        max_solver_residual=model["residual"],
        aligned_embedding_l2=float(np.sqrt(np.sum(weights[:, None]*(embedding-target)**2))))
    arrays = dict(sphere_sizes=sizes, sphere_bandwidths=bandwidths, sphere_sampling=sampling,
                  sphere_total=total, sphere_bias=bias, sphere_query=query,
                  sphere_weights=weights, sphere_embedding=embedding)
    arrays["sphere_sample"] = displayed
    arrays["sample_harmonic"] = harmonic2(displayed)
    return report, arrays


def verify(report, data):
    assert report["population_multiplier_check"] < 1e-9
    assert report["empirical_norm_refinement_max_relative_difference"] < 1e-3
    assert report["max_solver_residual"] < 1e-12
    assert data["sphere_sample"].shape == (400, 3)
    np.testing.assert_allclose(np.linalg.norm(data["sphere_sample"], axis=1), 1., atol=1e-14, rtol=0)
    np.testing.assert_allclose(weighted_norm(harmonic2(data["sphere_query"]), data["sphere_weights"]), 1.,
                               atol=1e-13, rtol=0)
    assert data["sphere_total"].shape == data["sphere_sampling"].shape == (3, 9, 8)
    assert np.all(np.abs(data["sphere_total"]-data["sphere_sampling"]) <=
                  data["sphere_bias"][None, :, None]+1e-10)
    np.testing.assert_allclose(report["median_grid_minimizers"], [.42, .42, .36])
    print("Minimum median errors on the grid:")
    for n, h, row in zip(report["sample_sizes"], report["median_grid_minimizers"], report["median_total"]):
        print(f"n={n}, h={h:.2f}, error={min(row):.6f}")


W, H = 334, 308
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
             fontsize=8.9, ha="center", va="center")


BLUE, AMBER = "#2368A1", "#CF760E"
DASH = (0, (3.6, 2.45))


ELEVATION, AZIMUTH = np.deg2rad([20., 35.])
CE, SE = np.cos(ELEVATION), np.sin(ELEVATION)
SCALE = Normalize(-np.sqrt(5)/2, np.sqrt(5))
FIELD = LinearSegmentedColormap.from_list("degree_two", [
    (0., "#164D8A"), (1/6, "#70B7D7"), (1/3, "#FCFAF0"),
    (2/3, "#F6AE56"), (1., "#AE351B")], N=1024)


def project(points):
    x, y, z = points.T
    u = -np.sin(AZIMUTH)*x + np.cos(AZIMUTH)*y
    v = np.cos(AZIMUTH)*x + np.sin(AZIMUTH)*y
    return u, z*CE-v*SE, z*SE+v*CE


def wireframe(ax, color, lw):
    def visible(lon, lat):
        x = np.sin(lon)*np.cos(lat)
        y = CE*np.sin(lat)-SE*np.cos(lon)*np.cos(lat)
        front = SE*np.sin(lat)+CE*np.cos(lon)*np.cos(lat) >= 0
        ax.plot(np.where(front, x, np.nan), y, color=color, lw=lw, zorder=3)
    for angle in np.arange(-60., 61., 30.):
        visible(np.linspace(-np.pi, np.pi, 501), np.deg2rad(angle))
    for angle in np.arange(0., 360., 22.5):
        visible(np.deg2rad(angle), np.linspace(-np.pi/2, np.pi/2, 361))


def globe(fig, cx, cy, radius):
    ax = box(fig, cx-radius-3, cy-radius-3, 2*radius+6, 2*radius+6)
    b = 1.+3./radius
    ax.set(xlim=(-b, b), ylim=(-b, b), aspect="equal")
    ax.set_axis_off()
    return ax


def sample_view(ax, points):
    ax.add_patch(Circle((0, 0), 1., ec="#AFC3CF", lw=.6, fc="#F5F9FB", zorder=0))
    wireframe(ax, "#DAE6EB", .4)
    u, v, depth = project(points)
    back = depth < 0
    ax.scatter(u[back], v[back], s=7.5, color="#A6C1D1", lw=0, zorder=2)
    front = np.flatnonzero(~back)
    front = front[np.argsort(depth[front])]
    ax.scatter(u[front], v[front], s=10+5*depth[front], color="#165886",
               edgecolors="white", lw=.32, zorder=4)


def cap(z, sign):
    # Project a spherical cap, closing its visible latitude arc along the limb.
    r = np.sqrt(1-z*z)
    theta = np.arccos(np.clip(-sign*z*SE/(CE*r), -1., 1.))
    t = np.linspace(-theta, theta, 201)
    x = r*np.sin(t)
    y = sign*z*CE-r*SE*np.cos(t)
    if z < CE:
        phi = np.arcsin(z/CE)
        rim = np.linspace(phi, np.pi-phi, 201)
        x = np.r_[x, np.cos(rim)]
        y = np.r_[y, sign*np.sin(rim)]
    return np.column_stack((x, y))


def function_view(ax):
    # The field depends only on x_3^2. Nested vector caps give level sets on both hemispheres.
    ax.add_patch(Circle((0, 0), 1., ec="none", fc=FIELD(0.), zorder=0))
    polygons, colors = [], []
    for sign, stop in ((1, 1.), (-1, CE)):
        edges = np.linspace(0., stop, 241)
        z = (edges[1:]+edges[:-1])/2
        f = harmonic2(np.column_stack((np.sqrt(1-z*z), np.zeros_like(z), z)))
        for level, color in zip(edges[1:-1], FIELD(SCALE(f[1:]))):
            polygons.append(cap(level, sign))
            colors.append(color)
    ax.add_collection(PolyCollection(polygons, facecolors=colors,
                                     edgecolors="none", closed=True, zorder=1))
    wireframe(ax, (1., 1., 1., .39), .32)
    ax.add_patch(Circle((0, 0), 1., fill=False, ec="#728B9E", lw=.38, zorder=4))


def error_axis(ax, ylim, yticks, ylabel):
    ax.set(xscale="log", yscale="log", xlim=(.142, 1.238), ylim=ylim,
           xlabel=r"Bandwidth $h$", ylabel=ylabel)
    xticks = [.16, .30, .42, .58, .80, 1.10]
    ax.set_xticks(xticks, [f"{h:g}" for h in xticks])
    ax.set_yticks(yticks, [f"{y:g}" for y in yticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", labelsize=6.75)
    ax.grid(axis="y", color="#DCE6ED", lw=.55)


def draw_lines(ax, h, curves, specs, highlight):
    handles = []
    for i, (values, (label, color, style, mark)) in enumerate(zip(curves, specs)):
        line, = ax.plot(h, values, label=label, ls=style, color=color, lw=1.35,
                        marker=mark, ms=3.8, mec="white", mew=.38,
                        zorder=4 if style != "-" else 3)
        handles.append(line)
        if i in highlight:
            j = int(np.argmin(values))
            ax.scatter(h[j], values[j], s=48, facecolors="none", edgecolors=INK,
                       lw=.95, zorder=7)
    return handles


def row_key(fig, cx, y, handles):
    return fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(cx/W, y/H),
                      borderpad=0., columnspacing=.78, handlelength=1.5, fontsize=7.1,
                      handletextpad=.36, labelcolor=INK)


def draw(report, data):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    title(fig, 90., 298., r"(a)  Sphere sample: $n=400$")
    title(fig, 244., 298., r"(b)  Test function $f(x)$")
    a, b = [globe(fig, x, 229., 55.) for x in (90.,244.)]
    sample_view(a, data["sphere_sample"])
    function_view(b)
    cbax = box(fig, 307., 185., 5.6, 88.)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=SCALE, cmap=FIELD),
                       cax=cbax, orientation="vertical", ticks=[-1, 0, 1, 2])
    bar.solids.set_rasterized(False)
    bar.outline.set_linewidth(.35)
    bar.outline.set_edgecolor("#8FA4B0")
    left, right, width = 39., 201., 122.
    title(fig, left+width/2, 157., r"(c)  Errors at $n=400$")
    title(fig, right+width/2, 157., "(d)  Total error")
    c, d = [box(fig, x, 25., width, 103.) for x in (left,right)]
    error_axis(c, (.023, 4.8), [.03,.1,.3,1,3], r"$L^2(P)$ error")
    error_axis(d, (.405, 8.8), [.5,1,2,4,8], r"Total $L^2(P)$ error")
    h = np.asarray(data["sphere_bandwidths"])
    sampling = np.median(data["sphere_sampling"], axis=-1)
    total = np.median(data["sphere_total"], axis=-1)
    hc = draw_lines(c, h, [data["sphere_bias"], sampling[1], total[1]],
                    [("Bias", "#C25D04", (0,(3.3,2.)), "^"),
                     ("Sampling", BLUE, (0,(1.65,1.75)), "s"),
                     ("Total", TEAL, "-", "o")], {2})
    hd = draw_lines(d, h, total,
                    [(r"$n\!=\!150$", "#A54B44", (0,(3.3,2.)), "^"),
                     (r"$n\!=\!400$", TEAL, "-", "o"),
                     (r"$n\!=\!1000$", BLUE, (0,(1.65,1.75)), "s")], {0,1,2})
    keys = [row_key(fig, left+width/2, 142., hc), row_key(fig, right+width/2, 142., hd)]
    for ax in (c, d, cbax):
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            tick.set_weight("bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts) + [item for key in keys for item in key.get_texts()]
    for ax in (c, d, cbax):
        labels.extend([ax.xaxis.label, ax.yaxis.label])
        labels.extend(ax.get_xticklabels()+ax.get_yticklabels())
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


def supplementary_embedding(data):
    """Compare the same query points before and after the degree-one fit."""
    query = data["sphere_query"]
    fitted = data["sphere_embedding"]/np.sqrt(3.)
    fig = plt.figure(figsize=(6.8, 3.24), dpi=144, facecolor="white")
    limit = 1.06*max(1., np.linalg.norm(fitted, axis=1).max())
    norm = Normalize(-1, 1)
    for i, (points, name) in enumerate(((query, "Sphere reference"),
                                       (fitted, r"Rank-three fit: $h=0.42$"))):
        ax = fig.add_axes([.043+.475*i, .101, .397, .835])
        x, y, z = project(points)
        order = np.argsort(z)
        im = ax.scatter(x[order], y[order], c=query[order, 2], cmap="viridis", norm=norm,
                        s=7, lw=.15, edgecolors="white")
        ax.set(aspect="equal", xlim=(-limit, limit), ylim=(-limit, limit))
        ax.set_axis_off()
        ax.set_title(name, fontsize=10.5, weight="bold", color=NAVY)
    cb = fig.colorbar(im, cax=fig.add_axes([.93, .19, .017, .65]), ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    fig.text(.49, .048, r"Color: original $x_3$ at each evaluation point",
             color=INK, ha="center", va="center", fontsize=9)
    return fig


def write_tables(path, report, data):
    sizes, h = data["sphere_sizes"], data["sphere_bandwidths"]
    count = report["replicates"]
    n, grid = np.repeat(sizes, len(h)), np.tile(h, len(sizes))
    bias = np.tile(data["sphere_bias"], len(sizes))
    runs = np.column_stack((np.repeat(n, count), np.repeat(grid, count),
                            np.tile(np.arange(1, count+1), len(n)), np.repeat(bias, count),
                            data["sphere_sampling"].ravel(), data["sphere_total"].ravel()))
    np.savetxt(path/"replicates.csv", runs, delimiter=",", fmt="%.17g",
               header="n,h,replicate,bias,sampling,total", comments="")
    total = np.median(data["sphere_total"], axis=-1)
    best = total == total.min(axis=1, keepdims=True)
    summary = np.column_stack((n, grid, bias, np.median(data["sphere_sampling"], axis=-1).ravel(),
                               total.ravel(), best.ravel()))
    np.savetxt(path/"bandwidths.csv", summary, delimiter=",", fmt="%.17g",
               header="n,h,bias,median_sampling,median_total,minimum", comments="")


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
    pdf = out / "finite_sample_sphere.pdf"
    info, data = sphere_example()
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
        supplement = supplementary_embedding(data)
        try:
            supplement.savefig(out / "rank_three.png", dpi=180)
        finally:
            plt.close(supplement)
    np.savez_compressed(out / "data/sphere.npz", **data)
    (out / "data/sphere.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
