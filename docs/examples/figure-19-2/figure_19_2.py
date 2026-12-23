"""Figure 19.2. Sampling toward a fixed-bandwidth population spectral subspace."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.linalg import eigh, svd


def populations(t, group):
    t, group = np.broadcast_arrays(np.asarray(t, float), np.asarray(group, float))
    return np.column_stack((t.ravel(), (.7*t*t + .55*group).ravel()))


def quadrature(order):
    if not isinstance(order, int) or order < 8:
        raise ValueError("Use a Gauss order of at least eight per component.")
    t, w = np.polynomial.legendre.leggauss(order)
    return (populations(np.tile(t, 2), np.repeat([-1, 1], order)),
            np.tile(w/4, 2), np.tile(t, 2), np.repeat([-1, 1], order))


def gaussian(x, y, bandwidth):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("Use finite point matrices and a positive bandwidth.")
    distance2 = np.sum((x[:, None, :] - y[None, :, :])**2, axis=2)
    return np.exp(-distance2 / (2*bandwidth**2))


def fit_operator(x, weights, bandwidth=.6):
    weights = np.asarray(weights, float)
    if (weights.shape != (len(x),) or np.any(weights <= 0)
            or not np.isfinite(weights).all() or not np.isclose(weights.sum(), 1)):
        raise ValueError("Use positive probability weights.")
    k = gaussian(x, x, bandwidth)
    degree = k @ weights
    b = np.sqrt(weights/degree)
    a = b[:, None] * k * b[None, :]
    values, vectors = eigh(a, subset_by_index=[len(x)-4, len(x)-1])
    values, vectors = values[::-1], vectors[:, ::-1]
    residual = np.linalg.norm(a @ vectors - vectors*values) / max(1, np.linalg.norm(a, "fro"))
    return dict(x=np.asarray(x), weights=weights, bandwidth=bandwidth, degree=degree,
                eigenvalues=values, vectors=vectors, residual=float(residual))


def extend(model, query, indices=(1, 2)):
    indices = np.asarray(indices, int)
    values = model["eigenvalues"][indices]
    if np.any(values <= 1e-10):
        raise ValueError("Nystrom extension needs eigenvalues bounded away from zero.")
    k = gaussian(query, model["x"], model["bandwidth"])
    q = k @ model["weights"]
    normalized = k / np.sqrt(q[:, None]*model["degree"][None, :])
    return normalized @ (np.sqrt(model["weights"])[:, None]
                         * model["vectors"][:, indices]) / values


def orthonormalize(functions, weights):
    functions, weights = np.asarray(functions, float), np.asarray(weights, float)
    if functions.ndim != 2 or weights.shape != (len(functions),):
        raise ValueError("Function rows must match quadrature weights.")
    if not np.isfinite(functions).all() or np.any(weights <= 0):
        raise ValueError("Use finite functions and positive weights.")
    gram = functions.T @ (weights[:, None]*functions)
    values, vectors = eigh(gram)
    if values.min() <= 1e-10:
        raise ValueError("Extended functions do not span the requested rank.")
    return functions @ ((vectors / np.sqrt(values)) @ vectors.T)


def compare(reference, estimate, weights):
    reference = orthonormalize(reference, weights)
    estimate = orthonormalize(estimate, weights)
    left, cosines, right = svd(estimate.T @ (weights[:, None]*reference))
    aligned = estimate @ (left @ right)
    remainder = estimate-reference @ (reference.T @ (weights[:, None]*estimate))
    error = np.sqrt(2*np.sum(weights[:, None]*remainder**2))
    return float(error), aligned, reference, cosines


def sample(n, rng):
    t = rng.uniform(-1, 1, n)
    group = rng.choice([-1, 1], n)
    return populations(t, group)


# %% Example 2: sampling at fixed resolution, not a shrinking bandwidth
def sampling_example(seed=19023, replicates=12):
    sizes = [80, 160, 320, 640]
    query, weights, t, group = quadrature(180)
    reference = fit_operator(*quadrature(240)[:2])
    coarse = fit_operator(*quadrature(120)[:2])
    ref_functions = extend(reference, query)
    benchmark_error, _, _, _ = compare(ref_functions, extend(coarse, query), weights)
    reference_eigenvalue_difference = float(np.max(np.abs(
        reference["eigenvalues"]-coarse["eigenvalues"])))
    rng = np.random.default_rng(seed)
    errors, eigen_errors, residuals, degree_errors = [], [], [], []
    displays = {}
    population_degree = gaussian(query, reference["x"], .6) @ reference["weights"]
    for n in sizes:
        row, eigen_row, degree_row = [], [], []
        for repetition in range(replicates):
            x = sample(n, rng)
            model = fit_operator(x, np.full(n, 1/n))
            error, aligned, reference_basis, _ = compare(ref_functions, extend(model, query), weights)
            row.append(error)
            eigen_row.append(float(np.max(np.abs(model["eigenvalues"][1:3]
                                                 - reference["eigenvalues"][1:3]))))
            degree_row.append(float(np.max(np.abs(gaussian(query, x, .6).mean(axis=1)
                                                  - population_degree))))
            residuals.append(model["residual"])
            if repetition == 0 and n in (sizes[0], sizes[-1]):
                displays[n] = (aligned, reference_basis, x)
        errors.append(row)
        eigen_errors.append(eigen_row)
        degree_errors.append(degree_row)
    errors, eigen_errors, degree_errors = map(np.asarray, (errors, eigen_errors, degree_errors))
    gaps = [1-reference["eigenvalues"][1], reference["eigenvalues"][2]-reference["eigenvalues"][3]]
    result = dict(seed=seed, replicates=replicates, bandwidth=.6, sample_sizes=sizes,
                  reference_orders=[120, 240], evaluation_order=180,
                  reference_eigenvalues=reference["eigenvalues"].tolist(),
                  reference_external_gap=float(min(gaps)),
                  benchmark_projector_difference=benchmark_error,
                  benchmark_eigenvalue_difference=reference_eigenvalue_difference,
                  median_projector_error=np.median(errors, axis=1).tolist(),
                  median_eigenvalue_error=np.median(eigen_errors, axis=1).tolist(),
                  median_degree_error=np.median(degree_errors, axis=1).tolist(),
                  max_solver_residual=float(max(residuals)))
    arrays = dict(sample_sizes=sizes, projector_errors=errors, eigenvalue_errors=eigen_errors,
                  degree_errors=degree_errors, evaluation_points=query, quadrature_weights=weights,
                  target_basis=displays[sizes[0]][1],
                  estimate_small=displays[sizes[0]][0], estimate_large=displays[sizes[-1]][0])
    arrays.update(sample_small=displays[sizes[0]][2], sample_large=displays[sizes[-1]][2],
                  query_group=group, query_t=t)
    return result, arrays


def verify(report, arrays):
    errors = arrays["projector_errors"]
    assert errors.shape == (4, 12) and np.isfinite(errors).all()
    assert report["bandwidth"] == .6
    np.testing.assert_array_equal(arrays["sample_sizes"], [80, 160, 320, 640])
    w = arrays["quadrature_weights"]
    np.testing.assert_allclose(w.sum(), 1., atol=1e-13, rtol=0)
    for name in ["target_basis", "estimate_small", "estimate_large"]:
        basis = arrays[name]
        np.testing.assert_allclose(basis.T @ (w[:, None]*basis), np.eye(2), atol=1e-12, rtol=0)
    target = np.sqrt(w)[:, None]*arrays["target_basis"]
    for size, key in [(0, "estimate_small"), (-1, "estimate_large")]:
        estimate = np.sqrt(w)[:, None]*arrays[key]
        discrepancy = np.linalg.norm(estimate @ estimate.T - target @ target.T, "fro")
        np.testing.assert_allclose(discrepancy, errors[size, 0], atol=1e-12, rtol=0)
    assert report["benchmark_projector_difference"] < 1.e-6
    assert report["benchmark_eigenvalue_difference"] < 1.e-6
    assert report["max_solver_residual"] < 1.e-12
    print("Medians:", np.median(errors, axis=1))
    print("Errors for the two first-replicate fits:", errors[[0,-1],0])


W, H = 334, 341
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


def observed(ax, data):
    ax.set(xlim=(-1.09, 1.09), ylim=(-.66, 1.38), aspect="equal",
           xlabel="Observed x", ylabel="Observed y")
    ax.set_xticks([-1, -.5, 0, .5, 1], ["\u22121", "\u22120.5", "0", "0.5", "1"])
    ax.set_yticks([-.5, 0, .5, 1], ["\u22120.5", "0", "0.5", "1"])
    points = data["sample_small"]
    groups = np.sign(points[:, 1] - .7*points[:, 0]**2)
    for g, color in [(-1, BLUE), (1, AMBER)]:
        mask = data["query_group"] == g
        ax.plot(*data["evaluation_points"][mask].T, lw=1.1, color=color)
        ax.scatter(*points[groups == g].T, s=14.5, color=color, linewidths=.36,
                   edgecolors="white", zorder=3)


def embedding(ax, data, estimate_key):
    ax.set(xlim=(-2.18, 2.18), ylim=(-2.055, 2.055), aspect="equal",
           xlabel="Aligned function 1", ylabel="Aligned function 2")
    ax.set_xticks(range(-2, 3))
    ax.set_yticks(range(-2, 3))
    for g, color in [(-1, BLUE), (1, AMBER)]:
        mask = data["query_group"] == g
        ax.plot(*data[estimate_key][mask].T, color=color, lw=2.15, solid_capstyle="round")
        ax.plot(*data["target_basis"][mask].T, color=BLACK, lw=1.03, ls=DASH, zorder=4)


def spread_points(values, center, median):
    # Separate nearby markers horizontally only; keep every measured error exact.
    x = np.full(len(values), center, dtype=float)
    placed = []
    for j in np.argsort(np.abs(values - median)):
        choices = [0., -.137, .137, -.274, .274, -.36, .36, -.065, .065]
        def clearance(dx):
            dist = [np.hypot((center+dx-x[i])*30, (values[j]-values[i])*186)/4.13 for i in placed]
            dist.append(np.hypot(dx*30, (values[j]-median)*186)/5.6)
            return min(dist)
        offset = next((k for k in choices if clearance(k) >= 1.), None)
        if offset is None:
            offset = max(choices, key=clearance)
        x[j] += offset
        placed.append(j)
    return x


def errors_panel(ax, data):
    sizes, values = data["sample_sizes"], data["projector_errors"]
    centers = np.arange(len(sizes))
    medians = np.median(values, axis=1)
    ax.set(xlim=(-.5, 3.5), ylim=(0, .61), xlabel=r"Sample size $n$", ylabel="HS projector error")
    ax.set_xticks(centers, [str(n) for n in sizes])
    ax.set_yticks([0, .2, .4, .6], ["0", "0.2", "0.4", "0.6"])
    ax.grid(axis="y", color="#DDE6ED", linewidth=.5)
    for i, row in enumerate(values):
        xs = spread_points(row, i, medians[i])
        ax.scatter(xs, row, s=12.8, c="#8B9FB3", edgecolors="white", linewidths=.3,
                   zorder=3, label="Replicate" if i == 0 else None)
    ax.plot(centers, medians, lw=1.5, color=TEAL, zorder=2)
    ax.scatter(centers, medians, s=28, marker="D", c=TEAL, edgecolors="white",
               linewidths=.65, zorder=5)
    handles = [Line2D([], [], ls="none", color="#8B9FB3", marker="o", ms=4.1,
                      label="Replicate"),
               Line2D([], [], color=TEAL, marker="D", ms=4.2, lw=1.5, label="Median")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.02, .986),
              borderpad=.25, labelspacing=.48)


def draw(report, data):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    left, right, width = 37.5, 203., 121.
    for x, y, name in [(left, 331.5, r"(a)  Observed sample: $n=80$"),
                       (right, 331.5, r"(b)  Embedding: $n=80$"),
                       (left, 167., r"(c)  Embedding: $n=640$"),
                       (right, 167., "(d)  Subspace error")]:
        title(fig, x+width/2, y, name)
    a, b = [box(fig, x, 202., width, 114.) for x in (left, right)]
    c, d = [box(fig, x, 40.5, width, 114.) for x in (left, right)]
    observed(a, data)
    embedding(b, data, "estimate_small")
    embedding(c, data, "estimate_large")
    errors_panel(d, data)
    handles = [Line2D([], [], lw=2.15, color=color, label=name)
               for color, name in [(BLUE, "Lower arc"), (AMBER, "Upper arc")]]
    handles.append(Line2D([], [], lw=1.03, ls=DASH, color=BLACK, label="Population target"))
    key = fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(.5, 7.2/H),
                     borderpad=0., columnspacing=1.85, handlelength=2.1, fontsize=7.65)
    for ax in (a, b, c, d):
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            tick.set_weight("bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts) + key.get_texts()
    for ax in (a, b, c, d):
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
    count = report["replicates"]
    runs = np.column_stack((
        np.repeat(data["sample_sizes"], count),
        np.tile(np.arange(1, count+1), len(data["sample_sizes"])),
        data["projector_errors"].ravel(), data["eigenvalue_errors"].ravel(),
        data["degree_errors"].ravel(), np.repeat(report["median_projector_error"], count)))
    np.savetxt(path / "replicates.csv", runs, delimiter=",", fmt="%.17g",
               header="n,replicate,projector_hs,eigenvalue_error,degree_error,median_hs", comments="")
    curves = np.column_stack((data["query_group"], data["query_t"], data["evaluation_points"],
                              data["quadrature_weights"], data["target_basis"],
                              data["estimate_small"], data["estimate_large"]))
    np.savetxt(path / "curves.csv", curves, delimiter=",", fmt="%.17g",
               header=("arc,t,x,y,weight,target_1,target_2,"
                       "fit80_1,fit80_2,fit640_1,fit640_2"), comments="")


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
    pdf = out / "statistical_consistency_sampling.pdf"
    with plt.rc_context(STYLE):
        info, data = sampling_example()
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
    np.savez_compressed(out / "data/sampling.npz", **data)
    (out / "data/sampling.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
