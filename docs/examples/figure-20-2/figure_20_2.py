"""Figure 20.2. Validation-selected spectral features and held-out reconstruction."""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import json

import numpy as np
from scipy.linalg import eigh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D


def gaussian(x, y, h):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(h) or h <= 0):
        raise ValueError("Finite point matrices and a positive bandwidth are required.")
    d2 = np.maximum(np.sum(x*x, axis=1)[:, None] + np.sum(y*y, axis=1)[None, :]
                    - 2*x @ y.T, 0)
    return np.exp(-d2/(2*h*h))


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


def arcs(t, group):
    t, group = np.broadcast_arrays(t, group)
    return np.column_stack((t.ravel(), (.7*t*t+.55*group).ravel()))


def arc_sample(n, rng):
    t = rng.uniform(-1, 1, n)
    group = rng.choice([-1, 1], n)
    return arcs(t, group)


def arc_quadrature(order):
    t, weights = np.polynomial.legendre.leggauss(order)
    group = np.repeat([-1, 1], order)
    return arcs(np.tile(t, 2), group), np.tile(weights/4, 2), group


def polynomial_features(z):
    return np.column_stack([np.ones(len(z)), z] +
                           [(1 if i == j else np.sqrt(2))*z[:, i]*z[:, j] for i in range(z.shape[1])
                            for j in range(i, z.shape[1])])


def fit_decoder(z, x, ridge=1e-3):
    mean = z.mean(axis=0)
    covariance = (z-mean).T @ (z-mean)/len(z)
    values, vectors = eigh(covariance)
    if values.min() <= 1e-10:
        raise ValueError("Degenerate training coordinate covariance.")
    whitening = (vectors/np.sqrt(values)) @ vectors.T
    features = polynomial_features((z-mean) @ whitening)
    penalty = np.eye(features.shape[1])*ridge
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(features.T @ features/len(z)+penalty,
                                   features.T @ x/len(z))
    return dict(mean=mean, whitening=whitening, coefficients=coefficients)


def decode(decoder, z):
    features = polynomial_features((z-decoder["mean"]) @ decoder["whitening"])
    prediction = features @ decoder["coefficients"]
    return np.clip(prediction, [-1, -.55], [1, 1.25])


def squared_errors(prediction, truth):
    return np.sum((prediction-truth)**2, axis=1)


def selection_example(seed=20032):
    rng = np.random.default_rng(seed)
    train, validation = arc_sample(240, rng), arc_sample(240, rng)
    query, weights, groups = arc_quadrature(180)
    finer, finer_weights, _ = arc_quadrature(300)
    bandwidths = np.array([.18, .30, .50, .80, 1.20])
    ranks = np.array([1, 2, 3])
    validation_risk = np.zeros((len(ranks), len(bandwidths)))
    oracle_risk = np.zeros_like(validation_risk)
    finer_risk = np.zeros_like(validation_risk)
    fits = {}
    residuals = []
    for j, h in enumerate(bandwidths):
        model = fit_spectral(train, h, rank=3)
        residuals.append(model["residual"])
        ztrain = extend(model, train, 3)
        zvalidation = extend(model, validation, 3)
        zquery = extend(model, query, 3)
        zfiner = extend(model, finer, 3)
        for i, rank in enumerate(ranks):
            decoder = fit_decoder(ztrain[:, :rank], train)
            validation_risk[i, j] = squared_errors(decode(decoder, zvalidation[:, :rank]), validation).mean()
            oracle_risk[i, j] = weights @ squared_errors(decode(decoder, zquery[:, :rank]), query)
            finer_risk[i, j] = finer_weights @ squared_errors(decode(decoder, zfiner[:, :rank]), finer)
        fits[j] = (ztrain, zvalidation, zquery)
    selected = np.unravel_index(np.argmin(validation_risk), validation_risk.shape)
    oracle = np.unravel_index(np.argmin(oracle_risk), oracle_risk.shape)

    # Compare ranks at the selected bandwidth; never select on the population risk.
    i, j = selected
    ztrain, zvalidation, zquery = fits[j]
    report = dict(seed=seed, training_size=len(train), validation_size=len(validation),
                  bandwidths=bandwidths.tolist(), ranks=ranks.tolist(),
                  validation_risk=validation_risk.tolist(), oracle_risk=oracle_risk.tolist(),
                  selected=dict(h=float(bandwidths[j]), rank=int(ranks[i]),
                                validation_risk=float(validation_risk[i, j]),
                                population_risk=float(oracle_risk[i, j])),
                  oracle=dict(h=float(bandwidths[oracle[1]]), rank=int(ranks[oracle[0]]),
                              population_risk=float(oracle_risk[oracle])),
                  max_solver_residual=float(max(residuals)),
                  oracle_refinement_max_difference=float(np.max(np.abs(oracle_risk-finer_risk))))
    arrays = dict(selection_train=train, selection_validation=validation, selection_query=query,
                  selection_weights=weights, selection_validation_risk=validation_risk,
                  selection_oracle_risk=oracle_risk, query_group=groups)
    for rank in (2, 3):
        decoder = fit_decoder(ztrain[:, :rank], train)
        predicted = decode(decoder, zvalidation[:, :rank])
        arrays[f"prediction_{rank}"] = predicted
        arrays[f"error_{rank}"] = np.linalg.norm(predicted-validation, axis=1)
        arrays[f"feature_{rank}"] = (zquery[:, :rank]-decoder["mean"]) @ decoder["whitening"]
        report[f"mse_{rank}"] = float(squared_errors(predicted, validation).mean())
    report["relative_mse_drop"] = 1-report["mse_3"]/report["mse_2"]
    # The generating arc is used only to color the displays.
    for name, points in (("train", train), ("validation", validation)):
        arrays[name+"_group"] = np.sign(points[:, 1]-.7*points[:, 0]**2).astype(int)
    return report, arrays


def verify(report, data):
    assert report["selected"]["h"] == 1.2 and report["selected"]["rank"] == 3
    assert report["max_solver_residual"] < 1.e-12
    assert report["oracle_refinement_max_difference"] < 1.e-5
    for rank in (2, 3):
        e = data[f"error_{rank}"]
        assert e.shape == (240,)
        np.testing.assert_allclose(np.mean(e**2), data["selection_validation_risk"][rank-1, -1],
                                   atol=1.e-13, rtol=0)
        print(f"r={rank}, validation MSE={np.mean(e**2):.10f}, max distance={max(e):.6f}")
    print(f"Relative reduction = {report['relative_mse_drop']:.4%}")


W, H = 334, 403
NAVY, INK = "#15365C", "#233C50"
BLACK = "#111B25"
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


ARCS = [(-1, BLUE), (1, AMBER)]


def horizontal(ax):
    ax.set_xlim(-1.08, 1.08)
    ax.set_xticks([-1, -.5, 0, .5, 1], ["\u22121", "\u22120.5", "0", "0.5", "1"])


def plane(ax, data, rank=None):
    horizontal(ax)
    ax.set_ylim(-.66, 1.36)
    ax.set_yticks([-.5, 0, .5, 1], ["\u22120.5", "0", "0.5", "1"])
    ax.set_aspect("equal")
    if rank is None:
        x, g = data["selection_train"], data["train_group"]
        ax.set(xlabel="Observed x", ylabel="Observed y")
    else:
        x, g = data[f"prediction_{rank}"], data["validation_group"]
        ax.set(xlabel="Reconstructed x", ylabel="Reconstructed y")
    for group, color in ARCS:
        ax.scatter(*x[g == group].T, color=color, s=12.4 if rank is None else 10.,
                   edgecolors="white", linewidths=.31, zorder=2)
        if rank is not None:
            nodes = np.linspace(-1., 1., 501)
            ax.plot(*arcs(nodes,group).T, color=BLACK, ls=DASH, lw=.84, zorder=3)


def representation(ax, data, azimuth=-114., elevation=73.):
    # An orthographic view of the three training-whitened spectral features.
    az, el = np.deg2rad([azimuth, elevation])
    basis = np.array([[-np.sin(az), np.cos(az), 0.],
                      [-np.cos(az)*np.sin(el), -np.sin(az)*np.sin(el), np.cos(el)],
                      [np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)]])
    z = data["feature_3"].copy()
    # A consistent sign convention for display only, independent of the arc labels.
    x, y = data["selection_query"].T
    signs = np.sign((z*np.column_stack((y, -x, x*y))).sum(axis=0))
    projected = (z*signs) @ basis.T
    xy = projected[:, :2]
    xy -= (xy.min(axis=0)+xy.max(axis=0))/2
    xy *= min(104./np.ptp(xy[:,0]), 105./np.ptp(xy[:,1]))
    xy += [55., 55.]
    depth = (projected[:,2]-projected[:,2].min())/np.ptp(projected[:,2])
    paths, shades, widths, layer = [], [], [], []
    for group, color in ARCS:
        mask = data["query_group"] == group
        points, d = xy[mask], depth[mask]
        for p, q, w in zip(points[:-1], points[1:], (d[:-1]+d[1:])/2):
            paths.append([p, q])
            shades.append(np.array(to_rgb(color))*(.76+.24*w)+.24*(1-w))
            widths.append(1.7+1.4*w)
            layer.append(w)
    order = np.argsort(layer)
    ax.add_collection(LineCollection(np.array(paths)[order], colors=np.array(shades)[order],
                                     linewidths=np.array(widths)[order], capstyle="round"))
    origin = np.array([98., 17.5])
    for j, vec in enumerate(basis[:2].T):
        ax.annotate("", xy=origin+14.*vec, xytext=origin,
                    arrowprops=dict(arrowstyle="-|>", lw=.72, color="#59768A",
                                    mutation_scale=5.8, shrinkA=0, shrinkB=0))
        pos = origin+14.*vec+5.5*vec/np.linalg.norm(vec)
        if j == 2:
            pos += [3.2, .6]
        ax.text(*pos, rf"$z_{j+1}$", color=INK, fontsize=7.4, ha="center", va="center")
    ax.set(xlim=(0., 119.), ylim=(0., 111.), aspect="equal")
    ax.set_axis_off()


def strip(ax, data, rank):
    horizontal(ax)
    ax.set(ylim=(-.009, .16), xlabel="Observed x", ylabel="Error")
    ax.set_yticks([0., .075, .15], ["0", "0.075", "0.15"])
    ax.tick_params(axis="y", labelsize=6.6)
    ax.grid(axis="y", color="#DAE5EA", lw=.5)
    for group, color in ARCS:
        mask = data["validation_group"] == group
        ax.scatter(data["selection_validation"][mask,0], data[f"error_{rank}"][mask],
                   color=color, s=4.5, lw=.12, ec="white", zorder=2)


def draw(report, data):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    left, right, width = 37., 202., 119.
    title(fig, left+width/2, 393.5, r"(a)  Training sample: $n=240$")
    title(fig, right+width/2, 393.5, "(b)  Selected features")
    fig.text((right+width/2)/W, 380./H, r"$h=1.2,\quad r=3$", ha="center", va="center",
             color=INK, fontsize=8.)
    a = box(fig, left, 266., width, 111.4)
    b = box(fig, right, 262., width, 111.4)
    plane(a, data)
    representation(b, data)
    for x0, rank, letter in [(left, 2, "c"), (right, 3, "d")]:
        title(fig, x0+width/2, 232., rf"({letter})  Reconstruction: $r={rank}$")
        fig.text((x0+width/2)/W, 218./H, f"Validation MSE = {report[f'mse_{rank}']:.6f}",
                 color=INK, ha="center", va="center", fontsize=7.55)
        plane(box(fig, x0, 98., width, 111.4), data, rank)
        strip(box(fig, x0, 40., width, 30.5), data, rank)
    key = fig.legend(handles=[Line2D([], [], color=color, ls="none", marker="o", ms=5.,
                                     markeredgewidth=0., label=label)
                              for color, label in [(BLUE, "Lower arc"), (AMBER, "Upper arc")]]
                      +[Line2D([], [], color=BLACK, lw=.84, ls=DASH, label="True curves")],
                     ncol=3, loc="center", bbox_to_anchor=(.5, 7.2/H), fontsize=7.65,
                     handlelength=2., columnspacing=1.95, borderpad=0., handletextpad=.55)
    for ax in fig.axes:
        if ax.axison:
            for tick in ax.get_xticklabels()+ax.get_yticklabels():
                tick.set_weight("bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts)+list(key.get_texts())+list(b.texts)
    for ax in fig.axes:
        if ax.axison:
            labels.extend([ax.xaxis.label, ax.yaxis.label])
            labels.extend(ax.get_xticklabels()+ax.get_yticklabels())
    checked = []
    for item in labels:
        if not item.get_visible() or not item.get_text():
            continue
        rect = item.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        if not (0 < rect.x0 < rect.x1 < 1 and 0 < rect.y0 < rect.y1 < 1):
            print("Check edge:", item.get_text(), rect)
        for prev, name in checked:
            if rect.overlaps(prev):
                print("Check overlap:", item.get_text(), name)
        checked.append((rect, item.get_text()))
    return fig


def write_tables(folder, info, data):
    # Rows in both reconstructions refer to the same validation observations.
    with (folder / "reconstructions.csv").open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["arc", "x", "y", "x_r2", "y_r2", "error_r2", "x_r3", "y_r3", "error_r3"])
        for i, xy in enumerate(data["selection_validation"]):
            rows.writerow([data["validation_group"][i], *xy, *data["prediction_2"][i],
                           data["error_2"][i], *data["prediction_3"][i], data["error_3"][i]])
    with (folder / "candidates.csv").open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["h", "r", "validation_mse", "population_mse", "selected"])
        best = info["selected"]
        for i, r in enumerate(info["ranks"]):
            for j, h in enumerate(info["bandwidths"]):
                rows.writerow([h, r, info["validation_risk"][i][j], info["oracle_risk"][i][j],
                               int(h == best["h"] and r == best["rank"])])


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
    pdf = out / "finite_sample_selection_embedding.pdf"
    info, data = selection_example()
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
    np.savez_compressed(out / "data/selection.npz", **data)
    (out / "data/selection.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
