"""Figure 20.3. Validation and population risks on the same candidate grid."""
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
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator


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
    validation_loss = np.empty((*validation_risk.shape, len(validation)))
    query_loss = np.empty((*validation_risk.shape, len(query)))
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
            validation_loss[i, j] = squared_errors(decode(decoder, zvalidation[:, :rank]), validation)
            query_loss[i, j] = squared_errors(decode(decoder, zquery[:, :rank]), query)
            validation_risk[i, j] = validation_loss[i, j].mean()
            oracle_risk[i, j] = weights @ query_loss[i, j]
            finer_risk[i, j] = finer_weights @ squared_errors(decode(decoder, zfiner[:, :rank]), finer)
    selected = np.unravel_index(np.argmin(validation_risk), validation_risk.shape)
    oracle = np.unravel_index(np.argmin(oracle_risk), oracle_risk.shape)

    # Select from validation data alone. The oracle evaluates the same trained rules.
    i, j = selected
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
                  selection_oracle_risk=oracle_risk, query_group=groups,
                  validation_squared_loss=validation_loss, query_squared_loss=query_loss,
                  population_refined=finer_risk, bandwidths=bandwidths, ranks=ranks)
    return report, arrays


def verify(info, data):
    assert info["max_solver_residual"] < 1e-12
    assert info["oracle_refinement_max_difference"] < 1e-5
    np.testing.assert_allclose(data["selection_weights"].sum(), 1., atol=1e-14, rtol=0)
    for name, check in (("validation_risk", data["validation_squared_loss"].mean(axis=-1)),
                        ("oracle_risk", data["query_squared_loss"] @ data["selection_weights"])):
        scores = np.asarray(info[name])
        assert scores.shape == (3, 5) and np.isfinite(scores).all() and (scores > 0).all()
        np.testing.assert_allclose(scores, check, rtol=0, atol=1e-13)
        i, j = np.unravel_index(np.argmin(scores), scores.shape)
        print(f"{name}: h = {info['bandwidths'][j]}, r = {info['ranks'][i]}, MSE = {scores[i, j]:.10f}")


W, H = 334, 195
NAVY, INK = "#15365C", "#233C50"
BLACK = "#142635"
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


CURVES = [
    ("#31699F", "o", (0, (4.3, 2.1))),
    ("#C6660C", "s", (0, (1.2, 1.65))),
    ("#007D78", "^", "-"),
]


def draw(info):
    h = np.asarray(info["bandwidths"])
    ranks = np.asarray(info["ranks"])
    fig = plt.figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
    axes = []
    for x0, label, field in [(37.5, "(a)  Validation risk", "validation_risk"),
                             (197., "(b)  Population risk", "oracle_risk")]:
        width = 126.
        ax = box(fig, x0, 52., width, 120.)
        axes.append(ax)
        title(fig, x0+width/2, 185., label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlim=(.151, 1.425), ylim=(2.42e-4, .66), xlabel=r"Bandwidth $h$")
        if len(axes) == 1:
            ax.set_ylabel("Reconstruction MSE", labelpad=3.3)
        ax.set_xticks(h, [f"{x:.2f}" for x in h])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([.001, .01, .1],
                      [rf"$\mathbf{{10^{{{e}}}}}$" for e in (-3, -2, -1)])
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=[2., 5.]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="minor", length=1.6, color="#78909F", width=.5)
        ax.tick_params(axis="x", pad=2.8, labelsize=6.85)
        for tick in ax.get_xticklabels():
            tick.set_weight("bold")
        ax.grid(axis="y", which="major", color="#D7E1E8", lw=.57)
        values = np.array(info[field])
        for rank, series, (color, marker, line) in zip(ranks, values, CURVES):
            ax.plot(h, series, color=color, lw=1.35, ls=line, marker=marker,
                    ms=4.95 if marker == "^" else 4.45, markeredgewidth=.42,
                    markeredgecolor="white", dash_capstyle="round", label=rf"$r={rank}$")
        i, j = np.unravel_index(np.argmin(values), values.shape)
        ax.plot(h[j], values[i, j], "o", ms=9.25, mfc="none", mec=BLACK, mew=1., zorder=6)
    handles = list(axes[0].lines[:3]) + [
        Line2D([], [], color=BLACK, marker="o", ms=7.1, mfc="none", mew=1.,
               linestyle="none", label="Grid minimum")]
    key = fig.legend(handles=handles, loc="center", ncol=4, fontsize=7.9,
                     bbox_to_anchor=(.53, 9./H), columnspacing=2.1,
                     handletextpad=.59, borderpad=0., handlelength=2.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts) + list(key.get_texts())
    for ax in axes:
        labels.extend([ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()])
    checked = []
    for item in labels:
        name = item.get_text()
        if not item.get_visible() or not name:
            continue
        rect = item.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        assert 0 < rect.x0 < rect.x1 < 1 and 0 < rect.y0 < rect.y1 < 1, (name, rect)
        for prev, text in checked:
            assert not rect.overlaps(prev), (text, name)
        checked.append((rect, name))
    return fig


def write_tables(folder, info, data):
    with (folder / "quadrature.csv").open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["h", "r", "mse_180", "mse_300", "absolute_difference"])
        for i, r in enumerate(info["ranks"]):
            for j, h in enumerate(info["bandwidths"]):
                base = info["oracle_risk"][i][j]
                refined = data["population_refined"][i, j]
                rows.writerow([h, r, base, refined, abs(refined - base)])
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
    pdf = out / "finite_sample_selection.pdf"
    info, data = selection_example()
    verify(info, data)
    with plt.rc_context(STYLE):
        fig = draw(info)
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
