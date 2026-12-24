"""Figure 21.3 and Table 21.1: a bridge between two imbalanced circles."""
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
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D


def points(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("A finite point matrix with at least three rows is required.")
    return x


def neighbors(x, k):
    x = points(x)
    if not isinstance(k, (int, np.integer)) or not 1 <= k < len(x):
        raise ValueError("k must be an integer between 1 and n-1.")
    d2 = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(d2, np.inf)
    return np.argsort(d2, axis=1, kind="stable")[:, :k]


def local_lines(x, k=24):
    """One pass, using only the original observed sample; exclude each center."""
    x = points(x)
    index = neighbors(x, k)
    patch = x[index]
    mean = patch.mean(axis=1)
    centered = patch-mean[:, None, :]
    covariance = np.einsum("nki,nkj->nij", centered, centered)/k
    values, vectors = np.linalg.eigh(covariance)
    tangent = vectors[:, :, -1]
    projected = mean+np.sum((x-mean)*tangent, axis=1)[:, None]*tangent
    return projected, tangent, values


def gaussian_graph(x, h=.25, k=None):
    x = points(x)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("A positive finite bandwidth is required.")
    w = np.exp(-cdist(x, x, metric="sqeuclidean")/(2*h*h))
    np.fill_diagonal(w, 0)
    if k is not None:
        index = neighbors(x, k)
        mask = np.zeros((len(x), len(x)), dtype=bool)
        mask[np.arange(len(x))[:, None], index] = True
        w *= mask | mask.T
    return w


def density_correct(w, alpha=1):
    w = np.asarray(w, dtype=float)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or not np.isfinite(w).all():
        raise ValueError("A finite square graph is required.")
    if np.min(w) < 0 or not np.allclose(w, w.T):
        raise ValueError("Weights must be nonnegative and symmetric.")
    q = w.sum(axis=1)
    scale = np.zeros_like(q)
    positive = q > 0
    scale[positive] = q[positive]**(-alpha)
    return w*scale[:, None]*scale[None, :]


def spectral_coordinates(w, rank=2):
    """Right Markov eigenvectors; remove exactly the global constant function.

    Every nonisolated component contributes a constant mode. Component contrasts
    are retained, not silently dropped. A cut through the exact eigenvalue-one
    multiplicity is rejected. Finite nonconstant cutoff gaps are recorded.
    """
    w = np.asarray(w, float)
    if not 1 <= rank < len(w)-1:
        raise ValueError("Rank must leave a following eigenvalue.")
    degree = w.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("Remove isolated vertices explicitly before embedding.")
    components, _ = connected_components(w > 0, directed=False)
    if rank < components-1:
        raise ValueError("Requested coordinates split the constant eigenspace.")
    s = w/np.sqrt(degree[:, None]*degree[None, :])
    stationary = np.sqrt(degree/degree.sum())
    # Deflate the known global mode, rather than dropping an arbitrary eigenvector.
    deflated = s-2*np.outer(stationary, stationary)
    values, vectors = eigh(deflated, subset_by_index=[len(w)-rank-1, len(w)-1])
    values, vectors = values[::-1], vectors[:, ::-1]
    selected = vectors[:, :rank]
    residual = np.linalg.norm(deflated @ selected-selected*values[:rank], "fro")
    coordinates = selected/np.sqrt(degree[:, None])
    coordinates -= coordinates.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum(coordinates**2, axis=1)))
    if rms <= 1e-12:
        raise ValueError("Degenerate coordinate normalization.")
    coordinates /= rms
    return coordinates, dict(components=int(components), eigenvalues=values.tolist(),
                             cutoff_gap=float(values[rank-1]-values[rank]),
                             solver_residual=float(residual))


def sample_angles(n, rng, amplitude=.5):
    accepted = []
    count = 0
    while count < n:
        proposal = rng.uniform(0, 2*np.pi, max(2*(n-count), 20))
        take = proposal[rng.uniform(0, 1+amplitude, len(proposal)) <= 1+amplitude*np.cos(proposal)]
        accepted.append(take)
        count += len(take)
    return np.concatenate(accepted)[:n]


def population_sample(imbalanced, contaminated, rng):
    counts = (300, 60) if imbalanced else (180, 180)
    data, groups = [], []
    for group, (n, center) in enumerate(zip(counts, (-1.7, 1.7))):
        theta = sample_angles(n, rng)
        data.append(np.column_stack((center+np.cos(theta), np.sin(theta))))
        groups.extend([group]*n)
    if contaminated:
        bridge = np.column_stack((np.linspace(-.62, .62, 14), rng.uniform(-.025, .025, 14)))
        data.append(bridge)
        groups.extend([-1]*len(bridge))
    return np.vstack(data), np.asarray(groups)


def tangent_screen(x, w, k=12, angle=35):
    _, tangent, _ = local_lines(x, k)
    displacement = x[:, None, :]-x[None, :, :]
    lengths = np.linalg.norm(displacement, axis=2)
    unit = np.divide(displacement, lengths[:, :, None],
                     out=np.zeros_like(displacement), where=lengths[:, :, None] > 0)
    first = np.abs(np.einsum("ijp,ip->ij", unit, tangent))
    second = np.abs(np.einsum("ijp,jp->ij", unit, tangent))
    keep = (first >= np.cos(np.deg2rad(angle))) & (second >= np.cos(np.deg2rad(angle)))
    return w*keep


def retain_components(w, minimum=20):
    _, labels = connected_components(w > 0, directed=False)
    sizes = np.bincount(labels)
    keep = (sizes[labels] >= minimum) & (w.sum(axis=1) > 0)
    return w[np.ix_(keep, keep)], keep


def graph_rules(x):
    ordinary = gaussian_graph(x, .35, 10)
    corrected = density_correct(ordinary)
    screened, screened_keep = retain_components(tangent_screen(x, corrected), 20)
    d = cdist(x, x)
    degree_keep = ((d < .35) & (d > 0)).sum(axis=1) >= 16
    global_w = corrected[np.ix_(degree_keep, degree_keep)]
    if len(global_w):
        global_w, local_keep = retain_components(global_w, 20)
        index = np.flatnonzero(degree_keep)
        degree_keep[:] = False
        degree_keep[index[local_keep]] = True
    return {"Ordinary": (ordinary, np.ones(len(x), bool)),
            "Density-adjusted": (corrected, np.ones(len(x), bool)),
            "Tangent-screened": (screened, screened_keep),
            "Degree-trimmed": (global_w, degree_keep)}


def graph_metrics(w, keep, groups):
    kept_groups = groups[keep]
    rare_count = np.sum(groups == 1)
    if not len(w):
        return dict(components=0, mixed_components=0, rare_retained=0.,
                    rare_largest_piece=0., rare_stationary_mass=None, outlier_retained=0.)
    components, labels = connected_components(w > 0, directed=False)
    mixed = sum(np.any(kept_groups[labels == i] == 0) and np.any(kept_groups[labels == i] == 1)
                for i in range(components))
    rare_piece = max((np.sum((kept_groups == 1) & (labels == i)) for i in range(components)), default=0)
    degree = w.sum(axis=1)
    outliers = np.sum(groups == -1)
    return dict(components=int(components), mixed_components=int(mixed),
                rare_retained=float(np.sum(kept_groups == 1)/rare_count),
                rare_largest_piece=float(rare_piece/rare_count),
                rare_stationary_mass=float(degree[kept_groups == 1].sum()/degree.sum()) if degree.sum() else None,
                outlier_retained=float(np.sum(kept_groups == -1)/outliers) if outliers else None)


def experiment(seed=21032):
    # The first sample of design 3 (imbalanced with a bridge).
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, 3]))
    x, groups = population_sample(True, True, rng)
    rules = graph_rules(x)
    info = dict(seed=seed, repetition=0, scenario=3, names=list(rules), metrics={},
                diagnostics={}, counts={}, n=int(len(x)))
    data = dict(x=x, groups=groups)
    for j, (name, (w, keep)) in enumerate(rules.items()):
        z, diagnostics = spectral_coordinates(w)
        # Plot signs only; no alignment or class-dependent axis choices.
        for k in range(z.shape[1]):
            if z[np.argmax(np.abs(z[:, k])), k] < 0:
                z[:, k] *= -1
        info["diagnostics"][name] = diagnostics
        info["metrics"][name] = graph_metrics(w, keep, groups)
        info["counts"][name] = [int(np.sum(keep & (groups == g))) for g in (0, 1, -1)]
        data[f"mask_{j}"] = keep
        data[f"weights_{j}"] = w
        data[f"embedding_{j}"] = z
    return info, data


def verify(info, data):
    groups = data["groups"]
    np.testing.assert_array_equal(data["weights_0"] > 0, data["weights_1"] > 0)
    for j, name in enumerate(info["names"]):
        w, keep, z = (data[f"{field}_{j}"] for field in ("weights", "mask", "embedding"))
        assert w.shape == (keep.sum(), keep.sum()) and z.shape == (keep.sum(), 2)
        np.testing.assert_allclose(w, w.T, atol=1e-12)
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(np.mean((z**2).sum(axis=1)), 1., atol=1e-12)
        diag = info["diagnostics"][name]
        assert diag["solver_residual"] < 1.e-10 and diag["cutoff_gap"] > 1.e-12
        g = groups[keep]
        d = w.sum(axis=1)
        metrics = info["metrics"][name]
        np.testing.assert_allclose(metrics["rare_stationary_mass"], d[g==1].sum()/d.sum())
        assert metrics["components"] == diag["components"]


W, H = 334, 155
NAVY, INK = "#15365C", "#233C50"
BLUE, GOLD, RED, GRAY = "#24689F", "#DE8B13", "#C43F36", "#88949E"
STYLE = {"font.family":"DejaVu Sans", "pdf.fonttype":42,
         "mathtext.fontset":"dejavusans", "font.size":8}
SERIES = [(0, BLUE, "o", "Majority"), (1, GOLD, "D", "Rare"),
          (-1, RED, "o", "Bridge")]


def check_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    previous = []
    for item in [*fig.texts, *fig.legends]:
        rect = item.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        name = item.get_text() if hasattr(item, "get_text") else "Legend"
        if not (0 < rect.x0 < rect.x1 < 1 and 0 < rect.y0 < rect.y1 < 1):
            print("Check edge:", name, rect)
        for label, other in previous:
            if rect.overlaps(other):
                print("Check overlap:", name, label)
        previous.append((name,rect))


def draw(info, data):
    fig = plt.figure(figsize=(W/72, H/72), dpi=180, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H), aspect="equal")
    ax.set_axis_off()

    def title(x, y, text, rotation=0, size=7.42):
        fig.text(x/W, y/H, text, ha="center", va="center", weight="bold",
                 fontsize=size, rotation=rotation, color=INK if rotation else NAVY)

    def cloud(pos, groups, sizes):
        for i, (g, color, marker, _) in enumerate(SERIES):
            pts = pos[groups == g]
            if len(pts):
                ax.scatter(*pts.T, s=sizes[i], c=color, marker=marker,
                           lw=.12, edgecolors="white", zorder=4+i)

    title(7.5, 119.5, "Graph", 90, 7.65)
    title(7.5, 59., "Embedding", 90, 7.65)
    for j, name in enumerate(info["names"]):
        cx = 54.8 + 79.1*j
        title(cx, 146.7, name)
        w, keep, z = (data[f"{field}_{j}"] for field in ("weights", "mask", "embedding"))
        g = data["groups"][keep]
        xy = data["x"]*12.95 + [cx, 119.5]
        edges = np.column_stack(np.nonzero(np.triu(w > 0, 1)))
        ax.add_collection(LineCollection(xy[keep][edges], colors="#C0CDD4",
                                         linewidths=.22, zorder=1))
        if np.any(~keep):
            ax.scatter(*xy[~keep].T, marker="x", color=GRAY, s=4.6,
                       linewidths=.53, zorder=2)
        cloud(xy[keep], g, [2.25, 3.95, 3.45])

        # Fit each display with one scale for both axes. Keep all points, including ties.
        spans = np.ptp(z, axis=0)
        center = .5*(z.min(axis=0)+z.max(axis=0))
        pos = (z-center)*min(67./spans[0], 62./spans[1])+[cx, 59.]
        if name == "Tangent-screened":
            # Coincident points are not jittered. Show the two groups at their actual location.
            _, component = connected_components(w > 0, directed=False)
            rare = component == component[g == 1][0]
            assert np.array_equal(rare, g != 0)
            assert np.max(np.ptp(pos[rare], axis=0)) < .001
            cloud(pos, g, [2.65, 24., 6.3])
            px, py = pos[rare].mean(axis=0)
            ax.plot([px-7., px-2.], [py+12., py+3.6], lw=.62, color="#718696")
            label = f"{np.sum(g == 1)} rare\n+ {np.sum(g == -1)} bridge"
            fig.text((px-11.)/W, (py+21.6)/H, label, color=INK, fontsize=7.,
                     ha="center", va="center", linespacing=1.15)
        else:
            cloud(pos, g, [2.65, 6.75, 3.9])

    handles = [Line2D([], [], color=color, marker=marker, markersize=4.8,
                      ls="none", mew=0, label=text)
               for _, color, marker, text in SERIES]
    handles.append(Line2D([], [], color=GRAY, marker="x", markersize=5.,
                          ls="none", mew=1., label="Removed"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.52, 8.7/H),
               ncol=4, frameon=False, fontsize=7.65, labelcolor=INK, borderpad=0,
               columnspacing=2.75, handletextpad=.5, handlelength=1.)
    check_layout(fig)
    return fig


def write_tables(folder, info, data):
    """Keep every original point ID, even when a rule drops the point."""
    groups, x = data["groups"], data["x"]
    names = {g: label for g, _, _, label in SERIES}
    totals = [int(np.sum(groups == g)) for g in (0, 1, -1)]
    with (folder / "graph_summary.csv").open("w", encoding="utf-8", newline="") as table, \
         (folder / "coordinates.csv").open("w", encoding="utf-8", newline="") as points_file:
        summary = csv.writer(table, lineterminator="\n")
        points_csv = csv.writer(points_file, lineterminator="\n")
        summary.writerow(["rule", "components", "mixed_components",
                          "majority_kept", "rare_kept", "bridge_kept",
                          "majority_total", "rare_total", "bridge_total", "rare_degree_share"])
        points_csv.writerow(["rule", "point_id", "group", "x", "y", "retained",
                             "component", "degree", "coordinate_1", "coordinate_2"])
        for j, rule in enumerate(info["names"]):
            metrics = info["metrics"][rule]
            summary.writerow([rule, metrics["components"], metrics["mixed_components"],
                              *info["counts"][rule], *totals, metrics["rare_stationary_mass"]])
            keep = data[f"mask_{j}"]
            w, z = data[f"weights_{j}"], data[f"embedding_{j}"]
            _, labels = connected_components(w > 0, directed=False)
            degree = w.sum(axis=1)
            retained_index = np.cumsum(keep)-1
            for i, group in enumerate(groups):
                k = retained_index[i]
                fitted = [labels[k]+1, degree[k], *z[k]] if keep[i] else [""]*4
                points_csv.writerow([rule, i+1, names[group], *x[i], int(keep[i]), *fitted])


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
    pdf = out / "noise_population_embedding.pdf"
    info, data = experiment()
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
    np.savez_compressed(out / "data/bridge.npz", **data)
    (out / "data/bridge.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
