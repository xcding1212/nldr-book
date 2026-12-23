"""Figure 21.1. Normal noise, local-line projection and spectral embeddings."""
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
from scipy.linalg import eigh, svd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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


def align_to(z, reference):
    z, reference = np.asarray(z, float), np.asarray(reference, float)
    if z.shape != reference.shape:
        raise ValueError("Matched configurations of the same shape are required.")
    target = reference-reference.mean(axis=0)
    target /= np.sqrt(np.mean(np.sum(target**2, axis=1)))
    z = z-z.mean(axis=0)
    z /= np.sqrt(np.mean(np.sum(z**2, axis=1)))
    left, _, right = svd(z.T @ target)
    aligned = z @ (left @ right)
    error = float(np.sqrt(np.mean(np.sum((aligned-target)**2, axis=1))))
    return aligned, error


def neighborhood_loss(x, clean, k=12):
    estimated, target = neighbors(x, k), neighbors(clean, k)
    recall = np.array([len(set(a) & set(b))/k for a, b in zip(estimated, target)])
    return float(1-recall.mean())


def tangent_loss(tangent, target):
    # Operator norm of the difference of rank-one orthogonal projectors.
    return float(np.sqrt(np.maximum(0, 1-np.sum(tangent*target, axis=1)**2)).mean())


def circle_noise_sample(n, rng):
    theta = rng.uniform(0, 2*np.pi, n)
    y = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))
    tangent = np.column_stack((-np.sin(theta), np.cos(theta), np.zeros(n)))
    u = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2*np.pi, n)
    normal = np.cos(phi)[:, None]*y
    normal[:, 2] = np.sin(phi)
    return y, tangent, u[:, None]*normal, u[:, None]*tangent, theta


def experiment(seed=21031):
    clean, tangent, normal, _, theta = circle_noise_sample(360, np.random.default_rng(seed))
    noisy = clean + .18 * normal
    projected = local_lines(noisy, 24)[0]
    samples = np.stack([clean, noisy, projected])
    embeddings, scores, reports = [], [], []
    for cloud in samples:
        _, lines, _ = local_lines(cloud, 24)
        w = density_correct(gaussian_graph(cloud, .22), alpha=1)
        z, diagnostic = spectral_coordinates(w)
        aligned, error = align_to(z, clean[:, :2])
        embeddings.append(aligned)
        scores.append([neighborhood_loss(cloud, clean), tangent_loss(lines, tangent), error])
        reports.append(diagnostic)
    info = dict(seed=seed, replicate=1, n=360, sigma=.18, line_neighbors=24,
                evaluation_neighbors=12, bandwidth=.22, alpha=1,
                conditions=["Clean sample", "Normal noise", "Local-line projection"],
                losses=["12-NN loss", "Tangent error", "Embedding loss"],
                scores=scores, spectral=reports)
    data = dict(theta=theta, samples=samples, embeddings=np.stack(embeddings),
                scores=np.asarray(scores))
    return info, data


def verify(info, data):
    clean = data["samples"][0]
    reference = clean[:, :2] - clean[:, :2].mean(axis=0)
    reference /= np.linalg.norm(reference, "fro") / np.sqrt(len(reference))
    target = neighbors(clean, 12)
    for j, (x, z) in enumerate(zip(data["samples"], data["embeddings"])):
        membership = (neighbors(x, 12)[:, :, None] == target[:, None, :]).any(axis=2)
        missing = int((~membership).sum())
        np.testing.assert_allclose(data["scores"][j, 0], missing / membership.size, atol=1.e-14, rtol=0)
        np.testing.assert_allclose(data["scores"][j, 2], np.linalg.norm(z-reference)/np.sqrt(len(z)),
                                   atol=1.e-14, rtol=0)
        assert info["spectral"][j]["solver_residual"] < 1.e-11
        print(f"{info['conditions'][j]}: {missing}/{membership.size} missing; scores={data['scores'][j]}")


W, H = 334, 224
NAVY, INK = "#15365C", "#233C50"
STYLE = {"font.family": "DejaVu Sans", "pdf.fonttype": 42,
         "mathtext.fontset": "dejavusans", "font.size": 8}
ANGLE = LinearSegmentedColormap.from_list(
    "angle", ["#59399A", "#305AB0", "#147FB0", "#00998C", "#379D52",
              "#AFAD26", "#E59615", "#D35933", "#B2316B", "#59399A"], N=1024)


def projected_views(data):
    # Use the same camera for all 3D samples. Rotate all planar displays together
    # so that corresponding clean angles occupy similar positions in both rows.
    az, el = np.deg2rad([35., 28.])
    rotation = np.array([[-np.sin(az), np.cos(az)], [-np.cos(az), -np.sin(az)]])
    view = np.eye(3)
    view[:2, :2] = rotation
    view[1:, :] = np.array([[np.sin(el), np.cos(el)], [-np.cos(el), np.sin(el)]]) @ view[1:, :]
    np.testing.assert_allclose(view @ view.T, np.eye(3), atol=1.e-14)
    return data["samples"] @ view.T, data["embeddings"] @ rotation.T


def draw(info, data):
    fig = plt.figure(figsize=(W/72, H/72), dpi=180, facecolor="white")

    def label(x, y, s, size=8., bold=False, angle=0, align="center", color=INK):
        fig.text(x/W, y/H, s, ha=align, va="center", fontsize=size,
                 rotation=angle, color=color, weight="bold" if bold else "normal")

    def rule(y, width, color):
        fig.add_artist(Line2D([2./W, (W-2.)/W], [y/H]*2, transform=fig.transFigure,
                              color=color, lw=width, solid_capstyle="butt"))

    def points_at(cx, cy, xy, size, colors, depth=None):
        # Display coordinates in typographic points, without axis-dependent stretching.
        position = xy * 39.5 + [cx, cy]
        assert np.max(np.abs(position[:, 0]-cx)) < 48.
        assert np.max(np.abs(position[:, 1]-cy)) < (28. if depth is not None else 45.)
        order = np.arange(len(xy)) if depth is None else np.argsort(depth)
        ax.scatter(*position[order].T, c=colors[order], s=size, lw=.105,
                   edgecolors="white", marker="o", clip_on=True)

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H), aspect="equal")
    ax.set_axis_off()
    top, bottom = projected_views(data)
    colors = ANGLE(data["theta"] / (2*np.pi))
    columns = (82., 181., 280.)
    label(14., 173., "Observations", 7.8, True, 90)
    label(14., 87., "Embedding", 7.8, True, 90)
    for j, cx in enumerate(columns):
        label(cx, 215., info["conditions"][j], 8.35, True, color=NAVY)
        points_at(cx, 173., top[j, :, :2], 5.8, colors, top[j, :, 2])
        points_at(cx, 87., bottom[j], 5.9, colors)

    rule(36., .67, "#8197A7")
    label(2., 26.5, "12-NN loss", 7., True, align="left")
    label(2., 11.5, "Embedding loss", 7., True, align="left")
    for cx, row in zip(columns, data["scores"]):
        label(cx, 26.5, f"{row[0]:.1%}", 8.05, True, color=NAVY)
        label(cx, 11.5, f"{row[2]:.3f}", 8.05, True, color=NAVY)
    rule(2., .52, "#8197A7")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    previous = []
    for item in fig.texts:
        rect = item.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        assert 0 < rect.x0 < rect.x1 < 1 and 0 < rect.y0 < rect.y1 < 1, (item.get_text(), rect)
        for name, other in previous:
            assert not rect.overlaps(other), (item.get_text(), name)
        previous.append((item.get_text(), rect))
    return fig


def write_tables(folder, info, data):
    with (folder / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["condition", "missing", "memberships", "loss_12nn", "tangent_loss", "embedding_loss"])
        total = info["n"] * info["evaluation_neighbors"]
        for name, scores in zip(info["conditions"], data["scores"]):
            rows.writerow([name, round(scores[0] * total), total, *scores])
    with (folder / "coordinates.csv").open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["condition", "point_id", "theta", "x1", "x2", "x3", "z1", "z2"])
        for j, name in enumerate(info["conditions"]):
            for i, (theta, point, aligned) in enumerate(
                    zip(data["theta"], data["samples"][j], data["embeddings"][j])):
                rows.writerow([name, i+1, theta, *point, *aligned])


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
    pdf = out / "noise_circle_embedding.pdf"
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
