"""Figure 14.8: handwritten digits, PCA through Laplacian eigenmaps."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "digits_comparison_8.npz"
STEM = "comparison_digits_embeddings_1"
SEED = 20261022
METHODS = ("PCA", "CMDS", "Isomap", "LLE", "LE")
NAVY, INK, TEAL = "#17365D", "#30485C", "#007C83"
WIDTH, HEIGHT = 334, 247
TITLES = {"CMDS":"Classical MDS", "LE":"Laplacian eigenmaps", "DM":"Diffusion maps",
          "HLLE":"Hessian LLE"}
PALETTE = np.array(plt.get_cmap("tab10").colors)
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
                     "pdf.fonttype":42, "font.size":8, "text.color":INK}


def classical_mds(distances: np.ndarray, dimension: int = 2) -> np.ndarray:
    """Double-center squared distances and retain positive eigenpairs."""
    distances = np.asarray(distances, dtype=float)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("Distances must be a square matrix.")
    if not np.isfinite(distances).all():
        raise ValueError("MDS requires finite distances; check graph connectivity.")
    if np.any(distances < 0) or not np.allclose(distances, distances.T):
        raise ValueError("Distances must be nonnegative and symmetric.")
    if not np.allclose(np.diag(distances), 0):
        raise ValueError("Distance diagonals must be zero.")
    n = len(distances)
    if not 1 <= dimension < n:
        raise ValueError("Output dimension must lie between 1 and n-1.")
    squared = distances**2
    row_means = squared.mean(axis=1, keepdims=True)
    gram = -0.5 * (squared - row_means - row_means.T + squared.mean())
    eigenvalues, eigenvectors = eigh(
        gram, subset_by_index=(n - dimension, n - 1), driver="evr"
    )
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    tolerance = np.finfo(float).eps * n * max(1.0, np.abs(eigenvalues).max())
    eigenvalues = np.where(eigenvalues > tolerance, eigenvalues, 0.0)
    return eigenvectors * np.sqrt(eigenvalues)


def centered_basis(n: int) -> np.ndarray:
    """An orthonormal basis of 1-perp, via a deterministic Householder map."""
    if n < 2:
        raise ValueError("At least two observations are required.")
    direction = np.ones(n) / np.sqrt(n)
    direction[0] += 1
    direction /= np.linalg.norm(direction)
    return np.eye(n)[:, 1:] - 2 * direction[:, None] * direction[1:][None, :]


def reconstruction_weights(
    points: np.ndarray, k: int, alpha: float = 1e-3
) -> tuple[csr_matrix, np.ndarray]:
    """Solve each constrained ridge problem with rho_i=alpha*trace(C_i)."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Input must be a finite n by p matrix with n >= 3.")
    n = len(points)
    if not isinstance(k, (int, np.integer)) or not 1 <= k < n:
        raise ValueError("k must be an integer between 1 and n-1.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be strictly positive.")
    distances = squareform(pdist(points))
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]
    weights = np.empty((n, k))
    for i in range(n):
        offsets = (points[neighbors[i]] - points[i]).T
        gram = offsets.T @ offsets
        scale = np.trace(gram)
        if scale <= 0:
            raise ValueError("A neighborhood has zero spread; consolidate duplicate points.")
        regularized = gram + alpha * scale * np.eye(k)
        unnormalized = solve(regularized, np.ones(k), assume_a="pos")
        weights[i] = unnormalized / unnormalized.sum()
    matrix = csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(n), k), neighbors.ravel())),
        shape=(n, n),
    )
    return matrix, neighbors


def embedding_from_weights(weights: csr_matrix, dimension: int = 2) -> dict:
    """Minimize the LLE loss in 1-perp, keeping any additional zero modes."""
    weights = csr_matrix(weights, dtype=float)
    n = weights.shape[0]
    if weights.shape != (n, n) or not 1 <= dimension < n:
        raise ValueError("Weights must be square and 1 <= dimension < n.")
    if not np.isfinite(weights.data).all():
        raise ValueError("Weights must be finite.")
    if not np.allclose(np.asarray(weights.sum(axis=1)).ravel(), 1, atol=1e-10):
        raise ValueError("Each weight row must sum to one.")
    basis = centered_basis(n)
    residual = eye(n, format="csr") - weights
    reduced_residual = residual @ basis
    reduced = reduced_residual.T @ reduced_residual
    reduced = (reduced + reduced.T) / 2
    count = min(n - 1, dimension + 3)
    values, vectors = eigh(reduced, subset_by_index=(0, count - 1), driver="evr")
    coordinates = np.sqrt(n) * (basis @ vectors[:, :dimension])
    loss = float(np.linalg.norm(residual @ coordinates, "fro")**2 / (n * dimension))
    scale = float(np.linalg.norm(reduced, np.inf))
    numerical_tolerance = 100 * np.finfo(float).eps * max(scale, 1)
    if values.min() < -numerical_tolerance:
        raise ArithmeticError("Negative eigenvalue exceeds roundoff tolerance.")
    return {
        "coordinates": coordinates,
        "centered_eigenvalues": np.maximum(values, 0),
        "loss_per_coordinate": loss,
        "eigenvalue_tolerance": numerical_tolerance,
    }


def reference_bandwidth(points: np.ndarray, neighbor: int = 7) -> float:
    """Median nonself neighbor radius at the specified rank, divided by sqrt(2)."""
    x = np.asarray(points, float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 1 <= neighbor < len(x):
        raise ValueError("Use finite observations and a feasible nonself neighbor rank.")
    distances = squareform(pdist(x))
    np.fill_diagonal(distances, np.inf)
    radius = np.sort(distances, axis=1)[:, neighbor - 1]
    bandwidth = float(np.median(radius) / np.sqrt(2))
    if bandwidth <= 0:
        raise ValueError("Bandwidth reference is zero; inspect duplicated observations.")
    return bandwidth


def fit_affinities(affinities: csr_matrix, dimension: int = 2) -> dict:
    """Solve LE with Y' D Y=vol(G) I and Y' D 1=0 on a connected graph."""
    affinities = csr_matrix(affinities, dtype=float)
    n = affinities.shape[0]
    if affinities.shape != (n, n) or not 1 <= dimension < n:
        raise ValueError("Affinities must be square and 1 <= dimension < n.")
    if not np.isfinite(affinities.data).all() or np.any(affinities.data < 0):
        raise ValueError("Affinities must be finite and nonnegative.")
    if np.any(affinities.diagonal() != 0):
        raise ValueError("Use a zero diagonal; self-affinities change normalization.")
    difference = affinities - affinities.T
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
        raise ValueError("Affinity matrix must be symmetric.")
    affinities = (affinities + affinities.T) * 0.5
    affinities.eliminate_zeros()
    degrees = np.asarray(affinities.sum(axis=1)).ravel()
    if np.any(degrees <= 0):
        raise ValueError("Graph has isolated vertices; inverse degrees are undefined.")
    count = connected_components(affinities, directed=False, return_labels=False)
    if count != 1:
        raise ValueError(f"Graph has {count} components; joint placement is not identified.")
    volume = degrees.sum()
    probabilities = degrees / volume
    inverse_root = degrees**-0.5
    normalized = np.eye(n) - inverse_root[:, None] * affinities.toarray() * inverse_root
    # Householder columns span the orthogonal complement of sqrt(degrees).
    direction = np.sqrt(probabilities)
    direction[0] += 1
    direction /= np.linalg.norm(direction)
    basis = np.eye(n)[:, 1:] - 2 * direction[:, None] * direction[1:][None, :]
    reduced = basis.T @ normalized @ basis
    reduced = (reduced + reduced.T) / 2
    count = min(n - 1, dimension + 3)
    values, vectors = eigh(reduced, subset_by_index=(0, count - 1), driver="evr")
    if values.min() < -1e-10 or values.max() > 2 + 1e-10:
        raise ArithmeticError("Normalized Laplacian spectrum is outside [0,2].")
    values = np.maximum(values, 0)
    coordinates = np.sqrt(volume) * inverse_root[:, None] * (basis @ vectors[:, :dimension])
    laplacian_y = degrees[:, None] * coordinates - affinities @ coordinates
    energy = float(np.sum(coordinates * laplacian_y) / (volume * dimension))
    return {
        "coordinates": coordinates, "degrees": degrees, "probabilities": probabilities,
        "affinities": affinities, "eigenvalues": values,
        "metrics": {
            "n": n, "dimension": dimension, "components": 1,
            "edges": affinities.nnz // 2,
            "degree_min": float(degrees.min()), "degree_max": float(degrees.max()),
            "degree_ratio": float(degrees.max() / degrees.min()),
            "smallest_affinity": float(affinities.data.min()),
            "eigenvalues": values.tolist(), "energy_per_coordinate": energy,
            "weighted_mean_norm": float(np.linalg.norm(probabilities @ coordinates)),
            "weighted_covariance_error": float(np.linalg.norm(
                coordinates.T @ (probabilities[:, None] * coordinates) - np.eye(dimension)
            )),
            "generalized_eigen_residual": float(np.linalg.norm(
                laplacian_y - degrees[:, None] * coordinates * values[:dimension]
            )),
        },
    }


def fit(x, q=24):
    """Fit the five methods to observed coordinates only."""
    distances = squareform(pdist(x))
    selection = distances.copy()
    np.fill_diagonal(selection, np.inf)
    idx = np.argsort(selection, axis=1, kind="stable")[:, :q]
    support = np.zeros_like(distances, dtype=bool)
    support[np.arange(len(x))[:, None], idx] = True
    support |= support.T
    graph = csr_matrix(np.where(support, distances, 0))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected union graph; no graph repair.")
    paths = shortest_path(graph, directed=False, method="D")
    weights, _ = reconstruction_weights(x, q, 1e-3)
    sigma = reference_bandwidth(x, q)
    rows, cols = np.where(support)
    gaussian = np.exp(-0.5 * (distances[support] / sigma)**2)
    affinities = csr_matrix((gaussian, (rows, cols)), shape=distances.shape)
    return {
        "PCA": PCA(n_components=2, svd_solver="full").fit_transform(x),
        "CMDS": classical_mds(distances),
        "Isomap": classical_mds((paths + paths.T) / 2),
        "LLE": embedding_from_weights(weights)["coordinates"],
        "LE": fit_affinities(affinities)["coordinates"],
    }


def ten(y):
    distance = squareform(pdist(y))
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind="stable")[:, :10]


def load(recompute=False):
    digits = load_digits()
    idx = np.sort(np.random.default_rng(SEED).choice(len(digits.data), 1200, replace=False))
    if recompute:
        with threadpool_limits(limits=1):
            x = PCA(n_components=30, svd_solver="full", whiten=False).fit_transform(digits.data[idx]/16.)
            coords = fit(x, q=24)
    else:
        with np.load(DATA, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["indices"], idx)
            x = data["x"]
            coords = {method:data[method] for method in METHODS}
    labels = digits.target[idx]
    before = ten(x)
    report = {"figure":"14.8", "n":len(idx), "seed":SEED, "q":24, "fit_seed":0,
              "neighbor_count":10, "input_dimension":30, "metrics":{}}
    subset = None
    for method in METHODS:
        y = coords[method]
        if y.shape != (len(idx),2) or not np.isfinite(y).all():
            raise ValueError(f"Invalid coordinates for {method}")
        after = ten(y)
        same = labels[after] == labels[:,None]
        # Track membership by observation identity, not by digit class.
        match = (before[:,:,None] == after[:,None,:])
        retained = match.any(axis=2)
        report["metrics"][method] = {
            "A10":float(same.mean()), "Q10":float(retained.mean()),
            "new_same_label_pairs":int((same & ~match.any(axis=1)).sum()),
            "pairs":int(after.size)}
    return (digits.images[idx],labels,coords,subset), report, dict(indices=idx,x=x,**coords)


def axes(fig, x,y,w,h):
    ax = fig.add_axes([x/WIDTH,y/HEIGHT,w/WIDTH,h/HEIGHT])
    ax.set_axis_off()
    return ax


def label(fig, x,y, text, size=8.5, color=NAVY, **kw):
    return fig.text(x/WIDTH, y/HEIGHT, text, ha="center", va="center",
                    color=color, weight="bold", fontsize=size, **kw)


def glyph(fig, image, x,y, size):
    ax = axes(fig,x-size/2,y-size/2,size,size)
    ax.imshow(image, cmap="gray_r", vmin=0,vmax=16,interpolation="nearest")


def examples(fig, x,y, images, labels):
    for d in range(10):
        index = np.flatnonzero(labels==d)[0]
        glyph(fig,images[index],x+20*(d%5-2),y+56-29*(d//5),18.4)


def scatter(fig, x, y, points, colors, method):
    w, h = 104, 84
    ax = axes(fig,x-w/2,y,w,h)
    center = (points.min(0) + points.max(0))/2
    unit = max(np.ptp(points,axis=0)/[w-6,h-6])
    # Isotropic display only: no alignment, rescaling by dimension, or exclusions.
    loc = np.array([w/2,h/2])+(points-center)/unit
    ax.set(xlim=(0,w),ylim=(0,h))
    ax.scatter(*loc.T,s=3.1,facecolors=colors,alpha=.81,edgecolors="none",linewidths=0)
    if method not in ("LE","LTSA","HLLE"):
        return
    cx, cy, span = {"LE":(-.23,-.53,1.02), "LTSA":(.32,-.38,.86),
                    "HLLE":(0.,-.40,.98)}[method]
    offset = np.array([cx,cy])
    length = span/unit
    box = np.array([w/2,h/2])+(offset-center)/unit-length/2
    ax.add_patch(Rectangle(box,length,length,fill=False,lw=.6,edgecolor=NAVY))
    # A detail may occupy blank space only. Never cover a full-range point.
    sides = (43,39,36,33,30,27,24) if method!="HLLE" else (39,36,33,30,27,24)
    candidates = [(1,1),(0,1),(1,0),(0,0)] if method!="LTSA" else [(0,1),(0,0),(1,1),(1,0)]
    for side in sides:
        chosen = None
        for right, top in candidates:
            corner = np.array([(w-side)*right,(h-side-9)*top])
            inside = ((loc>=corner-1.8)&(loc<=corner+[side+1.8,side+10.8])).all(1)
            if not np.any(inside):
                chosen = corner
                break
        if chosen is not None:
            break
    if chosen is None:
        return  # Some new fits have no empty corner; keep the full view.
    xx,yy = chosen
    mag = side/length
    label(fig,x-w/2+xx+side/2,y+yy+side+4.6, f"{mag:.1f}\N{MULTIPLICATION SIGN}", 6.6,INK)
    zoom = axes(fig,x-w/2+xx,y+yy,side,side)
    zoom.set(xlim=(cx-span/2,cx+span/2),ylim=(cy-span/2,cy+span/2))
    zoom.scatter(*points.T,s=1.8,facecolors=colors,alpha=.84,linewidths=0,edgecolors="none")
    zoom.add_patch(Rectangle((0,0),1,1,transform=zoom.transAxes,clip_on=False,
                             fill=False,lw=.6,edgecolor="#678297"))


def draw(images, labels, coords, subset):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
    titles = []
    for j, method in enumerate([None,*METHODS]):
        r,c = divmod(j,3)
        x,y = 56+111*c, 139-110*r
        title = TITLES.get(method,method) if method else "Handwritten digits"
        size = 8.05 if method=="LE" else 8.6
        titles.append(label(fig,x,y+97,title,size))
        if method:
            scatter(fig,x,y,coords[method],PALETTE[labels],method)
        else:
            examples(fig,x,y,images,labels)
    handles = [Line2D([],[],linestyle="none",marker="o",markersize=5.1,
                      markeredgewidth=0,markerfacecolor=c,label=str(d))
               for d,c in enumerate(PALETTE)]
    leg=fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,10.5/HEIGHT),
                   ncol=10,frameon=False,handlelength=.78,handletextpad=.42,columnspacing=1.45,
                   prop={"weight":"bold","size":8.1})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert max(t.get_window_extent(renderer).width*72/fig.dpi for t in titles)<109
    bounds = leg.get_window_extent().transformed(fig.transFigure.inverted())
    assert 0 < bounds.x0 < bounds.x1 < 1
    assert not any(bounds.overlaps(ax.get_position()) for ax in fig.axes)
    return fig


def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
        "-r600", "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
        "-dColorImageFilter=/FlateEncode",
        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
        "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(rgb),
    ], check=True)


def save(fig, output_dir, stem, cmyk=False):
    target = Path(output_dir)
    target.mkdir(exist_ok=True, parents=True)
    pdf = target / (stem + ".pdf")
    fig.savefig(pdf.with_suffix(".png"), dpi=300, facecolor="white")
    if cmyk:
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            rgb = Path(tmp) / "rgb.pdf"
            fig.savefig(rgb, facecolor="white")
            to_cmyk(rgb, pdf)
    else:
        fig.savefig(pdf, facecolor="white")
    return pdf


def main(output_dir="outputs", *, cmyk=False, recompute=False):
    out = Path(output_dir)
    if (out/"data").resolve() == DATA.parent:
        raise ValueError("Keep generated files separate from the reference data.")
    (out/"data").mkdir(parents=True,exist_ok=True)
    inputs, report, arrays = load(recompute)
    with plt.rc_context(STYLE):
        fig = draw(*inputs)
        try:
            path = save(fig,out,STEM,cmyk)
        finally:
            plt.close(fig)
    np.savez_compressed(out/"data"/DATA.name,**arrays)
    (out/"data"/DATA.with_suffix(".json").name).write_text(
        json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return path, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true", help="Rebuild the 30 PCs and refit all five maps.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    pdf, report = main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute)
    print(pdf)
    print(json.dumps(report, indent=2))
