"""Figure 14.10: PBMC 3k, PCA through Laplacian eigenmaps."""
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
from matplotlib.patches import Rectangle
import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.io import mmread
from scipy.stats import spearmanr
import hashlib
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "pbmc_comparison_10.npz"
STEM = "comparison_pbmc_embeddings_1"
SEED = 20261022
METHODS = ("PCA", "CMDS", "Isomap", "LLE", "LE")
NAVY, INK, TEAL = "#17365D", "#30485C", "#007C83"
SLATE, GRID = "#7790A5", "#DEE7ED"
WIDTH, HEIGHT = 334, 266
TITLES = {"CMDS":"Classical MDS", "LE":"Laplacian eigenmaps", "DM":"Diffusion maps",
          "HLLE":"Hessian LLE"}
STYLE = {"font.family":"DejaVu Sans","mathtext.fontset":"dejavusans","pdf.fonttype":42,
         "font.size":8, "text.color":INK, "axes.labelcolor":INK,
         "axes.labelweight":"bold","xtick.color":INK,"ytick.color":INK}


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


def preprocess(folder, matrix_hash):
    """Optionally repeat the common preprocessing on the original 10x matrix."""
    folder = Path(folder)
    matrix = folder / "matrix.mtx"
    if hashlib.sha256(matrix.read_bytes()).hexdigest() != matrix_hash:
        raise ValueError("Use the original PBMC 3k filtered hg19 matrix; see DATA_SOURCE.txt.")
    counts = mmread(matrix).tocsr().T.tocsr().astype(float)
    genes = np.loadtxt(folder / "genes.tsv", dtype=str, delimiter="\t")
    library = np.asarray(counts.sum(axis=1)).ravel()
    selected = np.sort(np.random.default_rng(SEED).choice(
        np.flatnonzero(library > 0), 1200, replace=False))
    sample = counts[selected].multiply((10000 / library[selected])[:, None]).tocsr()
    sample.data = np.log1p(sample.data)
    mean = np.asarray(sample.mean(axis=0)).ravel()
    variance = np.asarray(sample.power(2).mean(axis=0)).ravel() - mean**2
    chosen = np.argsort(-variance, kind="stable")[:2000]
    marker, = np.flatnonzero(genes[:,1]=="CD3D")
    if marker not in chosen:
        raise ValueError("Unexpected gene selection; check genes.tsv.")
    cd = sample[:,marker].toarray().ravel()
    x = PCA(n_components=30,svd_solver="full",whiten=False).fit_transform(sample[:,chosen].toarray())
    return selected,x,cd


def geometry(points):
    """Distances in condensed order and one-based ranks (self last, stable ties)."""
    d = pdist(points)
    matrix = squareform(d)
    np.fill_diagonal(matrix,np.inf)
    order = np.argsort(matrix,axis=1,kind="stable")
    rank = np.empty_like(order,dtype=np.int32)
    rank[np.arange(len(order))[:,None],order] = np.arange(1,len(order)+1)
    return d,rank


def scores(ref, y, k=10):
    d, a = ref
    dy, b = geometry(y)
    n = len(y)
    norm = n*k*(2*n-3*k-1)
    hits = ((a<=k)&(b<=k)).sum(axis=1)
    return dict(T10=float(1-2*(a[(b<=k)&(a>k)]-k).sum()/norm),
                C10=float(1-2*(b[(a<=k)&(b>k)]-k).sum()/norm),
                Q10=float(hits.sum()/(k*n)),rho_D=float(spearmanr(d,dy).statistic),
                counts=np.bincount(hits,minlength=k+1).tolist())


def load(recompute=False, counts_dir=None):
    with np.load(DATA,allow_pickle=False) as data:
        idx, x, cd = data["indices"], data["x"], data["cd3d"]
        matrix_hash = data["matrix_sha256"].item()
        coords = {m:data[m] for m in METHODS}
    with threadpool_limits(limits=1):
        if counts_dir is not None:
            selected,x,cd = preprocess(counts_dir,matrix_hash)
            np.testing.assert_array_equal(idx,selected)
        if recompute or counts_dir is not None:
            coords = fit(x,q=24)
    if x.shape!=(1200,30) or cd.shape!=(1200,) or not np.isfinite(x).all():
        raise ValueError("Expected 1,200 CD3D measurements and 30 scores per cell.")
    ref = geometry(x)
    metrics = {m:scores(ref,y) for m,y in coords.items()}
    report = dict(figure="14.10",n=len(idx),q=24,fit_seed=0,selection_seed=SEED,
                  zero_cd3d=int((cd==0).sum()),matrix_sha256=matrix_hash,
                  marker_in_selected_features=True,metrics=metrics)
    arrays = dict(indices=idx, x=x, cd3d=cd, matrix_sha256=matrix_hash, **coords)
    counts = {m:v["counts"] for m,v in metrics.items()}
    return (cd,coords,counts), report, arrays


def axes(fig,x,y,w,h):
    return fig.add_axes([x/WIDTH,y/HEIGHT,w/WIDTH,h/HEIGHT])


def label(fig,x,y,text,size=8.5,color=NAVY,**kw):
    return fig.text(x/WIDTH,y/HEIGHT,text,ha="center",va="center",weight="bold",
                    color=color,fontsize=size,**kw)


def chart(fig,x,y,cd,counts):
    ax = axes(fig,x-27,y+18,77,60)
    ax.spines[["top","right"]].set_visible(False)
    for edge in ("bottom","left"):
        ax.spines[edge].set(color=SLATE,linewidth=.6)
    ax.grid(axis="y",color=GRID,linewidth=.42)
    ax.set_axisbelow(True)
    ax.tick_params(size=1.7,width=.55,pad=1.7,labelsize=6.55)
    bins = np.arange(1.,5.51,.25)
    hist,_ = np.histogram(cd[cd>0],bins)
    zeros = np.count_nonzero(cd==0)
    assert hist.sum()+zeros == len(cd)
    ax.bar(0,zeros,width=.32,color=plt.get_cmap("viridis")(0.),zorder=3)
    ax.bar(bins[:-1]+.125,hist,width=.22,color=TEAL,zorder=3)
    ax.set(xlim=(-.33,5.34),ylim=(0,620),xticks=range(6),yticks=[0,200,400,600])
    ax.text(.18,.86,"Zero counts",size=6.5,weight="bold",color=NAVY,
            transform=ax.transAxes,va="center")
    ax.text(.18,.69,f"{zeros} ({zeros/len(cd):.1%})",size=6.35,weight="bold",
            transform=ax.transAxes,va="center")
    label(fig,x+8,y-0.3,"Log-normalized expression",6.5,INK)
    ax.set_ylabel("Cells",fontsize=6.85,labelpad=1.3)
    plt.setp(ax.get_xticklabels()+ax.get_yticklabels(), weight="bold")


# Bounds in the original fitted coordinates; the full map always shows every cell.
DETAIL = {
    "LLE":  (-.572,.190,.26,.37),
    "LE":   (-.141,-.521,.060,.09),
}


def cloud(ax,pos,c,sz):
    ax.scatter(*pos.T,facecolors=c,s=sz,edgecolors="none",alpha=.84,linewidths=0)


def scatter(fig,x,y,pts,colors,m):
    w,h = 102.,83.
    ax = axes(fig,x-w/2,y,w,h)
    ax.set(xlim=(0,w),ylim=(0,h))
    ax.set_axis_off()
    center = (pts.min(0)+pts.max(0))/2
    if m not in DETAIL:
        unit = max(np.ptp(pts,axis=0)/[w-5,h-5])
        cloud(ax,(pts-center)/unit+[w/2,h/2],colors,3.2)
        return
    # Reserve separate space for the enlarged region. Both views preserve aspect.
    cx,cy,dx,dy=DETAIL[m]
    # Eigenvector signs can change in an independent refit. If the
    # archived window is empty, show the full map alone.
    if not (np.abs(pts-[cx,cy])<=[dx/2,dy/2]).all(1).any():
        cloud(ax,(pts-center)/max(np.ptp(pts,axis=0)/[w-5,h-5])+[w/2,h/2],colors,3.2)
        return
    pitch = max(dx/51,dy/62)
    bw,bh = dx/pitch, dy/pitch
    fullw=43
    unit = max(np.ptp(pts,axis=0)/[fullw-6,h-9])
    org = np.array([fullw/2,h/2])
    loc = (pts-center)/unit+org
    cloud(ax,loc,colors,3.65)
    focus = np.array([cx,cy])
    boxsize = np.array([dx,dy])/unit
    target = (focus-center)/unit+org
    marked = (np.abs(pts-focus)<=[dx/2,dy/2]).all(1)
    count=int(marked.sum())
    zoom = unit / pitch
    xx=76-bw/2
    yy=41-bh/2
    # A locator square is visible even if the true crop is smaller than a marker.
    extent = np.maximum(boxsize,4.1)
    ax.add_patch(Rectangle(target-extent/2,*extent,lw=.7,ec=NAVY,fc="none",clip_on=False))
    ax.plot([target[0]+extent[0]/2,xx],[target[1],41+bh*.32 if m=="LLE" else 41],lw=.55,
            color=SLATE,zorder=0,dashes=(2.25,1.6))
    inset=axes(fig,x-w/2+xx,y+yy,bw,bh)
    inset.set(xlim=(cx-dx/2,cx+dx/2),ylim=(cy-dy/2,cy+dy/2))
    inset.set_xticks([])
    inset.set_yticks([])
    for edge in inset.spines.values():
        edge.set(linewidth=.62,color=SLATE)
    cloud(inset,pts[marked],colors[marked],2.4)
    factor = f"{zoom:,.0f}" if zoom>=10 else f"{zoom:.1f}"
    label(fig,x+25,y+yy+bh+5.7,f"{factor}\N{MULTIPLICATION SIGN}",6.75,INK)
    label(fig,x+25,y+yy-6.6,f"{count} cells",6.4,INK)
    return {"center":[cx,cy],"width":dx,"height":dy,"points":count,"magnification":float(zoom)}


def draw(cd,coords,counts):
    fig = plt.figure(figsize=(WIDTH/72,HEIGHT/72),facecolor="white")
    norm=plt.Normalize(cd.min(),cd.max())
    colors=plt.get_cmap("viridis")(norm(cd))
    titles=[]
    windows={}
    for j,m in enumerate([None,*METHODS]):
        row,col = divmod(j,3)
        x,y = 56+111*col, 159-111*row
        title = TITLES.get(m,m) if m else "CD3D expression"
        titles.append(label(fig,x,y+96,title,8.05 if m=="LE" else 8.6))
        if m:
            detail=scatter(fig,x,y,coords[m],colors,m)
            if detail:
                windows[m]=detail
        else:
            chart(fig,x,y,cd,counts)
    bar_ax=axes(fig,67,28,200,5.8)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap="viridis"),cax=bar_ax,
                    orientation="horizontal",ticks=np.arange(6))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.1,length=1.8,width=.6,pad=1.4,colors=INK)
    plt.setp(cb.ax.get_xticklabels(),weight="bold")
    label(fig,167,6.5,"CD3D: log-normalized expression",7.9,INK)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    assert max(t.get_window_extent(renderer).width*72/fig.dpi for t in titles)<109
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            box=t.get_window_extent(renderer).transformed(fig.transFigure.inverted())
            if not 0<box.x0<box.x1<1 or not 0<box.y0<box.y1<1:
                print("Check label:",t.get_text(),box)
    return fig,windows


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


def main(output_dir="outputs", *, cmyk=False, recompute=False, counts_dir=None):
    out = Path(output_dir)
    if (out/"data").resolve() == DATA.parent:
        raise ValueError("Keep generated files separate from the reference data.")
    (out/"data").mkdir(parents=True,exist_ok=True)
    inputs, report, arrays = load(recompute,counts_dir)
    with plt.rc_context(STYLE):
        fig, report["insets"] = draw(*inputs)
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
    parser.add_argument("--recompute", action="store_true", help="Refit the five embeddings from the supplied 30 PCs.")
    parser.add_argument("--counts-dir", type=Path, help="Refit from a local 10x hg19 folder instead.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    pdf, report = main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute, counts_dir=args.counts_dir)
    print(pdf)
    print(json.dumps(report, indent=2))
