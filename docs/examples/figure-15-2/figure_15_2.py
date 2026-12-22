"""Figure 15.2. Two radius graphs and their global and local errors."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform

SEED = 20261022
RADII = (2.4, 7.0)
NAVY, INK = "#15365C", "#233C50"
TEAL, ORANGE, RED = "#007B7B", "#CE5B0C", "#C82632"
GRID = "#DDE6EC"
W, H = 334, 354
STYLE = {"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
         "pdf.fonttype":42, "axes.labelcolor":INK, "axes.labelweight":"bold",
         "axes.spines.right":False, "axes.spines.top":False,
         "axes.edgecolor":"#78909F", "axes.linewidth":.65,
         "xtick.color":INK, "ytick.color":INK, "axes.axisbelow":True}


def distances(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Use at least three finite observations in a matrix.")
    return squareform(pdist(x))


def tangent_diagnostics(x, a, normals):
    """Center each center-inclusive patch; estimate its leading two-plane.

    Error is the largest principal angle, equivalently the acute angle between
    normals for two-planes in R^3. Coverage uses the *true* tangent plane only
    as a diagnostic; its second/first covariance eigenvalue is not an error bound.
    """
    n = len(x)
    angle = np.full(n, np.nan)
    coverage = np.full(n, np.nan)
    for i in range(n):
        ids = np.r_[i, np.flatnonzero(a[i])]
        patch = x[ids] - x[ids].mean(axis=0)
        eigenvalues, vectors = np.linalg.eigh(patch.T @ patch / len(ids))
        if len(ids) < 3 or eigenvalues[1] <= 1e-12 * max(1.0, eigenvalues[2]):
            continue
        angle[i] = np.degrees(np.arccos(np.clip(abs(vectors[:, 0] @ normals[i]), 0, 1)))
        offsets = x[ids] - x[i]
        tangent = offsets - (offsets @ normals[i])[:, None] * normals[i]
        vals = np.linalg.eigvalsh(tangent.T @ tangent / len(ids))
        coverage[i] = max(vals[1], 0) / vals[2] if vals[2] > 0 else np.nan
    return angle, coverage


def graph_diagnostics(r, a, intrinsic, x, normals, cross=None):
    if np.any(r[a] <= 0):
        raise ValueError("Positive edge lengths required; duplicates need explicit treatment.")
    count = connected_components(csr_matrix(a), directed=False, return_labels=False)
    path = shortest_path(csr_matrix(np.where(a, r, 0)), directed=False)
    angles, coverage = tangent_diagnostics(x, a, normals)
    upper = np.triu(np.ones_like(a), 1).astype(bool)
    finite = upper & np.isfinite(path)
    summary = dict(components=int(count), edges=int(np.count_nonzero(np.triu(a, 1))),
                   cross_fold_edges=0 if cross is None else int(np.count_nonzero(np.triu(a & cross, 1))),
                   connected_pair_fraction=float(finite.sum() / upper.sum()),
                   median_path_ratio=float(np.median(path[finite] / intrinsic[finite])),
                   median_angle=float(np.nanmedian(angles)),
                   p90_angle=float(np.nanpercentile(angles, 90)),
                   invalid_patches=int(np.isnan(angles).sum()),
                   median_coverage=float(np.nanmedian(coverage)))
    return summary, path, angles, coverage


def folded_sample():
    lo, hi = 1.5*np.pi, 3.5*np.pi
    arc = lambda t: .5*(t*np.sqrt(1+t*t) + np.arcsinh(t))
    s = np.linspace(arc(lo), arc(hi), 60)
    t = np.array([brentq(lambda q: arc(q)-value, lo, hi) for value in s])
    tt, hh = np.meshgrid(t, np.linspace(0, 12, 9), indexing="ij")
    ss, _ = np.meshgrid(s-s[0], np.linspace(0, 12, 9), indexing="ij")
    tt, hh, ss = tt.ravel(), hh.ravel(), ss.ravel()
    x = np.column_stack((tt*np.cos(tt), hh, tt*np.sin(tt)))
    normal = np.column_stack((-(np.sin(tt)+tt*np.cos(tt)), np.zeros_like(tt),
                               np.cos(tt)-tt*np.sin(tt)))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return x, np.column_stack((ss, hh)), tt, normal


def study():
    x, z, t, normals = folded_sample()
    r, intrinsic = distances(x), distances(z)
    cross = abs(t[:, None]-t[None, :]) > np.pi
    # The first and last arc positions at the same (middle) height.
    endpoints = np.flatnonzero((z[:, 1] == 6) & np.isin(z[:, 0], [0, z[:, 0].max()]))
    i, j = endpoints
    pairs = np.column_stack(np.triu_indices(len(x), 1))
    pairs = pairs[np.random.default_rng(SEED).choice(len(pairs), 1800, replace=False)]
    results = []
    data = dict(points=x, unrolled=z, parameter=t, true_normals=normals,
                endpoints=endpoints, pairs=pairs, intrinsic_distances=intrinsic[tuple(pairs.T)])
    info = dict(figure="15.2", n=len(x), pair_sampling_seed=SEED, plotted_pairs=len(pairs),
                all_pairs=len(x)*(len(x)-1)//2, endpoints=endpoints.tolist(),
                selected_pair_in_sample=bool(np.any(np.all(pairs==endpoints, axis=1))),
                intrinsic_distance=float(intrinsic[i,j]), radii={})
    for eps, n_cross in zip(RADII, (0, 486)):
        graph = (r <= eps) & (r > 0)
        stats, path, angles, _ = graph_diagnostics(r,graph,intrinsic,x,normals,cross)
        assert stats["components"] == 1 and stats["cross_fold_edges"] == n_cross
        assert len(angles)==540 and np.all(np.isfinite(angles)) and angles.min()>0
        _, pred = shortest_path(csr_matrix(graph*r), directed=False, indices=i, return_predecessors=True)
        route = [j]
        while route[-1] != i:
            prev = pred[route[-1]]
            assert prev >= 0 and len(route)<len(x)
            route.append(prev)
        route = np.array(route[::-1])
        assert graph[route[:-1],route[1:]].all()
        np.testing.assert_allclose(r[route[:-1],route[1:]].sum(),path[i,j],rtol=1.e-12)
        key = "small" if eps == RADII[0] else "large"
        data[key + "_edges"] = np.argwhere(np.triu(graph, 1))
        data[key + "_route"] = route
        data[key + "_angles"] = angles
        data[key + "_distances"] = path[tuple(pairs.T)]
        info["radii"][str(eps)] = dict(stats, hops=len(route)-1,
                                      highlighted_distance=float(path[i,j]))
        results.append(dict(graph=graph, length=path[i,j], route=route, angles=angles,
                            distances=path[tuple(pairs.T)], stats=stats))
    chart = x, cross, intrinsic[tuple(pairs.T)], intrinsic[i,j], results
    return chart, data, info


def project(x):
    # A common orthographic view, tilted to expose the two ends of the sheet.
    spin, tilt = np.deg2rad([19, 26])
    d = np.array([.89,.456])
    d /= np.linalg.norm(d)
    rot = np.array([[np.cos(spin),-np.sin(spin)],[np.sin(spin),np.cos(spin)]])
    plane = x[:,[0,2]] @ rot.T
    offset = (np.cos(tilt)-1)*(plane@d) + np.sin(tilt)*(x[:,1]-6)
    xy = plane + offset[:,None]*d
    mid = (xy.min(axis=0)+xy.max(axis=0))/2
    return (xy-mid)*min(142/np.ptp(xy[:,0]),128/np.ptp(xy[:,1]))


def words(fig, x, y, text, size=8.5, color=NAVY, weight="bold"):
    fig.text(x/W,y/H,text,ha="center",va="center",fontsize=size,
             color=color,weight=weight)


def graph_panel(fig, center, xy, cross, result, k, color):
    eps = RADII[k]
    title = ("(a)" if k==0 else "(b)") + rf"  $\varepsilon = {eps:.1f}$"
    words(fig, center,344,title,9.4)
    ax = fig.add_axes([(center-77)/W,201/H,154/W,136/H],
                      xlim=(-77,77),ylim=(-68,68),aspect="equal")
    ax.set_axis_off()
    graph = result["graph"]
    # Only the edge display is thinned. The paths and angles use all edges.
    for mask, cap, hue, width, alpha in [(~cross,900,"#879BA9",.36,.60),
                                          (cross,120,RED,.48,.60)]:
        edges = np.argwhere(np.triu(graph & mask,1))
        if len(edges)>cap:
            edges = edges[np.linspace(0,len(edges)-1,cap).astype(int)]
        if len(edges):
            ax.add_collection(LineCollection(xy[edges],colors=hue,linewidths=width,
                                             alpha=alpha,zorder=1))
    ax.scatter(*xy.T, s=2.8, c="#55768B", edgecolors="white", linewidths=.14, zorder=2)
    p = xy[result["route"]]
    for width, hue in [(3.35,"white"),(1.95,color)]:
        ax.plot(*p.T,lw=width,color=hue,zorder=4,solid_capstyle="round")
    ax.scatter(*p[[0,-1]].T, s=29, c=NAVY, edgecolors="white", linewidths=.85,zorder=5)
    ax.text(-1,11,"Path length",fontsize=7.2,color=INK,ha="center",va="center")
    ax.text(-1,1,f"{result['length']:.2f}",fontsize=10.2,fontweight="bold",
            color=color,ha="center",va="center")
    count = result["stats"]["cross_fold_edges"]
    words(fig,center,193,f"{count} cross-fold edges",7.65,RED if count else INK)


def axis(fig,left,heading,xlabel,ylabel):
    width=120
    ax=fig.add_axes([left/W,47/H,width/W,width/H])
    words(fig,left+width/2,177.5,heading,8.45)
    ax.set_xlabel(xlabel,fontsize=7.65,labelpad=3.2)
    ax.set_ylabel(ylabel,fontsize=7.65,labelpad=3.1)
    ax.tick_params(axis="both",length=2.1,width=.6,pad=2,labelsize=6.9)
    ax.grid(color=GRID,lw=.43)
    return ax


def plot(data):
    x,cross,ref,target,results=data
    fig=plt.figure(figsize=(W/72,H/72),facecolor="white")
    xy=project(x)
    colors=(TEAL,ORANGE)
    for k,hue in enumerate(colors):
        graph_panel(fig,85+164*k,xy,cross,results[k],k,hue)
    ax=axis(fig,29,"(c)  Graph distances","Intrinsic distance","Graph distance")
    ax.set(xlim=(-1.2,53),ylim=(-1.2,53),xticks=range(0,51,10),yticks=range(0,51,10))
    for k in (1,0):
        result=results[k]
        ax.scatter(ref,result["distances"],s=2.1,color=colors[k],alpha=.44,
                   linewidths=0,zorder=2)
    ax.plot([0,52],[0,52],color="#1E2933",lw=.81,ls=(0,(3,2.6)),zorder=3)
    for hue,r in zip(colors,results):
        ax.scatter(target,r["length"],s=23,c=hue,edgecolors="white",lw=.72,zorder=5)
    bx=axis(fig,204,"(d)  Tangent-plane error",r"Largest principal angle ($^\circ$)",
            "Cumulative proportion")
    bx.set_xscale("log")
    bx.set(xlim=(.01,100),ylim=(-.018,1.035))
    bx.set_xticks([.01,.1,1,10,100],["0.01","0.1","1","10","100"])
    bx.set_yticks([0,.25,.5,.75,1],["0","0.25","0.50","0.75","1"])
    bx.minorticks_off()
    bx.axhline(.5,color="#8CA0AC",lw=.62,ls=(0,(3,2.8)))
    for hue,r in zip(colors,results):
        vals=np.sort(r["angles"])
        ecdf=np.arange(1,len(vals)+1)/len(vals)
        bx.step(np.r_[.01,vals,100],np.r_[0,ecdf,1],where="post",lw=1.25,color=hue)
        median=np.median(vals)
        bx.scatter(median,.5,s=19,c=hue,edgecolors="white",lw=.6,zorder=4)
        bx.annotate(rf"{median:.2f}$^\circ$",(median,.5),xytext=(5,-9.5),
                    textcoords="offset points",fontsize=7.45,color=hue,weight="bold")
    for panel in (ax,bx):
        plt.setp(panel.get_xticklabels()+panel.get_yticklabels(),weight="bold")
    keys=[Line2D([],[],color=c,lw=1.6,marker="o",markersize=4.6,
                 label=rf"$\varepsilon = {e:.1f}$") for e,c in zip(RADII,colors)]
    fig.legend(handles=keys,ncol=2,frameon=False,loc="center",
               bbox_to_anchor=(.5,10.7/H),fontsize=8.5,labelcolor=INK,
               handlelength=1.9,handletextpad=.65,columnspacing=3.1)
    fig.canvas.draw()
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box=text.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < box.x0 < box.x1 < 1 and 0 < box.y0 < box.y1 < 1, text.get_text()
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


def main(output_dir="outputs", *, cmyk=False):
    out = Path(output_dir)
    if (out / "data").resolve() == Path(__file__).resolve().parent / "data":
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    pdf = out / "graph_geometry_folded.pdf"
    with plt.rc_context(STYLE):
        chart, data, info = study()
        fig = plot(chart)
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
    np.savez_compressed(out / "data/folded.npz", **data)
    (out / "data/folded.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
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
