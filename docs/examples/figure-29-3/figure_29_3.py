"""Figure 29.3: Retinal image neighborhoods in OCTMNIST. Redraw offline or refit explicitly."""
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

import argparse
import shutil
import subprocess
import os
from pathlib import Path
BASE = Path(__file__).resolve().parent
NUMBER = 3
NAME = 'imaging_octmnist'
SETS = ('pathmnist', 'octmnist')
CODES = ('CNN', 'input', 'PCA', 'Diffusion', 'UMAP')
ABBR = {'pathmnist': ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM'], 'octmnist': ['CNV', 'DME', 'Drusen', 'Normal']}
INK, SUB, LIGHT = "#173655", "#41576b", "#c9d4de"
TEAL, BLUE, GOLD = "#037d77", "#32629a", "#be5c19"
COLOR = {"pathmnist": ["#2874ac","#a4a6b6","#de7a19","#068b7c","#8555a6",
                        "#be4660","#7a9024","#44b5c8","#8e492d"],
         "octmnist": ["#2457a1","#df781e","#098877","#a54478"]}
HEAD = ["Histology", "Retinal OCT"]

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":13, "text.color":INK,
                      "axes.labelcolor":INK, "pdf.fonttype":42, "mathtext.fontset":"dejavusans",
                      "axes.titleweight":"bold", "axes.titlecolor":INK, "figure.facecolor":"white"})


def save(fig, number):
    base = OUT / NAME
    fig.savefig(base.with_suffix(".png"), dpi=150)
    # Composite only the points onto white before CMYK conversion.
    # A transparent PDF layer would cause older print workflows to flatten all type.
    fig.set_dpi(320)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    for ax in list(fig.axes):
        x0,y0,x1,y1 = np.rint(ax.bbox.extents).astype(int)
        points = rgb[rgb.shape[0]-y1:rgb.shape[0]-y0,x0:x1].copy()
        pos = ax.get_position()
        ax.remove()
        layer = fig.add_axes(pos)
        layer.imshow(points, interpolation="none", aspect="auto")
        layer.axis("off")
    fig.savefig(base.with_suffix(".pdf"), dpi=320)
    plt.close(fig)


def txt(fig, x, y, label, size=13, color=INK, ha="center", weight="bold"):
    w, h = fig.get_size_inches()
    fig.text(x/w, 1-y/h, label, fontsize=size, color=color, ha=ha, va="center", weight=weight)


def line(fig, a, b, y, color=LIGHT, lw=.9):
    w,h = fig.get_size_inches()
    fig.add_artist(Line2D([a/w,b/w], [1-y/h]*2, lw=lw, color=color, transform=fig.transFigure))


def tile(fig, image, x, y, side, outline=None):
    w, h = fig.get_size_inches()
    ax = fig.add_axes([x/w, 1-(y+side)/h, side/w, side/h])
    ax.imshow(image.squeeze(), cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax.set_axis_off()
    if outline:
        d = .024
        fig.add_artist(Rectangle(((x-d)/w, 1-(y+side+d)/h), (side+2*d)/w, (side+2*d)/h,
                                 transform=fig.transFigure, lw=2.1, ec=outline, fc="none"))


def embedding(i):
    s = SETS[i]
    fig = plt.figure(figsize=(10, 8.55 if not i else 8.14))
    w,h = fig.get_size_inches()
    labels = g["labels"]
    # Fixed label-independent overplotting order for all methods.
    order = np.random.default_rng(2901).permutation(len(labels))
    with plt.rc_context():
        for j,method in enumerate(["PCA","Diffusion maps","t-SNE","UMAP"]):
            x, y = .15 + 5.05*(j%2), .19 + 3.74*(j//2)
            txt(fig,x,y,f"({chr(97+j)}) {method}",15.4,ha="left")
            q = R[s]["displays"][j]["Q10"]
            txt(fig,x+4.62,y,rf"$Q_{{10}}$ = {q:.3f}",12.6,SUB,ha="right",weight="normal")
            ax = fig.add_axes([x/w,1-(y+3.37)/h,4.62/w,3.10/h])
            z = g[f"display_{j}"][order]
            ax.scatter(*z.T, c=np.array(COLOR[s])[labels[order]], s=9.6, ec="none",
                       alpha=.84, rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.margins(.025)
            ax.axis("off")
    line(fig,.1,9.9,7.49)
    for c,label in enumerate(ABBR[s]):
        n = 5 if not i else 4
        x = (1.20 + 1.9*(c%5) + .95*(c//5)) if not i else 1.45+2.35*c
        y = 7.82+.42*(c//n)
        fig.add_artist(Line2D([(x-.40)/w],[1-y/h],transform=fig.transFigure,
                              color=COLOR[s][c],marker="o",ms=10,ls="none",mec="none"))
        txt(fig,x-.21,y,label,13.1,ha="left")
    save(fig,2+i)


def check_measurements():
    if NUMBER in (2,3):
        from scipy.spatial.distance import cdist
        def ten(x):
            d=cdist(x,x,metric="sqeuclidean")
            np.fill_diagonal(d,np.inf)
            return np.argsort(d,axis=1,kind="stable")[:,:10]
        ref=ten(g["input"])
        for i,row in enumerate(R[SETS[NUMBER-2]]["displays"]):
            ids=ten(g[f"display_{i}"])
            assert np.isclose(row["Q10"],overlap(ref,ids))
    if NUMBER==5:
        for s in SETS:
            for name in CODES[2:]:
                t=g[s+"_test_"+name]
                assert np.isclose(R[s][name]["Q20"],overlap(t,g[s+"_ref"]))
                assert np.isclose(R[s][name]["R20"],overlap(t,g[s+"_perturbed_"+name]))


def overlap(a,b):
    return (a[:,:,None] == b[:,None,:]).any(axis=2).mean()


def to_cmyk(path):
    gs = os.getenv("GHOSTSCRIPT_BIN") or next((shutil.which(n) for n in
            ("gswin64c","gs","mgs") if shutil.which(n)),None)
    if not gs:
        raise RuntimeError("Install Ghostscript or set GHOSTSCRIPT_BIN.")
    dest=path.with_suffix(".print.pdf")
    subprocess.run([gs,"-q","-dSAFER","-dBATCH","-dNOPAUSE","-sDEVICE=pdfwrite",
                    "-dPDFSETTINGS=/prepress","-dCompatibilityLevel=1.4","-dAutoRotatePages=/None",
                    "-sColorConversionStrategy=CMYK","-sProcessColorModel=DeviceCMYK","-dOverrideICC",
                    "-dDownsampleColorImages=false","-dEmbedAllFonts=true","-dSubsetFonts=true",
                    "-sOutputFile="+str(dest),str(path)],check=True)
    dest.replace(path)


def main(output_dir="outputs",cmyk=False,recompute=False):
    global OUT, g, R
    OUT=Path(output_dir).resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    data=BASE/"data"
    if recompute:
        from reanalysis import refit
        data=OUT
        R=refit(NUMBER,data)
    else:
        R=json.loads((data/"experiment.json").read_text(encoding="utf-8"))["measurements"]
    with np.load(data/"display.npz",allow_pickle=False) as g:
        check_measurements()
        embedding(1)
    if cmyk:
        to_cmyk(OUT/(NAME+".pdf"))
    return OUT/(NAME+".png")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--rgb",action="store_true")
    mode.add_argument("--cmyk",action="store_true")
    ap.add_argument("--recompute",action="store_true",help="Download both studies and refit on CPU.")
    ap.add_argument("--output-dir",default="outputs")
    args=ap.parse_args()
    print(main(args.output_dir,args.cmyk,args.recompute))
