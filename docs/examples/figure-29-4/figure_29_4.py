"""Figure 29.4: Which images remain neighbors?. Redraw offline or refit explicitly."""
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
NUMBER = 4
NAME = 'imaging_neighbor_gallery'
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


def gallery():
    fig = plt.figure(figsize=(10,7.38))
    rowlab = ("CNN\n512D", "PCA\n30D", "PCA\n10D", "Diffusion\n10D", "UMAP\n10D")
    for i, s in enumerate(SETS):
        left = 1.45 + 4.36*i
        images = dict(zip(g[s+"_ids"],g[s+"_images"]))
        query = g[s+"_query"]
        tile(fig, query, left, .045, 1.08)
        txt(fig,left+1.31,.38,"("+chr(97+i)+") "+HEAD[i],15,ha="left")
        txt(fig,left+1.31,.81,"Test query at left",12,SUB,ha="left",weight="normal")
        for j in range(4):
            txt(fig,left+.463+1.038*j,1.39,str(j+1),12.6,SUB)
        ref = R[s]["input"]["top4"]
        for row, name in enumerate(CODES):
            y = 1.63 + row*1.025
            if not i:
                a,b = rowlab[row].split("\n")
                txt(fig,1.21,y+.32,a,12.7,ha="right")
                txt(fig,1.21,y+.60,b,11.8,SUB,ha="right",weight="normal")
            for j,idx in enumerate(R[s][name]["top4"]):
                tile(fig, images[idx], left+j*1.038,y,.926, GOLD if idx in ref and row!=1 else None)
    txt(fig,1.21,1.39,"Rank",12.4,SUB,ha="right")
    line(fig,.05,9.94,6.815)
    fig.add_artist(Rectangle((.207, .025),.023,.031,transform=fig.transFigure,lw=2,ec=GOLD,fc="none"))
    txt(fig,2.49,7.08,"Also among the four nearest images in 30-PC space",12.5,ha="left",weight="normal")
    save(fig,4)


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
        gallery()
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
