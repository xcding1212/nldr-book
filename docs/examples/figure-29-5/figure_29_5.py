"""Figure 29.5: Compression and appearance sensitivity. Redraw offline or refit explicitly."""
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
NUMBER = 5
NAME = 'imaging_evaluation'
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


def comparison():
    fig = plt.figure(figsize=(10,5.9))
    txt(fig,3.38,.23,"Overlap with 30 PCs",15.3)
    txt(fig,7.87,.23,"After appearance change",15.3)
    for i,s in enumerate(SETS):
        y = .82 + 2.46*i
        txt(fig,.12,y,"("+chr(97+i)+") "+HEAD[i],14.6,ha="left")
        for j,(metric,color) in enumerate([("Q20",BLUE),("R20",TEAL)]):
            x = 1.85 + j*4.48
            ax = fig.add_axes([x/10,1-(y+1.57)/5.9,3.36/10,1.43/5.9])
            ax.set_xlim(0,1)
            ax.set_ylim(2.5,-.5)
            ax.spines[:].set_visible(False)
            ax.set_xticks([0,.25,.5,.75,1],["0","25","50","75","100"])
            ax.tick_params(axis="both",length=0,labelsize=11.6,colors=SUB,pad=5)
            ax.set_yticks(range(3),["PCA","Diffusion","UMAP"] if j==0 else [""]*3,
                          color=INK,weight="bold",fontsize=12.4)
            ax.grid(axis="x",lw=.72,c="#dae1e6")
            ax.set_axisbelow(True)
            for k,key in enumerate(CODES[2:]):
                val = R[s][key][metric]
                ax.hlines(k,0,val,color=color,lw=2.6)
                ax.scatter(val,k,color=color,s=86,ec="white",lw=.85,zorder=3)
                ax.text(val+.053,k,f"{100*val:.1f}%",color=INK,ha="left",va="center",weight="bold",
                        fontsize=12.1,bbox=dict(fc="white",ec="none",pad=.4))
    line(fig,.12,9.87,2.91)
    txt(fig,3.53,5.57,r"Shared neighbors, $Q_{20}$ (%)",12.6)
    txt(fig,8.01,5.57,r"Retained neighbors, $R_{20}$ (%)",12.6)
    save(fig,5)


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
        comparison()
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
