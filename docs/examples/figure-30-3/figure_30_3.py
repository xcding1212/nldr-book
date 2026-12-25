"""Figure 30.3: one offline redraw, or a requested full refit."""
from pathlib import Path
import csv
import sys
import json
import numpy as np
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter, LogLocator

import argparse, os, subprocess, shutil, hashlib
BASE=Path(__file__).resolve().parent
NUMBER=3
NAME='signals_ecg'
NAVY, GRAY, LINE, GREYDOT = "#163759","#435971","#c9d5dd","#c6d1d9"
BLUE, TEAL, ORANGE, ROSE, PURPLE = "#2a62a6","#00847b","#ca571c","#ab345d","#675297"
METHODS = ["PCA","Diffusion","UMAP"]
HEADS = ["PCA","Diffusion maps","UMAP"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"font.weight":"medium",
   "mathtext.fontset":"dejavusans","text.color":NAVY,"axes.edgecolor":GRAY,
   "axes.labelweight":"bold","axes.labelcolor":NAVY,"axes.titlecolor":NAVY,
   "axes.titleweight":"bold","axes.titlesize":15,"axes.labelsize":12,
   "xtick.labelsize":11,"ytick.labelsize":11,"xtick.color":GRAY,"ytick.color":GRAY,
   "figure.facecolor":"white","pdf.fonttype":42,"axes.spines.right":False,
   "axes.spines.top":False,"axes.axisbelow":True,"legend.frameon":False})

def save(fig,j):
    for ax in fig.axes:
        for label in ax.get_xticklabels()+ax.get_yticklabels():
            label.set_fontweight("bold")
    fig.savefig(OUT/(NAME+".png"),dpi=150)
    if NUMBER in (2,3):
        # Keep text as type; precompose the dense translucent scatter layers on white.
        fig.set_dpi(350)
        fig.canvas.draw()
        rgb=np.asarray(fig.canvas.buffer_rgba())[:,:,:3]
        for ax in list(fig.axes):
            x0,y0,x1,y1=np.rint(ax.bbox.extents).astype(int)
            pts=rgb[len(rgb)-y1:len(rgb)-y0,x0:x1].copy()
            pos=ax.get_position()
            ax.remove()
            layer=fig.add_axes(pos)
            layer.imshow(pts,interpolation="none",aspect="auto")
            layer.axis("off")
    fig.savefig(OUT/(NAME+".pdf"),dpi=350)
    plt.close(fig)
    print("Figure 30."+str(j),flush=True)

def text(fig,x,y,s,size=13,c=NAVY,ha="center",weight="bold",**kw):
    fig.text(x,y,s,fontsize=size,weight=weight,va="center",ha=ha,color=c,**kw)

def sep(fig,y):
    fig.add_artist(Line2D([.02,.985],[y,y],color=LINE,lw=.95,transform=fig.transFigure))

def key(fig,colors,names,y,lines=False,cols=None,fontsize=12.5):
    entries=[Line2D([],[],marker="o" if not lines else None,ls="-" if lines else "none",
             ms=10,linewidth=2.5,mec="none",color=c,label=s) for c,s in zip(colors,names)]
    fig.legend(handles=entries,loc="center",bbox_to_anchor=(.5,y),ncol=cols or len(entries),
         handlelength=1.45 if lines else 1,handletextpad=.45,columnspacing=1.65,borderaxespad=0,
         prop={"weight":"bold","size":fontsize})

def scatter(ax,z,color,order,ms=8,alpha=.88):
    ax.scatter(*z[order].T,s=ms,c=color[order],linewidths=0,alpha=alpha,rasterized=True)
    ax.axis("off")
    ax.margins(.042)

def ecg_maps():
    fig=plt.figure(figsize=(11,6.75))
    d=g=arrays
    y=d["train_labels"].astype(bool)
    assert len(y)==1800
    print("ECG annotations",d["classes"],"MI, CD, both:",y[:,1].sum(),y[:,3].sum(),(y[:,1]&y[:,3]).sum())
    centers=[.225,.539,.85]
    for x,title in zip(centers,HEADS):
        text(fig,x,.961,title,15)
    sep(fig,.919)
    pts=np.random.default_rng(33010).permutation(len(y))
    for row,(name,k,col) in enumerate([("MI",1,ORANGE),("CD",3,BLUE)]):
        low=.558-row*.392
        pos=y[:,k]
        order=pts[np.argsort(pos[pts],kind="stable")]
        colors=np.array([GREYDOT,col])[pos.astype(int)]
        text(fig,.041,low+.153,name,15,col)
        text(fig,.041,low+.100,f"n = {pos.sum()}",10.2,GRAY,weight="medium")
        for j,method in enumerate(METHODS):
            z=g["display_"+method]
            x=centers[j]
            if j!=1:
                ax=fig.add_axes([x-.136,low,.272,.318])
                scatter(ax,z,colors,order,ms=7.4,alpha=.81)
            else:
                # The two diffusion directions have very different spreads.
                # Retain all points in one view and show an axis-specific enlargement beside it.
                full=fig.add_axes([x-.146,low+.033,.09,.265])
                scatter(full,z,colors,order,ms=6.0)
                full.set_aspect("equal",adjustable="box")
                big=fig.add_axes([x-.043,low+.033,.180,.265])
                lo,hi=np.percentile(z,[1,99],axis=0)
                scatter(big,z,colors,order,ms=6.0,alpha=.80)
                big.set_xlim(lo[0],hi[0])
                big.set_ylim(lo[1],hi[1])
                fig.add_artist(Rectangle((x-.043,low+.033),.180,.265,
                        transform=fig.transFigure,fill=False,ec="#92abba",lw=.85))
                text(fig,x-.103,low+.002,"Full",10.8,GRAY)
                text(fig,x+.047,low+.002,"Detail",10.8,GRAY)
                print("Detail includes",np.all((z>=lo)&(z<=hi),axis=1).sum(),"records")
    sep(fig,.514)
    sep(fig,.117)
    key(fig,[ORANGE,BLUE,GREYDOT],["MI present","CD present","Shown label absent"],.067,fontsize=13)
    save(fig,3)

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
    global OUT, DATA, arrays, REPORT
    OUT=Path(output_dir).resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    DATA=BASE/"data"
    if recompute:
        from reanalysis import refit
        DATA=OUT/"recomputed"
        DATA.mkdir(exist_ok=True)
        refit(NUMBER,DATA)
    info=json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    for name,h in info["files_sha256"].items():
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=h:
            raise ValueError("Data checksum mismatch: "+name)
    REPORT=info["measurements"]
    if NUMBER!=5:
        with np.load(DATA/"display.npz",allow_pickle=False) as stream:
            arrays=dict(stream)
    ecg_maps()
    if cmyk: to_cmyk(OUT/(NAME+".pdf"))
    return OUT/(NAME+".png")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--rgb",action="store_true")
    mode.add_argument("--cmyk",action="store_true")
    ap.add_argument("--output-dir",default="outputs")
    ap.add_argument("--recompute",action="store_true",help="Download public study data and refit all maps and probes.")
    args=ap.parse_args()
    print(main(args.output_dir,args.cmyk,args.recompute))
