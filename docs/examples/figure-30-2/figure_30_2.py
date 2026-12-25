"""Figure 30.2: one offline redraw, or a requested full refit."""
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
NUMBER=2
NAME='signals_eeg'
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

def task_maps():
    fig=plt.figure(figsize=(10.8,6.9))
    d=g=arrays
    task=d["train_labels"].astype(int)
    who=d["train_subjects"]
    ids,levels=np.unique(who,return_inverse=True)
    assert len(ids)==23 and len(task)==1035
    # Color has a fixed meaning across all methods, independent of task.
    palette=np.array(["#01665e","#ed8a26","#6651b5","#cf415a","#158ec2","#87a12e","#ad6a41",
        "#1763aa","#cc6caa","#018b72","#d2a219","#544884","#93385b","#64ab8c",
        "#e75623","#486b74","#349444","#7f5bb6","#408fb0","#a68226","#98242c","#324a89","#44bfb6"])
    order=np.random.default_rng(33010).permutation(len(who))
    text(fig,.019,.933,"(a)  Imagery task",14.3,ha="left")
    key(fig,[BLUE,ORANGE],["Left","Right"],.987-.054,fontsize=12.5)
    text(fig,.984,.933,"Same-task neighbors",12.3,GRAY,"right","medium")
    sep(fig,.882)
    text(fig,.019,.488,"(b)  Participant",14.3,ha="left")
    text(fig,.5,.488,"23 participants",12,GRAY,weight="medium")
    text(fig,.984,.488,"Same-person neighbors",12.3,GRAY,"right","medium")
    sep(fig,.445)
    for col,method in enumerate(METHODS):
        z=g["display_"+method]
        n=g["display_neighbors_"+method]
        ref=REPORT["eeg"]["displays"][method]
        same_task=np.mean([(task[n[task==t]]==t).mean() for t in [0,1]])
        same_person=(who[n]==who[:,None]).mean()
        assert np.isclose(same_task,ref["task_agreement"]) and np.isclose(same_person,ref["subject_agreement"])
        left=.017+col*.33
        for row,(colors,frac) in enumerate([(np.array([BLUE,ORANGE])[task],same_task),(palette[levels],same_person)]):
            ylim=.836-.438*row
            text(fig,left+.007,ylim,HEADS[col],13.8,ha="left")
            text(fig,left+.298,ylim,f"{frac:.1%}",13.5,TEAL if row else NAVY,ha="right")
            ax=fig.add_axes([left+.003,ylim-.299,.303,.258])
            scatter(ax,z,colors,order,ms=9.7 if method=="UMAP" else 8.2)
    sep(fig,.076)
    text(fig,.5,.036,"20 neighbors per trial.  Same-person fraction for a random pair: "+
         f"{REPORT['eeg']['subject_agreement_null']:.1%}",11.9,GRAY,weight="medium")
    save(fig,2)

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
    task_maps()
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
