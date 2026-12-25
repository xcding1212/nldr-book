"""Figure 30.5: one offline redraw, or a requested full refit."""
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
NUMBER=5
NAME='signals_evaluation'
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

def sensitivity():
    fig=plt.figure(figsize=(11,7.9))
    styles=[(ROSE,"s","--"),(TEAL,"o","-"),(NAVY,"D",":"),(PURPLE,"^","-"),(ORANGE,"v","--")]
    for i,s in enumerate(["eeg","ecg"]):
        with (DATA/"sweep.csv").open() as file:
            rows=[r for r in csv.DictReader(file) if r["dataset"]==s]
        keys=(["Bandpower","LogCov"] if i==0 else ["Waveform","Descriptor"])+METHODS
        labels=(["Band power","Log covariance"] if i==0 else ["Waveform","Descriptors"])+["PCA","Diffusion","UMAP"]
        top=.964-.495*i
        text(fig,.027,top,["(a)  EEG: 20 Hz interference","(b)  ECG: delay only"][i],15.3,ha="left")
        handles=[]
        for t,(color,marker,ls) in enumerate(styles):
            handles.append(Line2D([],[],lw=1.85,ls=ls,color=color,marker=marker,ms=6.0,
                                  mfc="white" if t==2 else color,label=labels[t]))
        fig.legend(handles=handles,loc="center left",bbox_to_anchor=(.018,top-.061),
                   prop={"weight":"bold","size":11.9},ncol=5,borderaxespad=0,
                   handlelength=1.85,handletextpad=.42,columnspacing=1.05)
        for j in range(2):
            ax=fig.add_axes([.105+.489*j,top-.360,.377,.235])
            for t,(col,m,style) in enumerate(styles):
                block=[r for r in rows if r["representation"]==keys[t]]
                xx=[float(r["rms_ratio_or_delay_ms"]) for r in block]
                yy=[float(r["R20" if j==0 else "SBA_or_macro_AUC"]) for r in block]
                ax.plot(xx,yy,marker=m,color=col,lw=1.8,ls=style,ms=6.6 if t==2 else 5.4,
                        mec=col,mew=1.2,mfc="none" if t==2 else col,zorder=5 if t==2 else 3)
            ax.grid(axis="y",color="#dce3e8",lw=.8)
            ax.tick_params(length=3,labelsize=11.5)
            if i==0:
                ax.set(xlim=(-.025,1.025),xticks=[0,.25,.5,.75,1.0])
                ax.set_xticklabels(["0","0.25","0.50","0.75","1"])
                ax.set_xlabel("Amplitude / trial RMS")
            else:
                ax.set(xlim=(-3,123),xticks=[0,20,40,80,120],xlabel="Delay (ms)")
            if not j:
                ax.set_ylabel("Neighbors retained")
                ax.set_ylim((.68,1.022) if not i else (.375,1.045))
                ax.set_yticks([.7,.8,.9,1] if not i else [.4,.6,.8,1])
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            elif not i:
                ax.set(ylabel="Balanced accuracy",yticks=[.45,.50,.55,.60],ylim=(.43,.62))
            else:
                ax.set(ylabel="Macro-AUROC",yticks=[.5,.6,.7,.8],ylim=(.46,.88))
    sep(fig,.511)
    save(fig,5)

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
    sensitivity()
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
