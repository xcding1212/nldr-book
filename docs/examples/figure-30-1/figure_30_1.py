"""Figure 30.1: one offline redraw, or a requested full refit."""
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
NUMBER=1
NAME='signals_sources'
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

def source():
    fig=plt.figure(figsize=(10.6,6.6))
    eeg,ecg=arrays["eeg"],arrays["ecg"]
    x0,x1,w=.099,.596,.38
    text(fig,x0,.959,"(a)  EEG: imagery trial",15,ha="left")
    text(fig,x1,.959,"(b)  ECG: lead II",15,ha="left")
    lim=np.max(np.abs(eeg))*1.07
    for j,(wave,col) in enumerate(zip(eeg,[BLUE,ORANGE])):
        ax=fig.add_axes([x0,.756-.151*j,w,.144])
        ax.axhline(0,color=LINE,lw=.65)
        ax.plot(np.arange(480)/160,wave,color=col,lw=.96)
        ax.set(xlim=(0,3),ylim=(-lim,lim),xticks=[0,1,2,3])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3,symmetric=True))
        if not j:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x",bottom=False,labelbottom=False)
        else:
            ax.set_xlabel("Time (s)",labelpad=3)
        ax.set_ylabel(["C3","C4"][j]+r" ($\mu$V)",color=col)
    ax=fig.add_axes([x1,.605,w,.295])
    ax.axhline(0,color=LINE,lw=.7)
    ax.plot(np.arange(1000)/100,ecg,color=TEAL,lw=1.03)
    ax.set(xlim=(0,10),xticks=range(0,11,2),ylabel="Amplitude (mV)")
    ax.set_xlabel("Time (s)",labelpad=3)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    for j,(x,waves,rate,bands,units,cols,title) in enumerate([
            (x0,eeg,160,[8,13,30],r"$\mu$V$^2$/Hz",[BLUE,ORANGE],"(c)  EEG spectrum"),
            (x1,ecg[None,:],100,[.5,5,15,40],r"mV$^2$/Hz",[TEAL],"(d)  ECG spectrum")]):
        text(fig,x,.435,title,15,ha="left")
        ax=fig.add_axes([x,.108,w,.27])
        for a,b,shade in zip(bands,bands[1:],["#e4f2f2","#fdf0dc","#e8eff8"]):
            ax.axvspan(a,b,color=shade,lw=0)
            if a!=bands[0]:
                ax.axvline(a,color="#99aab9",ls="--",lw=1)
        for wav,col in zip(waves,cols):
            f,p=welch(wav,rate,window="hann",nperseg=rate*(1+j),noverlap=rate*(1+j)//2,
                      detrend="constant",scaling="density")
            good=(f>=bands[0]) & (f<=bands[-1])
            ax.semilogy(f[good],p[good],color=col,lw=1.95)
        ax.set_xlim(bands[0],bands[-1])
        ax.set_xticks([8,13,20,25,30] if j==0 else [.5,5,15,25,40])
        if j: ax.set_xticklabels(["0.5","5","15","25","40"])
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD ("+units+")",labelpad=1)
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
    save(fig,1)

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
    source()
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
