"""Figure 30.4: one offline redraw, or a requested full refit."""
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
NUMBER=4
NAME='signals_neighbors'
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

def gallery():
    fig=plt.figure(figsize=(11,7.3))
    lefts=[.16,.384,.59,.796]
    for x,t in zip(lefts,["Query","Neighbor 1","Neighbor 2","Neighbor 3"]):
        text(fig,x+.093,.961,t,14,TEAL if t=="Query" else NAVY)
    sep(fig,.918)
    for block,s in enumerate(["eeg","ecg"]):
        d=g={k[len(s)+1:]:v for k,v in arrays.items() if k.startswith(s+"_")}
        channel=8 if not block else 1
        fs=int(d["fs"])
        sets=[("Bandpower","Band power"),("LogCov","Log covariance")] if not block else [
             ("Waveform","Waveform"),("Descriptor","Descriptors")]
        xtrain=d["train_traces"]
        xtest=d["test_traces"][0]
        ids=[g["neighbors_test_"+name][0,:3] for name,_ in sets]
        hi=max(abs(xtest).max(),abs(xtrain[np.concatenate(ids)]).max())
        step=10**np.floor(np.log10(hi))
        bound=next(t*step for t in (1,1.5,2,2.5,3,4,5,6,8,10,12) if t*step>=hi)
        low=-bound if not block else min(-.5*bound,-np.max(-xtrain[np.concatenate(ids)]),np.min(xtest))
        low=np.floor(low*10)/10
        for i,(_,title) in enumerate(sets):
            bottom=.753-(block*2+i)*.201-.027*block
            label="EEG  C3" if not block else "ECG  II"
            text(fig,.010,bottom+.070,label,12.3,ha="left")
            text(fig,.010,bottom+.023,title,10.9,GRAY,ha="left")
            for j,index in enumerate([0,*ids[i]]):
                split="train" if j else "test"
                v=xtrain[index] if j else xtest
                target=d[split+"_labels"][index]
                if not block:
                    subject=int(d[split+"_subjects"][index])
                    ann=("Left" if not target else "Right")+f"  S{subject:03d}"
                else:
                    ann=" + ".join(np.array(["NORM","MI","STTC","CD","HYP"])[target.astype(bool)])
                color=TEAL if j==0 else NAVY
                text(fig,lefts[j]+.093,bottom+.132,ann,11.6 if len(ann)<14 else 10.2,color)
                ax=fig.add_axes([lefts[j],bottom,.185,.102])
                ax.axhline(0,lw=.68,color=LINE)
                ax.plot(np.arange(len(v))/fs,v,color=color,lw=.77 if not block else 1.06)
                ax.set(xlim=(0,3),ylim=(low*1.05,bound*1.05),xticks=[0,1,2,3])
                ax.set_yticks([low,0,bound],labels=[f"{low:g}","0",f"{bound:g}"])
                ax.tick_params(axis="both",labelsize=9.5,length=2,pad=2)
                if j!=0:
                    ax.tick_params(axis="y",labelleft=False,left=False)
                    ax.spines["left"].set_visible(False)
                if i==0:
                    ax.tick_params(axis="x",labelbottom=False,bottom=False)
                    ax.spines["bottom"].set_visible(False)
            print(s,title,"reference IDs",d["training_indices"][ids[i]],flush=True)
    sep(fig,.49)
    text(fig,.56,.038,r"Time (s)     |     EEG in $\mu$V     |     ECG in mV",12,GRAY)
    save(fig,4)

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
    gallery()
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
