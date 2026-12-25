"""Figure 31.3: offline redraw; optional full reproduction from public sources."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle

import argparse, os, subprocess, shutil, hashlib
BASE=Path(__file__).resolve().parent
NUMBER=3
NAME='ehr_process_weight'
NAVY="#163659"
SUB="#435a73"
LINE="#cbd8e1"
BLUE="#255e9a"
TEAL="#007d77"
GREEN="#22978e"
ORANGE="#cd561a"
PLUM="#76549f"
GRAY="#bfccd8"
GOLD="#ba7a06"
RUBY="#b33159"
MAP=LinearSegmentedColormap.from_list("marine",["#322664","#2f548d","#158587","#46b389","#b0d463","#f7cc3b"])
LABS=["Sodium","Potassium","Chloride","Bicarbonate","Glucose","Urea N","Hemoglobin","White cells","Platelets","Lactate"]
ITEMS=[50983,50971,50902,50882,50931,51006,51222,51301,51265,50813]
plt.rcParams.update({"font.family":"DejaVu Sans","font.weight":"medium","font.size":12,
  "text.color":NAVY,"axes.labelcolor":NAVY,"axes.titlecolor":NAVY,"axes.edgecolor":SUB,
  "axes.labelsize":12.5,"axes.labelweight":"bold","axes.titleweight":"bold","axes.titlesize":15,
  "mathtext.fontset":"dejavusans","xtick.labelsize":11,"ytick.labelsize":11,
  "xtick.color":SUB,"ytick.color":SUB,"axes.spines.top":False,"axes.spines.right":False,
  "axes.axisbelow":True,"figure.facecolor":"white","legend.frameon":False,"pdf.fonttype":42})

def label(fig,x,y,s,size=14,col=NAVY,ha="left",weight="bold",**kw):
    fig.text(x,y,s,fontsize=size,color=col,ha=ha,va="center",weight=weight,**kw)

def sep(fig,y):
    fig.add_artist(Line2D([.017,.98],[y,y],transform=fig.transFigure,color=LINE,lw=1))

def legend(fig,handles,x,y,size=11.8,spacing=1.2,loc="center"):
    fig.legend(handles=handles,loc=loc,bbox_to_anchor=(x,y),prop={"size":size,"weight":"bold"},
        ncol=len(handles),borderaxespad=0,columnspacing=spacing,handlelength=1.55,handletextpad=.42)

def mark(c,t,m="o",size=10):
    return Line2D([],[],ls="",marker=m,ms=size,color=c,label=t,mew=0)

def save(fig,i):
    for ax in fig.axes:
        for lab in ax.get_xticklabels()+ax.get_yticklabels():
            lab.set_weight("bold")
    fig.canvas.draw()
    for ax in fig.axes:
        if not ax.axison: continue
        for lab in [ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]:
            if lab.get_visible() and lab.get_text() and lab.get_window_extent().width>1:
                a,b,c,d=lab.get_window_extent().extents
                if min(a,b,fig.bbox.width-c,fig.bbox.height-d)<0: print("Check",ascii(lab.get_text()),a,b,c,d)
    fig.savefig(OUT/(NAME+".png"),dpi=145)
    if NUMBER in (2,4):
        # Keep labels as vector type and precompose transparent point layers for CMYK.
        fig.set_dpi(350)
        fig.canvas.draw()
        rgb=np.asarray(fig.canvas.buffer_rgba())[:,:,:3]
        for ax in list(fig.axes):
            if ax.axison: continue
            x0,y0,x1,y1=np.rint(ax.bbox.extents).astype(int)
            pts=rgb[len(rgb)-y1:len(rgb)-y0,x0:x1].copy()
            pos=ax.get_position()
            ax.remove()
            layer=fig.add_axes(pos)
            layer.imshow(pts,interpolation="none",aspect="auto")
            layer.axis("off")
    fig.savefig(OUT/(NAME+".pdf"),dpi=350)
    plt.close(fig)

def gamma_plot():
    ranks=pd.read_csv(DATA/"weights.csv")
    nn=arrays["neighbors"]
    ref=nn[np.flatnonzero(ranks.gamma==1)[0]]
    fig=plt.figure(figsize=(11.2,6.95))
    label(fig,.02,.95,"(a)  One fixed test encounter",15.1)
    legend(fig,[mark(TEAL,"Retained neighbor","s",11),mark("#e1e9f0","New neighbor","s",11)],.744,.95,11.5)
    label(fig,.498,.873,"Neighbor rank at each weight",12.2,SUB,"center")
    label(fig,.936,.873,"Retained",12.2,SUB,"center")
    label(fig,.059,.873,"Weight",12.2,SUB,"center")
    ax=fig.add_axes([.11,.581,.777,.235])
    ax.set(xlim=(.5,15.5),ylim=(3.5,-.5))
    ax.set_xticks(np.arange(1,16))
    ax.xaxis.tick_top()
    ax.set_yticks(range(4),[r"$\gamma$ = "+str(v) for v in [0,0.5,1,2]])
    ax.tick_params(axis="x",length=0,labelsize=10.5,pad=3)
    ax.tick_params(axis="y",length=0,labelsize=11.7,pad=11)
    ax.spines[["bottom","left"]].set_visible(False)
    for i,v in enumerate([0,.5,1,2]):
        row=nn[np.flatnonzero(ranks.gamma==v)[0]]
        in_ref=np.isin(row,ref)
        for j,k in enumerate(row):
            color=(NAVY if i==2 else TEAL) if in_ref[j] else "#e1e9f0"
            ax.add_patch(Rectangle((j+.535,i-.459),.93,.918,color=color,lw=0))
            if in_ref[j]:
                rank=np.flatnonzero(ref==k)[0]+1
                ax.text(j+1,i,str(rank),weight="bold",fontsize=11.6,va="center",ha="center",color="white")
        ax.text(16.45,i,f"{in_ref.sum()} / 15",va="center",ha="center",weight="bold",fontsize=12,
                color=NAVY if i==2 else TEAL,clip_on=False)
    label(fig,.50,.54,r"Numbers identify the same encounters by their rank at $\gamma=1$ (navy row).",11.3,SUB,"center","medium")
    sep(fig,.501)
    label(fig,.02,.455,"(b)  Mean retention across 1,000 test encounters",15)
    ax=fig.add_axes([.119,.12,.84,.27])
    ax.plot(ranks.gamma,ranks.R15,color=TEAL,lw=2.6)
    ax.grid(axis="y",color=LINE,linewidth=.7)
    ax.set(xlim=(-.04,2.04),ylim=(0,1.12),xticks=[0,.25,.5,.75,1,1.25,1.5,1.75,2],yticks=[0,.25,.5,.75,1])
    ax.set_xticklabels(["0","0.25","0.5","0.75","1","1.25","1.5","1.75","2"])
    ax.set_xlabel(r"Care-process weight $\gamma$")
    ax.set_ylabel("Neighbors retained")
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    for x in [0,.5,1,2]:
        y=ranks.loc[ranks.gamma==x,"R15"].iloc[0]
        ax.scatter(x,y,marker="o",s=76,color=NAVY if x==1 else TEAL,zorder=4,edgecolors="white",linewidth=1.1)
        dx,dy,ha={0:(6,-13,"left"),.5:(-6,8,"right"),1:(0,11,"center"),2:(-3,12,"right")}[x]
        ax.annotate(f"{y:.1%}" if x!=1 else "100% (reference)",(x,y),xytext=(dx,dy),textcoords="offset points",
            weight="bold",fontsize=11.5,ha=ha,color=NAVY,va="center",bbox=dict(facecolor="white",pad=.4,edgecolor="none"))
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
    global OUT, DATA, arrays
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
    if NUMBER!=5:
        with np.load(DATA/"display.npz",allow_pickle=False) as stream:
            arrays=dict(stream)
    gamma_plot()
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
