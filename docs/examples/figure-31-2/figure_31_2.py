"""Figure 31.2: offline redraw; optional full reproduction from public sources."""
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
NUMBER=2
NAME='ehr_diabetes'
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

def colorbar(fig,nums,ticks,top,area):
    palette=plt.get_cmap("viridis") if top else MAP
    norm=Normalize(np.log1p(np.nanmin(nums)),np.log1p(np.nanmax(nums)))
    sm=matplotlib.cm.ScalarMappable(cmap=palette,norm=norm)
    ax=fig.add_axes(area)
    bar=fig.colorbar(sm,cax=ax,orientation="horizontal")
    bar.set_ticks(np.log1p(ticks),labels=[f"{x:g}" for x in ticks])
    bar.ax.tick_params(labelsize=10.0,length=2.5,pad=2)
    bar.outline.set_visible(False)
    return sm.to_rgba(np.log1p(nums))


def points(ax,z,palette,order,ms,limits=None):
    ax.scatter(z[order,0],z[order,1],s=ms,c=palette[order],edgecolors="none",alpha=.86,rasterized=True)
    if limits is not None:
        lo,hi=limits
        ax.set_xlim(lo[0],hi[0])
        ax.set_ylim(lo[1],hi[1])
    else:
        ax.margins(.045)
        ax.set_aspect("equal",adjustable="box")
    ax.set_axis_off()


def maps(s):
    uci=s=="diabetes"
    y,n=arrays["target"],arrays["count"]
    print(s,"target, count limits:",np.nanmin(y),np.nanmax(y),min(n),max(n))
    fig=plt.figure(figsize=(11.2,7.7))
    titles=["PCA","Diffusion maps","UMAP"]
    centers=[.159,.508,.85] if uci else [.179,.50,.821]
    for x,title in zip(centers,titles):
        label(fig,x,.965,title,15.4,ha="center")
    sep(fig,.931)
    base=np.random.default_rng(34020).permutation(len(y))
    if uci:
        label(fig,.021,.891,"(a)  Recorded readmission within 30 days",14.0)
        legend(fig,[mark(ORANGE,f"Yes  ({int(y.sum()):,})"),mark(GRAY,f"No  ({int((1-y).sum()):,})")],.811,.891,12)
        first=np.array([GRAY,ORANGE])[y.astype(int)]
        order=base[np.argsort(y[base],kind="stable")]
    else:
        label(fig,.021,.882,"(a)  Withheld creatinine (mg/dL)",14.0)
        legend(fig,[mark("#a4b0bf","Unavailable","X",11)],.535,.883,10.6)
        first=colorbar(fig,y,[.2,1,2,4,8,12],True,[.678,.891,.292,.018])
        order=base[np.isfinite(y[base])]
    sep(fig,.486)
    label(fig,.021,.44,"(b)  Laboratory procedures per encounter" if uci else "(b)  Input measurements per 12-hour window",13.9)
    second=colorbar(fig,n,[1,5,10,20,40,70,100] if uci else [3,5,10,15,20,30],False,[.62,.448,.35,.018])
    g=arrays
    for j,title in enumerate(["PCA","Diffusion","UMAP"]):
        z=g["display_"+title]
        x=centers[j]
        for row,(bot,cols,ids) in enumerate([(.531,first,order),(.079,second,base)]):
            if uci and j==1:
                a=fig.add_axes([.31,bot+.054,.117,.193])
                points(a,z,cols,ids,6)
                b=fig.add_axes([.442,bot+.02,.224,.289])
                lim=np.percentile(z,[2.5,97.5],axis=0)
                keep=((z>=lim[0])&(z<=lim[1])).all(axis=1).sum()
                points(b,z,cols,ids,6.8,lim)
                fig.add_artist(Rectangle((.442,bot+.02),.224,.289,fill=False,lw=.9,ec="#8da8bd",
                    transform=fig.transFigure))
                label(fig,.368,bot-.001,"Full (2,000)",10.7,SUB,"center")
                label(fig,.554,bot-.001,f"Detail ({keep:,})",10.7,SUB,"center")
                print("Zoom",keep)
            else:
                w=.286 if uci else .303
                ax=fig.add_axes([x-w/2,bot,w,.315])
                if not uci and row==0:
                    missing=~np.isfinite(y)
                    ax.scatter(*z[missing].T,c="#9aaab9",marker="X",s=48,linewidth=.5,edgecolors="white",zorder=3)
                points(ax,z,cols,ids,8.4 if uci else 41)
    label(fig,.5,.024,"Diffusion detail: axes magnified separately.   Color scale: log(1 + count)." if uci else
        "Color bars show original values on log(1 + value) scales.",10.8,SUB,"center","medium")
    save(fig,2 if uci else 4)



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
    maps('diabetes')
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
