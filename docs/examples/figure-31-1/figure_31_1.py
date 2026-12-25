"""Figure 31.1: offline redraw; optional full reproduction from public sources."""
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
NUMBER=1
NAME='ehr_observation_process'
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

def records():
    fig=plt.figure(figsize=(11.2,7.8))
    counts,ends=arrays["counts"],arrays["ends"]
    row=pd.DataFrame({k:arrays[k] for k in ("itemid","chart_hour","available_hour")})
    assert counts.shape==(48,10)
    x=.143
    label(fig,.02,.958,"(a)  First 48 hours of one admission",15)
    legend(fig,[mark(TEAL,"Measurement"),mark(ORANGE,"Available","|",11)],.795,.958,11.4)
    fig.legends[-1].legend_handles[-1].set_markeredgewidth(2.6)
    ax=fig.add_axes([x,.584,.825,.306])
    ax.set(xlim=(0,48),ylim=(9.65,-.65),yticks=range(10),yticklabels=LABS,xticks=range(0,49,6))
    ax.tick_params(axis="y",length=0,pad=8,labelsize=10.7)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Hours after admission",labelpad=4)
    for j in range(4):
        keep=12*(j+1) in ends
        ax.axvspan(12*j,12*j+12,color="#e6f4f1" if keep else "#f2f5f8",zorder=-3)
        group=row[(row.chart_hour>=j*12)&(row.chart_hour<(j+1)*12)&(row.available_hour<=(j+1)*12)]
        n=group.itemid.nunique()
        assert keep==(n>=3)
        ax.text(6+12*j,-.97,("Keep" if keep else "Exclude")+f"  ({n} test"+("s" if n!=1 else "")+")",
            ha="center",va="bottom",fontsize=11,color=TEAL if keep else SUB,weight="bold")
        if j: ax.axvline(12*j,color="#91a8b7",lw=1,ls=(0,(4,3)))
    ax.grid(axis="y",color="white",lw=1.3)
    pos=[ITEMS.index(i) for i in row.itemid]
    ax.hlines(pos,row.chart_hour,row.available_hour,color="#5b7c8c",lw=1.7)
    ax.scatter(row.available_hour,pos,s=116,color=ORANGE,marker="|",lw=2.2,zorder=5)
    ax.scatter(row.chart_hour,pos,s=48,edgecolors="white",linewidth=.5,c=TEAL,zorder=4)
    sep(fig,.486)
    label(fig,.02,.443,"(b)  Measurements in 48 test windows",14.4)
    label(fig,.851,.443,"(c)  Coverage",14.4,ha="center")
    pal=["#e2e9ef","#85c6bf","#168783","#163e65"]
    ax=fig.add_axes([x,.144,.574,.263])
    ax.imshow(np.minimum(counts.T,3),aspect="auto",interpolation="nearest",cmap=ListedColormap(pal),vmin=0,vmax=3)
    ax.set(yticks=range(10),yticklabels=LABS,xticks=[0,7,15,23,31,39,47],xticklabels=[1,8,16,24,32,40,48])
    ax.set_xlabel("Retained window",labelpad=3)
    ax.tick_params(length=0,pad=6,labelsize=10.7)
    ax.set_xticks(np.arange(-.5,48,1),minor=True)
    ax.set_yticks(np.arange(-.5,10,1),minor=True)
    ax.grid(which="minor",lw=.6,color="white")
    ax.tick_params(which="minor",length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    legend(fig,[mark(c,l,"s") for c,l in zip(pal,["None","1","2","3 or more"])],.427,.038,11.4)
    ax=fig.add_axes([.753,.144,.226,.263])
    obs=(counts>0).mean(axis=0)
    ax.barh(range(10),obs,height=.56,color=TEAL)
    ax.set(xlim=(0,1.32),ylim=(9.5,-.5),yticks=[],xticks=[0,.5,1],xlabel="Observed windows")
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis="x",lw=.65,color=LINE)
    for y,r in enumerate(obs):
        ax.text(r+.035,y,f"{r:.0%}",fontsize=10,va="center",weight="bold")
    ax.tick_params(axis="x",labelsize=10.5)
    ax.xaxis.label.set_size(11.2)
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
    records()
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
