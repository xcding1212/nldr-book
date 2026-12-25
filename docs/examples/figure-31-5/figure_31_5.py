"""Figure 31.5: offline redraw; optional full reproduction from public sources."""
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
NUMBER=5
NAME='ehr_thinning'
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

def thinning():
    df=pd.read_csv(DATA/"replicates.csv")
    assert (df.groupby(["method","q"]).size().unstack().to_numpy()==np.array([30,30,30,30,30,1])).all()
    means=df.groupby(["method","q"],as_index=False).mean()
    methods=[("Content","Content",TEAL,"o","-"),("Joint","Joint",ORANGE,"s","--"),("input","PCA (15)",GOLD,"x",":"),
             ("PCA","PCA (10)",BLUE,"D","-"),("Diffusion","Diffusion (10)",PLUM,"^","--"),("UMAP","UMAP (10)",RUBY,"v","-.")]
    # The same held-out windows contribute at every retention level.
    fig=plt.figure(figsize=(11.8,5.65))
    keys=[Line2D([],[],marker=m,color=c,label=l,lw=2,ls=st,ms=7.2,mew=1.6,mfc="white" if m=="s" else c)
          for _,l,c,m,st in methods]
    legend(fig,keys,.504,.941,11.1,1.0)
    sep(fig,.883)
    for j,(name,t) in enumerate([("R15","(a)  Neighbors retained"),("NRMSE","(b)  Creatinine reconstruction")]):
        x=.084+.488*j
        label(fig,x-.056,.813,t,14.7)
        ax=fig.add_axes([x,.182,.394,.558])
        for key,l,c,m,st in methods:
            sub=means[means.method==key]
            ax.plot(sub.q,sub[name],color=c,marker=m,ls=st,lw=2.0,ms=7 if m=="x" else 6,
                    mew=1.4 if m in ["s","x"] else .8,mfc="white" if m=="s" else c,
                    zorder=4 if m=="x" else 2)
        ax.set(xlim=(1.035,.165),xticks=[1,.8,.6,.5,.4,.2])
        ax.set_xticklabels(["1.0","0.8","0.6","0.5","0.4","0.2"])
        ax.set_xlabel(r"Event retention probability $q$",labelpad=5)
        ax.grid(axis="y",lw=.7,color=LINE)
        if j==0:
            ax.set_ylabel("15-neighbor retention")
            ax.set_ylim(0,1.05)
            ax.set_yticks([0,.2,.4,.6,.8,1])
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        else:
            ax.set_ylabel("Normalized RMSE")
            ax.set(ylim=(.395,.899),yticks=[.4,.5,.6,.7,.8])
    label(fig,.5,.035,"30 paired runs per thinning level   |   48 test windows, 47 with a recorded target",11.4,SUB,"center","medium")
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
    thinning()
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
