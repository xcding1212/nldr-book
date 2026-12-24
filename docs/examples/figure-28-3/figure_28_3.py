"""Figure 28.3: RNA and protein on the same UMAP. Default: offline replay; --recompute: new RNA-only fits."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D

NAVY = "#14385C"
INK = "#294459"
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "font.weight": "bold",
         "axes.labelweight": "bold", "axes.labelsize": 8.5, "axes.labelcolor": INK,
         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .62,
         "axes.titlecolor": NAVY, "axes.titlesize": 9.4, "axes.titleweight": "bold",
         "axes.edgecolor": "#698294", "xtick.color": INK, "ytick.color": INK,
         "xtick.labelsize": 7.7, "ytick.labelsize": 7.7, "xtick.major.width": .6,
         "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
         "xtick.major.pad": 2.3, "ytick.major.pad": 2.3, "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "axes.labelpad": 1.5}
STYLE.update({"axes.titlesize":9.2, "axes.labelsize":8.4, "axes.labelpad":2.5,
              "mathtext.default":"regular", "legend.fontsize":8, "axes.axisbelow":True})
TEAL="#007B79"
BLUE="#226891"
OCHRE="#CA6419"
RED="#A93E28"
LINE="#98AFBF"
GRID="#DFE7ED"
WIDTH=364.
RNA=LinearSegmentedColormap.from_list("rna",["#E3E9EE","#B6D9D5","#5FBBAC","#17897F","#0A5667","#112F59"])
PROTEIN=LinearSegmentedColormap.from_list("adt",["#254C91","#4594C8","#ACCFE3","#E7E9E9","#F5BA95","#D45A37","#951C35"])
FILES=("qc","embeddings","markers","scaling","thinning")

DATA=Path(__file__).resolve().parent/"data"
METHODS=("PCA","Diffusion maps","t-SNE","UMAP")
INDEX=3

def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.4", "-dPDFSETTINGS=/prepress",
        "-r600", "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
        "-dColorImageFilter=/FlateEncode",
        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
        "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(rgb),
    ], check=True)



def canvas(h):
    return plt.figure(figsize=(WIDTH/72,h/72),facecolor="white")


def area(fig,x,y,w,h):
    H=fig.get_figheight()*72
    return fig.add_axes([x/WIDTH,y/H,w/WIDTH,h/H])


def label(fig,x,y,s,ha="center",size=8.3,c=INK,**kw):
    return fig.text(x/WIDTH,y/(fig.get_figheight()*72),s,ha=ha,va="center",fontsize=size,
                    color=c,**kw)


def save(fig,folder,cmyk,bars=()):
    stem=folder/("single_cell_"+FILES[INDEX-1])
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for artist in [*fig.axes,*fig.texts,*fig.legends]:
        box=artist.get_tightbbox(renderer)
        if box is not None and not (fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)):
            print("Check margin:",INDEX,type(artist).__name__,box.bounds)
    fig.savefig(stem.with_suffix(".png"),dpi=216)
    for b in bars:
        b.solids.set_rasterized(False)
        b.solids.set_edgecolor("face")
        b.solids.set_linewidth(.7)
    if cmyk:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            pdf=Path(tmp)/"input.pdf"
            fig.savefig(pdf)
            to_cmyk(pdf,stem.with_suffix(".pdf"))
    else:
        fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    return stem.with_suffix(".png")


def scale(fig,x,y,w,h,cmap,norm,ticks,vertical=False):
    cax=area(fig,x,y,w,h)
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,ticks=ticks,
                     orientation="vertical" if vertical else "horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=1.8,pad=2,labelsize=7.4)
    return bar


ORDER=np.random.default_rng(2803).permutation(2500)


def cloud(fig,rect,xy,values,cmap,norm,size):
    ax=area(fig,*rect)
    lower,upper=xy.min(0),xy.max(0)
    mid=(lower+upper)/2
    extent=np.array(rect[2:])
    margin=extent*.535*np.max((upper-lower)/extent)
    ax.set(xlim=(mid[0]-margin[0],mid[0]+margin[0]),ylim=(mid[1]-margin[1],mid[1]+margin[1]))
    ax.set_aspect("equal",adjustable="box")
    ax.set_axis_off()
    order=ORDER
    if cmap is RNA:
        # Zeros should not cover cells with recorded transcripts in a dense plot.
        order=ORDER[np.argsort(values[ORDER]>0,kind="stable")]
    ax.scatter(*xy[order].T,c=values[order],s=size,cmap=cmap,norm=norm,edgecolors="none")
    return ax


def display_xy(A,method):
    z=A[method]
    xy=z-z.mean(0)
    xy=xy/np.sqrt(np.mean(np.sum(xy*xy,axis=1)))
    if method=="UMAP":
        c,s=np.cos(np.pi/6),np.sin(np.pi/6)
        xy=xy @ np.array([[c,-s],[s,c]])
    return xy


def draw(folder,cmyk,A,SCORES,SPEC):
    fig=canvas(310)
    xy=display_xy(A,"UMAP")
    rna,adt=A["rna"],A["protein"]
    rlim=np.quantile(rna,.99)
    plim=np.quantile(abs(adt),.99)
    bars=[]
    for i,(y,matrix,cmap,norm,ticks,name,key) in enumerate([
        (166,rna,RNA,Normalize(0,rlim,clip=True),[0,1,2,3],"RNA","rna_panels"),
        (10,adt,PROTEIN,Normalize(-plim,plim,clip=True),[-2,-1,0,1,2],"Protein","protein_panels")]):
        label(fig,9,y+60,name,size=9.4,c=NAVY,rotation=90)
        for j,gene in enumerate(SPEC[key]):
            x=21+j*99
            cloud(fig,(x,y,96,121),xy,matrix[:,j],cmap,norm,2.75)
            label(fig,x+48,y+132,f"({chr(97+3*i+j)}) {gene}",size=9.25,c=NAVY)
        bar=scale(fig,320,y+6,6.0,109,cmap,norm,ticks,True)
        bar.set_label(["Log expression","Centered log counts"][i],labelpad=4,fontsize=8.2)
        bars.append(bar)
    return save(fig,folder,cmyk,bars)


def main(output_dir="outputs", *, recompute=False, cmyk=False):
    folder=Path(output_dir).resolve()
    if folder==DATA or folder.is_relative_to(DATA):
        raise ValueError("Output must be outside the archived data directory.")
    folder.mkdir(parents=True,exist_ok=True)
    experiment=json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    if experiment["figure"]!=f"28.{INDEX}":
        raise ValueError("The script and data directory refer to different figures.")
    if recompute:
        from reanalysis import recompute as refit
        arrays,scores=refit(folder/"reanalysis", INDEX)
    else:
        scores=experiment["scores"]
        arrays={}
        if INDEX<=3:
            with np.load(DATA/"display.npz",allow_pickle=False) as archive:
                arrays={k:archive[k] for k in archive.files}
    with plt.rc_context(STYLE):
        return draw(folder,cmyk,arrays,scores,experiment["settings"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs"))
    parser.add_argument("--recompute",action="store_true",help="Refit from GEO (slow, needs extra dependencies).")
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--rgb",dest="cmyk",action="store_false")
    flags.add_argument("--cmyk",dest="cmyk",action="store_true",help="Requires Ghostscript.")
    parser.set_defaults(cmyk=False)
    print(main(**vars(parser.parse_args())).name)
