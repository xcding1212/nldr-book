"""Figure 28.5: Sensitivity to RNA count thinning. Default: offline replay; --recompute: new RNA-only fits."""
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
INDEX=5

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


def key(fig,labels,y=10):
    handles=[Line2D([],[],color=c,marker=m,ms=5.6,ls="",mew=0,label=name)
             for c,m,name in zip((BLUE,OCHRE),("o","D"),labels)]
    fig.legend(handles=handles,ncol=2,loc="center",bbox_to_anchor=(.56,y/(fig.get_figheight()*72)),
               frameon=False,handlelength=1.,handletextpad=.48,columnspacing=2,labelcolor=INK,fontsize=8.3)


def dot_axes(fig,x,y,w,h,left,xlim,xticks):
    ax=area(fig,x,y,w,h)
    ax.set(xlim=xlim,ylim=(3.5,-.5),xticks=xticks,yticks=range(4))
    ax.tick_params(axis="y",length=0,pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x",color=GRID,linewidth=.56)
    ax.set_yticklabels(METHODS if left else [""]*4,fontsize=8.2)
    for z in range(4):
        ax.axhline(z,color=GRID,linewidth=.45)
    return ax


def pairs(ax,j,vals,errs=None):
    # Stagger close estimates vertically, preserving the common numerical scale.
    y=np.array([j-.13,j+.13])
    ax.plot(vals,y,c=LINE,lw=1.12,zorder=2)
    for i,(c,m) in enumerate([(BLUE,"o"),(OCHRE,"D")]):
        if errs is not None:
            ax.errorbar(vals[i],y[i],xerr=errs[i],fmt="none",elinewidth=1.1,color=c,
                        capsize=2.4,capthick=.96,zorder=3)
        ax.plot(vals[i],y[i],marker=m,color=c,ms=4.8 if not i else 4.55,
                markeredgecolor="white",mew=.4,ls="",zorder=4)


def draw(folder,cmyk,A,SCORES,SPEC):
    fig=canvas(331)
    for row,q in enumerate(SPEC["thinning_probabilities"]):
        y=198-155*row
        for col,(field,name,limits,ticks) in enumerate([
                ("baseline_method_retention","Neighbor retention",(.0,.235),np.arange(0,.21,.05)),
                ("protein_concordance","Protein concordance",(.45,.657),np.arange(.45,.66,.05))]):
            x=78+153*col
            ax=dot_axes(fig,x,y,124,93,col==0,limits,ticks)
            ax.set_xticklabels([f"{t:.2f}" for t in ticks])
            j=2*row+col
            label(fig,x+63.5,y+104,f"({chr(97+j)}) {name}",size=8.9,c=NAVY)
            for z,m in enumerate(METHODS):
                scores=np.array([[SCORES[f"q{q:g}_{s}_{policy}"][m][field]
                            for s in SPEC["thinning_seeds"]] for policy in ("frozen","refit")])
                assert scores.shape==(2,3)
                pairs(ax,z,scores.mean(1),scores.std(1,ddof=1))
        label(fig,183,y+122,f"RNA retention probability: {int(q*100)}%",size=9.65,c=NAVY)
    key(fig,("Frozen pipeline","Refitted pipeline"),11)
    return save(fig,folder,cmyk)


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
