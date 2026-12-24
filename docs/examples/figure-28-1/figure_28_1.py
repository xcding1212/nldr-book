"""Figure 28.1: RNA quality and explained variance. Default: offline replay; --recompute: new RNA-only fits."""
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
INDEX=1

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


def draw(folder,cmyk,A,SCORES,SPEC):
    fig=canvas(294)
    ax=area(fig,39,178,120,95)
    frac=A["qc_human_fraction"]
    counts,bins=np.histogram(frac,bins=np.linspace(0,1,41))
    ax.bar((bins[:-1]+bins[1:])/2,counts,width=.022,color=TEAL)
    ax.set(xlim=(-.015,1.015),ylim=(.45,16000),yscale="log",xlabel="Human RNA fraction",ylabel="Barcodes")
    ax.set_xticks([0,.25,.50,.75,1],["0","0.25","0.50","0.75","1"])
    ax.set_yticks([1,10,100,1000,10000],["1","10","100","1k","10k"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axvline(.9,color=RED,lw=1,ls=(0,(3,2)))
    ax.text(.845,3600,"0.90",ha="right",va="center",color=RED,fontsize=7.7)
    ax.set_title("(a) Species screen",pad=6)

    ax=area(fig,218,178,104,95)
    lib,det,mt=A["qc_library"],A["qc_detected"],100*A["qc_mitochondrial"]
    p=np.argsort(mt,kind="stable")
    norm=Normalize(0,20,clip=True)
    ax.scatter(lib[p],det[p],s=2.3,c=mt[p],cmap="viridis",norm=norm,edgecolors="none")
    ax.set(xscale="log",yscale="log",xlim=(18,5.5e4),ylim=(17,9000),
           xlabel="Human UMIs",ylabel="Detected genes")
    ax.set_xticks([100,1000,10000],["100","1k","10k"])
    ax.set_yticks([25,200,1000,6000],["25","200","1k","6k"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    for y in (200,6000):
        ax.axhline(y,ls=(0,(3,2)),color=RED,lw=.85)
    ax.set_title("(b) RNA quality",pad=6)
    bar=scale(fig,328,178,5.5,95,"viridis",norm,[0,5,10,15,20],True)
    bar.set_label("Mitochondrial RNA (%)",fontsize=7.8,labelpad=3)

    ax=area(fig,39,33,120,95)
    subset=A["library_subset"]
    ax.hist(subset,bins=np.geomspace(700,28000,29),color=BLUE,rwidth=.91)
    ax.set(xscale="log",xlim=(630,33000),xlabel="Human UMIs",ylabel="Selected cells")
    ax.set_xticks([1000,2000,5000,10000,25000],["1k","2k","5k","10k","25k"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title("(c) Library size",pad=6)

    ax=area(fig,218,33,127,95)
    v=np.cumsum(A["explained"])*100
    ax.plot(np.arange(1,31),v,lw=1.6,color=TEAL)
    ax.plot(30,v[-1],"o",color=TEAL,ms=4.3)
    ax.set(xlim=(0,31.5),ylim=(0,13.3),xticks=[1,10,20,30],yticks=[0,3,6,9,12],
           xlabel="Retained PCs",ylabel="Cumulative variance (%)")
    ax.text(27.8,v[-1]+.08,f"{v[-1]:.1f}%",ha="right",va="bottom",color=TEAL,fontsize=8.1)
    ax.set_title("(d) Variance explained",pad=6)
    return save(fig,folder,cmyk,[bar])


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
