"""Figure 29.4: How spatial weight changes the comparison."""
import argparse
import os
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HOME = Path(__file__).resolve().parent
DATA = HOME/"data"
STEM = "spatial_parameter_sensitivity"
SAMPLES = ("151673", "151507")
WEIGHTS = (0,.25,.5,.75,1)
KEYS = ("pca", "eta0_ks6", "eta0.5_ks6", "eta1_ks6")
TITLES = ("PCA", "Expression graph", "Joint graph", "Spatial graph")
LABELS = ("L1","L2","L3","L4","L5","L6","WM","Unassigned")
LAYERS = np.array(["#633c8a","#3d70b5","#49b3cb","#208164","#e2b13e","#d66a40","#353849","#bfc6cd"])
GROUPS = np.array(["#3463a6","#dc8935","#15847f","#925580","#bc4941","#83a045","#6daed6"])
INK, GRAY = "#12365b", "#42566b"
BLUE, RUST = "#156998", "#be521e"
MOL = LinearSegmentedColormap.from_list("marker", ["#e4ebef","#98d8d1","#24a191","#046473","#102f53"])
DEPTH = LinearSegmentedColormap.from_list("depth", ["#382255","#3a5791","#137d86","#64b572","#f7db51"])
METRICS = ("reserved_gene_concordance","annotation_ari","boundary_separation","interior_splitting")
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":8.1,"text.color":INK,
    "axes.labelcolor":"#293a4a","axes.edgecolor":"#738491","axes.linewidth":0.6,
    "xtick.color":"#425266","ytick.color":"#425266","xtick.labelsize":7.1,"ytick.labelsize":7.1,
    "pdf.fonttype":42,"ps.fonttype":42,"mathtext.fontset":"dejavusans",
    "figure.facecolor":"white","savefig.facecolor":"white","savefig.bbox":None,
})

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
    return plt.figure(figsize=(364/72,h/72))


def panel(fig,x,y,s,fs=9.35):
    return fig.text(x,y,s,ha="center",va="center",weight="bold",fontsize=fs)


def weights(all_data):
    fig=canvas(284)
    titles=("Gene concordance, $Q_G$","Layer agreement (ARI)","Boundary separation, $B$","Within-layer splits, $I$")
    for j,(metric,title) in enumerate(zip(METRICS,titles)):
        x,y = (.296,.789)[j%2],(.953,.525)[j//2]
        panel(fig,x,y,f"({chr(97+j)}) "+title,8.42)
        ax=fig.add_axes((x-.181,y-.321,.362,.27))
        ax.set_xlim(-.055,1.055)
        ax.set_xticks(WEIGHTS,labels=["0","0.25","0.5","0.75","1"])
        if j==0:
            ax.set_ylim(0,.05)
            ax.set_yticks(np.arange(0,.051,.01))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.2f}"))
        elif j==1:
            ax.set_ylim(.15,.25)
            ax.set_yticks(np.arange(.15,.251,.025))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.3f}"))
        else:
            ax.set_ylim(0,.56)
            ax.set_yticks(np.arange(0,.51,.1))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.0%}"))
        ax.grid(axis="y",color="#dfe6e9",lw=.48,zorder=-2)
        ax.axvline(.5,linestyle=(0,(3,3)),lw=.83,color="#8996a1",zorder=1)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(length=2.25,pad=2.2,width=.55)
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            tick.set_weight("semibold")
        for a,col,marker,style in zip(all_data,(BLUE,RUST),("o","D"),("-",(0,(3,1.5)))):
            series=[a["scores"][f"eta{w:g}_ks6"][metric] for w in WEIGHTS]
            ax.plot(WEIGHTS,series,marker=marker,ms=4.8 if marker=="o" else 4.4,color=col,
                    lw=1.42,mec="white",mew=.48,ls=style,zorder=3,label="Section "+a["sample"])
        if j>=2:
            ax.set_xlabel(r"Spatial weight $\eta$",weight="semibold",labelpad=3)
    fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc="center",bbox_to_anchor=(.504,.053),
               frameon=False,handlelength=2.5,columnspacing=2.6,markerscale=1.25,
               prop=dict(size=8.0,weight="semibold"),labelcolor=GRAY)
    return fig

def load_data(folder):
    info = json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    if info["figure"] != "29.4":
        raise ValueError("Wrong figure data.")
    sections = []
    arrays={}
    for sample in SAMPLES:
        a={k.split("_",1)[1]:v for k,v in arrays.items() if k.startswith(sample+"_")}
        a["sample"]=sample
        a["scores"]={k:r["10"] for k,r in info["scores"][sample].items()}
        sections.append(a)
    return sections


def main(output_dir="outputs", *, recompute=False, cmyk=False):
    folder=Path(output_dir).resolve()
    if folder.is_relative_to(DATA):
        raise ValueError("Use a separate output folder.")
    folder.mkdir(parents=True,exist_ok=True)
    if recompute:
        from reanalysis import recompute as refit
        sections=refit(folder/"reanalysis")
    else:
        sections=load_data(folder)
    fig=weights(sections)
    png=folder/(STEM+".png")
    pdf=folder/(STEM+".pdf")
    fig.savefig(png,dpi=216)
    for bar in getattr(fig,"_scale_bars",[]):
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
        bar.solids.set_linewidth(.7)
    if cmyk:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            rgb=Path(tmp)/"plot.pdf"
            fig.savefig(rgb)
            to_cmyk(rgb,pdf)
    else:
        fig.savefig(pdf)
    plt.close(fig)
    return png


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs"))
    parser.add_argument("--recompute",action="store_true",help="Rebuild both sections from study files.")
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--rgb",dest="cmyk",action="store_false")
    flags.add_argument("--cmyk",dest="cmyk",action="store_true",help="Requires Ghostscript.")
    parser.set_defaults(cmyk=False)
    print(main(**vars(parser.parse_args())).name)
