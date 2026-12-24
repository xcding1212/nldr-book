"""Figure 29.1: Tissue morphology and molecular measurements."""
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
STEM = "spatial_data_audit"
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


def rowkey(fig,y,x0,x1,labels,colors,size=7.7,r=5.5):
    # Measure the text so that "Unassigned" cannot collide with the other labels.
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family="DejaVu Sans",weight="semibold",size=size)
    widths = np.array([TextPath((0,0),s,prop=fp).get_extents().width for s in labels])
    space = ((x1-x0)*364-sum(widths)-len(labels)*(r+3.2))/(len(labels)-1)
    assert space>2.5,space
    x = x0*364
    for s,c,w in zip(labels,colors,widths):
        fig.add_artist(Line2D([(x+r/2)/364],[y],transform=fig.transFigure,marker="o",
                              markeredgewidth=0,ms=r,color=c,linestyle="none"))
        fig.text((x+r+3.2)/364,y,s,ha="left",va="center",fontproperties=fp,color="#344353")
        x += r+3.2+w+space


def layer_key(fig,y):
    rowkey(fig,y,.046,.954,LABELS,LAYERS)


def tissue(fig,rect,a,colors=None,*,values=None,cmap=None,norm=None,histology=False):
    ax = fig.add_axes(rect)
    xy = a["xy"]
    margin = 1.7*a["step"]
    lo = xy.min(0)-margin
    hi = xy.max(0)+margin
    ax.set(xlim=(lo[0],hi[0]),ylim=(hi[1],lo[1]))
    ax.set_aspect("equal",adjustable="box")
    ax.set_axis_off()
    if histology:
        source = plt.imread(a["histology"])
        ax.imshow(source,origin="upper",interpolation="none")
        ax.set(xlim=(lo[0],hi[0]),ylim=(hi[1],lo[1]))
        return
    points_per_pixel = min(rect[2]*364/(hi[0]-lo[0]),rect[3]*fig.get_figheight()*72/(hi[1]-lo[1]))
    area = (a["step"]*points_per_pixel*1.025)**2
    if values is not None:
        colors = cmap(norm(values))
    ax.scatter(*xy.T,c=colors,s=area,linewidths=0,edgecolors="none",clip_on=True)


def scale(fig,cx,y,norm,cmap,ticks,labels):
    ax = fig.add_axes([cx-.176,y,.352,.019])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ax,orientation="horizontal")
    bar.outline.set_visible(False)
    fig._scale_bars = getattr(fig, "_scale_bars", []) + [bar]
    bar.ax.minorticks_off()
    bar.set_ticks(ticks,labels=labels)
    bar.ax.tick_params(length=2,pad=1.8,width=.6,labelsize=7)
    for t in bar.ax.get_xticklabels():
        t.set_weight("bold")


def audit(a):
    fig = canvas(375)
    for j,title in enumerate(("Tissue morphology","Training RNA (UMIs)","Published layers",r"$\it{MOBP}$ expression")):
        x = (.254,.746)[j%2]
        y = (.975,.492)[j//2]
        panel(fig,x,y,f"({chr(97+j)}) "+title,9.25)
        area = (x-.225,y-.369,.45,.337)
        if j==0:
            tissue(fig,area,a,histology=True)
        elif j==1:
            norm = LogNorm(500,15000)
            tissue(fig,area,a,values=a["umi"],cmap=DEPTH,norm=norm)
            scale(fig,x,y-.404,norm,DEPTH,[500,1000,2000,5000,10000],["500","1k","2k","5k","10k"])
        elif j==2:
            tissue(fig,area,a,LAYERS[a["reference"]])
        else:
            norm = Normalize(0,4)
            tissue(fig,area,a,values=a["marker_mobp"],cmap=MOL,norm=norm)
            scale(fig,x,y-.404,norm,MOL,[0,1,2,3,4],["0","1","2","3","4"])
    layer_key(fig,.018)
    return fig

def tissue_image(folder, info):
    name = "151673_histology.png"
    source = info["source"]["files"][name]
    path = Path(os.environ.get("DLPFC_RAW",folder/"raw"))/name
    if not path.exists():
        if "DLPFC_RAW" in os.environ:
            raise FileNotFoundError(path)
        path.parent.mkdir(exist_ok=True,parents=True)
        with urllib.request.urlopen(source["url"],timeout=90) as response:
            buf=response.read()
        if hashlib.sha256(buf).hexdigest()!=source["sha256"]:
            raise ValueError("Image checksum mismatch.")
        path.write_bytes(buf)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=source["sha256"]:
        raise ValueError("The cached histology image has changed.")
    return path


def load_data(folder):
    info = json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    if info["figure"] != "29.1":
        raise ValueError("Wrong figure data.")
    sections = []
    with np.load(DATA/"display.npz",allow_pickle=False) as archive:
        arrays={key:archive[key] for key in archive.files}
    for sample in SAMPLES[:1]:
        a={k.split("_",1)[1]:v for k,v in arrays.items() if k.startswith(sample+"_")}
        a["sample"]=sample
        a["scores"]={k:r["10"] for k,r in info["scores"][sample].items()}
        a["histology"]=tissue_image(folder,info)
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
    fig=audit(sections[0])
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
