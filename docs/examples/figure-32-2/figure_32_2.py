"""Redraw Figure 32.2 offline from the accompanying display data."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import PercentFormatter

import os, hashlib, shutil, argparse, subprocess
BASE=Path(__file__).resolve().parent
NAME='protein_families'
NAVY='#173858'
GRAY='#49627a'
PALE='#e8eff4'
LINE='#cbd7df'
TEAL='#007e78'
BLUE='#285d99'
ORANGE='#c3561a'
PURPLE='#74578f'
INK='#152e49'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':NAVY,
    'font.weight':'medium','axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':NAVY,'axes.labelsize':12,'axes.labelweight':'bold',
    'axes.edgecolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,
    'axes.axisbelow':True,'mathtext.fontset':'dejavusans','pdf.fonttype':42,
    'figure.facecolor':'white','legend.frameon':False})

def txt(f,x,y,t,size=13,col=NAVY,ha='left',weight='bold',**kwargs):
    return f.text(x,y,t,va='center',ha=ha,color=col,fontsize=size,weight=weight,**kwargs)

def rule(f,y,x=.017,x2=.983):
    f.add_artist(Line2D([x,x2],[y,y],lw=.95,color=LINE,transform=f.transFigure))

def key(f,x,y,labels,colors,marks,fs=11.7):
    handles=[Line2D([],[],linestyle='none',marker=m,ms=9,color=c,label=l,mew=0)
             for l,c,m in zip(labels,colors,marks)]
    f.legend(handles=handles,loc='center',bbox_to_anchor=(x,y),ncol=len(handles),
             prop={'size':fs,'weight':'bold'},columnspacing=1.14,handlelength=1,handletextpad=.41)

def save(f,j):
    for ax in f.axes:
        for label in ax.get_xticklabels()+ax.get_yticklabels():
            label.set_fontweight('bold')
    f.canvas.draw()
    r=f.canvas.get_renderer()
    for t in [*f.texts,*f.legends]:
        a,b,c,d=t.get_window_extent(r).extents
        if min(a,b,f.bbox.width-c,f.bbox.height-d)<-1: raise ValueError((j,ascii(str(t))))
    f.savefig(OUT/(NAME+'.png'),dpi=160)
    # Composite only the marker layers before print conversion; keep labels as text.
    f.set_dpi(400)
    f.canvas.draw()
    rgb=np.asarray(f.canvas.buffer_rgba())[:,:,:3]
    for ax in list(f.axes):
        if ax.axison:continue
        x0,y0,x1,y1=np.rint(ax.bbox.extents).astype(int)
        pts=rgb[len(rgb)-y1:len(rgb)-y0,x0:x1].copy()
        pos=ax.get_position()
        ax.remove()
        layer=f.add_axes(pos)
        layer.imshow(pts,interpolation='none',aspect='auto')
        layer.axis('off')
    f.savefig(OUT/(NAME+'.pdf'),dpi=400)
    plt.close(f)

def bar(f,values,limits,ticks,fmt,cmap='viridis'):
    m=matplotlib.cm.ScalarMappable(norm=Normalize(*limits),cmap=cmap)
    ax=f.add_axes([.59,.881,.376,.021])
    cb=f.colorbar(m,cax=ax,orientation='horizontal')
    cb.set_ticks(ticks,labels=[fmt(x) for x in ticks])
    cb.outline.set_visible(False)
    ax.tick_params(labelsize=10.8,pad=2,length=2)
    return m.to_rgba(values)
def maps(family):
    n=len(arrays['test_display_PCA'])
    assert n==(40 if family else 1000)
    f=plt.figure(figsize=(11.6,7.55))
    xs=[.172,.50,.828]
    for x,t in zip(xs,('PCA','Diffusion maps','UMAP')):
        txt(f,x,.962,t,16.2,ha='center')
    rule(f,.925)
    rule(f,.469)
    for v in [.336,.664]:
        for lo,hi in [(.502,.802),(.041,.341)]:
            f.add_artist(Line2D([v,v],[lo,hi],lw=.85,color='#dfe7ed',transform=f.transFigure))
    if family:
        names=['Globin','Lys/LALBA','RNase A']
        group=arrays['family']
        a=np.bincount(group)
        print('Family counts',a)
        assert sorted(a.tolist())==[7,9,24]
        markers=['o','^','s']
        palette=[TEAL,ORANGE,BLUE]
        txt(f,.024,.872,'(a)  Family annotation',14.6)
        key(f,.694,.873,[f'{t} ({v})' for t,v in zip(names,a)],palette,markers)
        top=np.array(palette)[group]
        txt(f,.024,.414,'(b)  Sequence length (residues)',14.4)
        bottom=bar(f,arrays['length'],(137,161),[137,141,145,149,153,157,161],str)
        f.axes[-1].set_position([.549,.423,.407,.021])
    else:
        txt(f,.024,.872,'(a)  Recorded assay response',14.4)
        bar(f,np.array([0.,7.]),(0,7),list(range(8)),str)
        top=arrays['inks']
        txt(f,.024,.414,'(b)  Number of substitutions',14.4)
        group=arrays['count']
        assert np.all(np.unique(group,return_counts=True)[1]==500)
        palette=[BLUE,ORANGE]
        bottom=np.array(palette)[group-3]
        key(f,.761,.415,['Three (500)','Four (500)'],palette,['o','o'],12.4)
    order=np.arange(n)
    with np.load(DATA/'display.npz',allow_pickle=False) as a:
        for x,m in zip(xs,['PCA','Diffusion','UMAP']):
            z=a['test_display_'+m]
            assert z.shape==(n,2) and np.isfinite(z).all()
            for row,(b,colors) in enumerate([(.496,top),(.039,bottom)]):
                ax=f.add_axes([x-.15,b,.30,.316])
                if family:
                    for idx,marker in enumerate(markers):
                        use=order[group[order]==idx]
                        ax.scatter(*z[use].T,marker=marker,s=[80,92,67][idx],
                                   c=colors[use],edgecolors='white',linewidths=.55,alpha=.96)
                else:
                    ax.scatter(*z[order].T,s=11.4,c=colors[order],linewidths=0,alpha=.83,rasterized=True)
                ax.set_aspect('equal',adjustable='box')
                ax.margins(.052)
                ax.set_axis_off()
    save(f,2 if family else 3)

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

def main(output_dir="outputs",cmyk=False):
    global DATA,OUT,arrays,REPORT
    DATA=BASE/"data"
    OUT=Path(output_dir)
    OUT.mkdir(parents=True,exist_ok=True)
    info=json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    for name,checksum in info["files_sha256"].items():
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=checksum:
            raise ValueError("Check the packaged file: "+name)
    REPORT=info["summary"]
    if "display.npz" in info["files_sha256"]:
        with np.load(DATA/"display.npz",allow_pickle=False) as a:
            arrays=dict(a)
    maps(True)
    if cmyk:to_cmyk(OUT/(NAME+".pdf"))
    return OUT/(NAME+".png")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmyk",action="store_true",help="Use Ghostscript for the print PDF.")
    parser.add_argument("--output-dir",default="outputs")
    args=parser.parse_args()
    print(main(args.output_dir,args.cmyk))
