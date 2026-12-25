"""Redraw Figure 32.5 offline from the accompanying display data."""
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
NAME='protein_assessment'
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
    f.savefig(OUT/(NAME+'.pdf'),dpi=400)
    plt.close(f)

NAMES={'Control':'Length','Composition':'Composition','Sequence':'Triplets + composition',
       'ESM2':'ESM-2 (320)','InputPCA':'PCA (30)','PCA':'PCA (10)',
       'Diffusion':'Diffusion (10)','UMAP':'UMAP (10)','MutationPool':'Site pooling (320)'}

def comparison():
    f=plt.figure(figsize=(12,8.45))
    panels=[
        ('balanced_accuracy','(a)  Balanced accuracy', [.4,.6,.8,1],(.32,1.035)),
        ('balanced_retrieval','(b)  Family precision at 10', [.4,.6,.8,1],(.32,1.035)),
        ('spearman','(c)  Spearman correlation', [0,.2,.4,.6],(-.02,.66)),
        ('nrmse','(d)  Normalized RMSE', [1,1.2,1.4,1.6,1.8],(.96,1.83))]
    for row,study in enumerate(['families','gb1']):
        fdata=REPORT[study]['pipelines']
        labs=NAMES.copy()
        if row:
            labs.update(Control='Substitution count',Sequence='Site indicators')
        order=[k for k in NAMES if k in fdata]
        txt(f,.023,.965-.475*row,'Protein families' if not row else 'GB1 variants',16.2)
        if not row:
            key(f,.677,.965,['Control','Uncompressed','Compressed'],[GRAY,BLUE,TEAL],['s','o','D'],11.7)
        else:
            txt(f,.974,.49,'Dashed line: training-mean predictor (1.247)',11.6,GRAY,'right','medium')
        rule(f,.932-.475*row)
        for col in range(2):
            x=.223+.398*col
            metric,title,xticks,limits=panels[row*2+col]
            txt(f,x+.127,.887-row*.475,title,13.8,ha='center')
            y=.576 if not row else .065
            ax=f.add_axes([x,y,.276,.271 if not row else .307])
            ax.set(ylim=(len(order)-.5,-.5),xlim=limits,xticks=xticks)
            ax.set_xticklabels([f'{v:.1f}' for v in xticks])
            ax.grid(axis='x',color=LINE,ls=(0,(2,3)),lw=.85)
            ax.spines[['bottom','left']].set_visible(False)
            ax.set_yticks(list(range(len(order))),[labs[k] for k in order] if not col else [])
            ax.tick_params(length=0,pad=6,labelsize=11.9)
            ax.tick_params(axis='x',labelsize=11.0,pad=4)
            if metric=='nrmse':
                ref=REPORT['gb1']['training_mean_nrmse']
                ax.axvline(ref,color=GRAY,ls=(0,(3,2)),lw=1.3)
            for i,k in enumerate(order):
                v=fdata[k][metric]
                c=TEAL if k in ('InputPCA','PCA','Diffusion','UMAP') else BLUE
                if k=='Control': c=GRAY
                ax.axhline(i,color='#e7edf2',lw=.85,zorder=0)
                ax.scatter(v,i,marker='o' if c==BLUE else ('D' if c==TEAL else 's'),
                           s=70 if c==BLUE else 54,color=c,zorder=3)
                ax.text(1.055,i,f'{v:.3f}',transform=ax.get_yaxis_transform(),va='center',
                        ha='left',weight='bold',fontsize=11.5,color=c)
    save(f,5)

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
    comparison()
    if cmyk:to_cmyk(OUT/(NAME+".pdf"))
    return OUT/(NAME+".png")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmyk",action="store_true",help="Use Ghostscript for the print PDF.")
    parser.add_argument("--output-dir",default="outputs")
    args=parser.parse_args()
    print(main(args.output_dir,args.cmyk))
