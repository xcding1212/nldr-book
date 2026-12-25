"""Redraw Figure 32.4 offline from the accompanying display data."""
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
NAME='protein_profiles'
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

def retention():
    f=plt.figure(figsize=(11.8,4.72))
    table=pd.read_csv(DATA/'overlap_counts.csv')
    use=table['method'].tolist()
    counts=table.iloc[:,1:].to_numpy(int)
    avg=counts @ np.arange(11)/400
    assert np.all(counts.sum(1)==40)
    print('Per-query overlap counts:',counts.tolist())
    txt(f,.424,.914,'(a)  Shared neighbors per query',14.5,ha='center')
    txt(f,.842,.914,'(b)  Mean overlap',14.5,ha='center')
    ax=f.add_axes([.224,.272,.434,.54])
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('counts',['#eff3f6','#a0d8cf','#278780','#153e63'])
    ax.imshow(np.sqrt(counts),cmap=cmap,aspect='auto',vmin=0,vmax=np.sqrt(40))
    for i,row in enumerate(counts):
        for j,v in enumerate(row):
            if v:
                ax.text(j,i,str(v),weight='bold',ha='center',va='center',
                        color='white' if v>=14 else INK,fontsize=11.8)
    ax.set_xticks(range(11))
    ax.set_yticks(range(5),[NAMES[k] for k in use])
    ax.tick_params(length=0,labelsize=11.8,pad=6)
    ax.set_xticks(np.arange(.5,10.5),minor=True)
    ax.set_yticks(np.arange(.5,4.5),minor=True)
    ax.grid(which='minor',color='white',lw=1.8)
    ax.tick_params(which='minor',length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_xlabel('Number shared with the ESM-2 list',labelpad=5)
    ax=f.add_axes([.709,.272,.194,.54])
    ax.set(ylim=(4.5,-.5),xlim=(0,1.045),yticks=[],xticks=[0,.5,1])
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.spines['left'].set_visible(False)
    ax.tick_params(labelsize=11)
    for i,(k,v) in enumerate(zip(use,avg)):
        c=BLUE if k=='ESM2' else TEAL
        ax.plot([0,1],[i,i],lw=1.1,color=LINE)
        ax.plot([0,v],[i,i],lw=2.4,color=c)
        ax.plot(v,i,marker='o',color=c,ms=9,clip_on=False)
        ax.text(1.11,i, ('100%' if k=='ESM2' else f'{v*100:.2f}'.rstrip('0').rstrip('.')+'%'),
            weight='bold',ha='left',va='center',fontsize=12,color=c)
    ax.set_xlabel('Mean fraction shared',labelpad=5)
    txt(f,.50,.048,'Each row counts 40 test proteins. Blank cells indicate zero. All five classifiers were correct on all 40.',
        11.3,GRAY,'center','medium')
    save(f,4)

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
    retention()
    if cmyk:to_cmyk(OUT/(NAME+".pdf"))
    return OUT/(NAME+".png")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmyk",action="store_true",help="Use Ghostscript for the print PDF.")
    parser.add_argument("--output-dir",default="outputs")
    args=parser.parse_args()
    print(main(args.output_dir,args.cmyk))
