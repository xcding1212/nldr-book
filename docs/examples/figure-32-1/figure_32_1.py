"""Redraw Figure 32.1 offline from the accompanying display data."""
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
NAME='protein_sources'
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

def schematic():
    # Illustrative symbols only. No contextual values are simulated.
    f=plt.figure(figsize=(11.6,6.85))
    sequences=['ACDGACA','AGDCACA']
    ink={'A':BLUE,'C':TEAL,'D':PURPLE,'G':ORANGE}
    letters='ACDG'
    def box(x,y,w,h,color):
        f.add_artist(Rectangle((x-w/2,y-h/2),w,h,transform=f.transFigure,
                                facecolor=color,edgecolor='none',zorder=0))
    def seg(x1,y1,x2,y2,c=LINE,lw=1.1):
        f.add_artist(Line2D([x1,x2],[y1,y2],color=c,lw=lw,transform=f.transFigure,zorder=1))
    def center(x,y,label,fs=14,c=NAVY,wt='bold',**kw):
        txt(f,x,y,label,fs,c,'center',wt,**kw)
    def left(y,title,subtitle):
        txt(f,.019,y,title,14.2)
        txt(f,.019,y-.056,subtitle,11.8,GRAY,weight='medium')
    left(.900,'Input','Two toy strings')
    left(.655,'(a)  Composition','Residue frequencies')
    left(.434,'(b)  Triplets','Overlapping words')
    left(.227,'(c)  Context','Frozen encoder')
    for y in [.802,.514,.329]: rule(f,y)
    for s,x,j in zip(sequences,[.424,.808],[1,2]):
        center(x,.96,f'Sequence {j}',15)
        cells=np.linspace(x-.147,x+.147,len(s))
        for i,(r,z) in enumerate(zip(s,cells)):
            diff=i in (1,3)
            box(z,.87,.043,.079,ink[r] if diff else PALE)
            center(z,.87,r,15.8,'white' if diff else NAVY)
        for r,z in zip(letters,np.linspace(x-.119,x+.119,4)):
            n=s.count(r)
            h=n*.04
            box(z,.583+h/2,.042,h,ink[r])
            center(z,.549,r,12.2)
            center(z,.587+h+.029,f'{n}/7',11.5,GRAY)
        seg(x-.157,.583,x+.157,.583,GRAY,.8)
        for i,z in enumerate(np.linspace(x-.138,x+.138,5)):
            word=s[i:i+3]
            same=word==sequences[1][i:i+3]==sequences[0][i:i+3]
            box(z,.419,.062,.071,'#d5ede9' if same else PALE)
            center(z,.419,word,13.3,TEAL if same else NAVY,fontfamily='DejaVu Sans Mono')
        for i,z in enumerate(cells,1):
            seg(z,.226,x,.141,'#98b6c6',1.1)
            center(z,.264,rf'$h_{{{i}}}^{{({j})}}$',13.6,INK)
        f.add_artist(FancyArrowPatch((x,.148),(x,.113),transform=f.transFigure,
                     arrowstyle='-|>',lw=1.45,color=TEAL,mutation_scale=12))
        center(x,.069,rf'$\bar{{h}}^{{({j})}} = \frac{{1}}{{7}}\sum_{{r=1}}^7 h_r^{{({j})}}$',14.5,TEAL)
    save(f,1)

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
    schematic()
    if cmyk:to_cmyk(OUT/(NAME+".pdf"))
    return OUT/(NAME+".png")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmyk",action="store_true",help="Use Ghostscript for the print PDF.")
    parser.add_argument("--output-dir",default="outputs")
    args=parser.parse_args()
    print(main(args.output_dir,args.cmyk))
