"""Paper-local adaptation of ChenLiu-1996/figures4papers scientific-figure-making.
Read SKILL.md and references/{design-theory,api,common-patterns}.md before editing.
Native printed width is 5.5 inches; text is sized for that width, not shrunk.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    'blue_main':'#0F4D92','blue_secondary':'#3775BA',
    'green_1':'#DDF3DE','green_2':'#AADCA9','green_3':'#8BCF8B',
    'red_1':'#F6CFCB','red_2':'#E9A6A1','red_strong':'#B64342',
    'neutral':'#CFCECE','highlight':'#FFD700','teal':'#42949E','violet':'#9A4D8E',
    'dark_gray':'#4D4D4D','mid_gray':'#767676',
}
@dataclass(frozen=True)
class FigureStyle:
    font_size: float = 8.4
    axes_linewidth: float = .8
    use_tex: bool = False
    font_family: tuple[str,...] = ('Arimo','Arial','Helvetica','Liberation Sans','DejaVu Sans','sans-serif')

def apply_publication_style(style:FigureStyle|None=None)->None:
    s=style or FigureStyle()
    plt.rcParams.update({
        'font.family':list(dict.fromkeys(f for f in s.font_family if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist} or f=='sans-serif')),'font.size':s.font_size,
        'axes.labelsize':8.4,'axes.titlesize':9.0,'axes.titleweight':'normal','axes.titlepad':6,
        'xtick.labelsize':7.8,'ytick.labelsize':7.8,'legend.fontsize':7.8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':s.axes_linewidth,
        'legend.frameon':False,'legend.handlelength':2.1,'legend.handletextpad':.5,
        'xtick.major.width':.7,'ytick.major.width':.7,'xtick.major.size':3.,'ytick.major.size':3.,
        'xtick.minor.visible':False,'ytick.minor.visible':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'text.usetex':s.use_tex,'mathtext.fontset':'dejavusans',
        'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'lines.linewidth':1.7,'lines.markersize':4.0,
    })

def create_subplots(nrows:int=1,ncols:int=1,figsize:tuple[float,float]|None=None,**kwargs):
    fig,axes=plt.subplots(nrows,ncols,figsize=figsize,**kwargs)
    return fig,np.asarray(axes,dtype=object).reshape(-1)

def finalize_figure(fig,out_path,formats=None,dpi:int=300,close:bool=True,pad:float=.05,**kwargs):
    path=Path(out_path);path.parent.mkdir(parents=True,exist_ok=True)
    formats=formats or ([path.suffix[1:]] if path.suffix else ['pdf','png'])
    base=path.with_suffix('') if path.suffix else path;outputs=[]
    # Deliberately preserve the native canvas: tight cropping would silently
    # change its physical width and the manuscript's effective type size.
    for fmt in formats:
        dst=base.with_suffix('.'+fmt)
        meta={'Creator':'Matplotlib; figures4papers paper-local style','CreationDate':None,'ModDate':None} if fmt=='pdf' else None
        fig.savefig(dst,dpi=dpi,facecolor='white',transparent=False,metadata=meta,**kwargs);outputs.append(dst)
    if close:plt.close(fig)
    return outputs
