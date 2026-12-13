"""Draw six registered head trajectories per arm from checkpoint means only."""
import argparse
import csv
from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ENDPOINTS=('dot','radial')
ARMS=('F','P','T','S')
STEPS=(0,32,64,128,256,512)
FIELDS=('value','effective_tv','D','vv','ww','entropy')
LABELS=('Fixed','Head penalty','Temperature','Layer penalty')
HEADS=('#006d79','#bd5015','#6854b2')
INK='#172e43'
MUTED='#475e70'

def _data(rows):
    if isinstance(rows,(str,Path)):
        with open(rows,newline='',encoding='utf-8') as f:
            return _data(csv.DictReader(f))
    x=np.full((2,4,2,3,6,6),np.nan)
    for r in rows:
        i=ENDPOINTS.index(r['endpoint'])
        j=ARMS.index(r['kind'])
        s=STEPS.index(int(r['step']))
        l,h=int(r['layer'])-1,int(r['head'])-1
        if not (0<=l<2 and 0<=h<3):raise ValueError('need layers 1–2 and heads 1–3')
        if np.isfinite(x[i,j,l,h,s]).any():raise ValueError('duplicate checkpoint mean')
        row=np.array([float(r[k]) for k in FIELDS])
        val,tv,D,vv,ww,ent=row
        if not np.isfinite(row).all() or not (0<=tv<=1 and 0<=D<=vv+1e-9 and vv>=0 and ww>=0 and 0<=ent<=math.log(3)+1e-8):
            raise ValueError('invalid attention moments')
        if not ((-1 if j==2 else 0)<=val<=1):raise ValueError('setting outside feasible range')
        x[i,j,l,h,s]=row
    if not np.isfinite(x).all():raise ValueError('incomplete checkpoint means')
    if x[:,0,...,:2].any() or x[...,0,:2].any():raise ValueError('initial or fixed rule moved')
    if not np.allclose(x[:,3,...,0],x[:,3,:,:1,:,0],rtol=0,atol=1e-9):
        raise ValueError('inconsistent shared layer coordinates')
    if not np.allclose(x[...,0,:],x[:,:1,...,0,:],rtol=0,atol=1e-9):
        raise ValueError('initial state differs within endpoint')
    return x

def _limit(x):
    if x<=0:return 1.
    mult=10.**math.floor(math.log10(x))
    return math.ceil(x/mult*2)*mult/2

def _num(a):
    return '0' if a==0 else f'{a:.3g}'.replace('-','−')

def render(rows,output):
    """rows is a CSV path or iterable of dictionaries. output is the output image path."""
    x=_data(rows)
    limits=(_limit(x[:,[1,3],...,0].max()),_limit(abs(x[:,2,...,0]).max()),
            _limit(x[...,1].max()*100),_limit(np.sqrt(x[...,2].max())))
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
                         'axes.edgecolor':'#d8e3e7','xtick.color':MUTED,'ytick.color':MUTED}):
        fig=plt.figure(figsize=(12,13.2),facecolor='white')
        fig.text(.031,.961,'How do the six attention heads change during training?',fontsize=19,weight='bold')
        fig.text(.032,.933,'Training probe means   ·   Each trace follows one head index across updates. The same index can serve different roles across fits.',size=10,color=MUTED)
        legend=[Line2D([],[],lw=2.3,color=c,label=f'Head {i+1}') for i,c in enumerate(HEADS)]
        legend.extend([Line2D([],[],lw=1.7,color=INK,ls=s,marker=m,ms=4,label=f'Layer {i+1}') for i,(s,m) in enumerate([('-','o'),('--','s')])])
        fig.legend(handles=legend,ncol=5,frameon=False,loc='upper left',bbox_to_anchor=(.024,.921),columnspacing=2.4)
        left=[.196,.478,.76]
        width=.218
        for k,title in enumerate(('Learned setting','Attention moved (%)','Fisher residual (√D)')):
            fig.text(left[k],.859,title,weight='bold',fontsize=13)
        for i,ep in enumerate(ENDPOINTS):
            y0=.819-i*.363
            fig.text(.032,y0,ep.capitalize()+' start',weight='bold',fontsize=13)
            fig.add_artist(Line2D([.033,.978],[y0-.008]*2,color='#b9c9d1',lw=.9,transform=fig.transFigure))
            for j,kind in enumerate(ARMS):
                y=y0-.084-j*.078
                fig.text(.032,y+.032,LABELS[j],weight='bold',fontsize=10.5)
                fig.text(.032,y+.016,['F  ·  no change','P  ·  inward u','T  ·  log scale τ','S  ·  shared u'][j],size=9,color=MUTED)
                for k in range(3):
                    ax=fig.add_axes([left[k],y,width,.060])
                    vals=x[i,j,...,k]
                    if k==1: vals=100*vals
                    if k==2: vals=np.sqrt(vals)
                    high=limits[(1 if j==2 else 0) if k==0 else k+1]
                    low=-high if k==0 and j==2 else 0.
                    ax.set_xlim(-.1,5.1)
                    ax.set_ylim(low-.08*high,1.09*high)
                    ax.set_xticks(range(6),STEPS)
                    ax.set_yticks([low,0,high] if low else [0,high],[_num(z) for z in ([low,0,high] if low else [0,high])])
                    ax.spines[:].set_visible(False)
                    ax.tick_params(axis='both',length=0,labelsize=8,pad=3)
                    ax.tick_params(axis='x',labelbottom=(j==3))
                    ax.grid(axis='both',lw=.6,color='#e1e9ed')
                    ax.axhline(0,color='#b3c3ca',lw=.7)
                    if j==0 and k in (0,1):
                        ax.text(.5,.48,('Fixed at start','0% by construction')[k],color=MUTED,ha='center',transform=ax.transAxes)
                        continue
                    for l in range(2):
                        shared=(j==3 and k==0)
                        for h in range(1 if shared else 3):
                            color=INK if shared else HEADS[h]
                            ax.plot(range(6),vals[l,h],lw=1.5,marker='os'[l],markersize=3.4,
                                color=color,ls=('-', (0,(3,2)))[l],markerfacecolor='white' if l else color)
        fig.text(.032,.111,'Update numbers are equally spaced to show early training. The shared setting has one line per layer.',size=10,color=MUTED)
        fig.text(.032,.081,'Setting',weight='bold')
        fig.text(.196,.081,'u moves toward the opposite scoring rule. Positive τ sharpens attention. The two axes use different units.')
        fig.text(.032,.059,'Attention moved',weight='bold')
        fig.text(.196,.059,'Total variation after self correction, compared with resetting the rule on the same queries and keys.')
        fig.text(.032,.037,'Fisher residual',weight='bold')
        fig.text(.196,.037,'Square root of mean D. Larger values show more local penalty sensitivity that a temperature change cannot reproduce.')
        fig.savefig(output,dpi=180,facecolor='white')
        plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('output')
    args=parser.parse_args()
    render(args.csv,args.output)
