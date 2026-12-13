"""Render registered paired savings separately from within-document accounting."""
import csv
import math
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SOURCES = dict(wire='Reuters', reviews='Reviews', xsum='XSum', arxiv='arXiv',
               c4='C4', books='Books', manuals='Manuals', reports='Reports',
               external='BillSum')
PANELS = {'CA':'vs odds alone', 'CH':'vs raw state', 'CL':'vs one-step lag',
          'Cnet':'Centered state', 'Hnet':'Raw state'}
MODELS = {'dot':('#08766a','s'), 'radial':('#a94815','o')}
INK = '#112e49'
MUTED = '#415f73'

def read(path):
    values = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key = row['model'], row['source'], row['contrast']
            vals = tuple(1000 * float(row[k]) for k in ('lo','estimate','hi'))
            if key in values or not all(map(math.isfinite, vals)) or vals[0] > vals[2]:
                raise ValueError(f'Invalid or duplicate estimate for {key}')
            values[key] = vals
    if set(values) != set(product(MODELS, SOURCES, PANELS)):
        raise ValueError('Expected the 90 registered model, source and contrast combinations')
    return values

def render(values, path):
    fig = plt.figure(figsize=(15,7.6), facecolor='white')
    fig.text(.027,.925,'Does a running average improve rare-token prediction?',
             color=INK, weight='bold', fontsize=22)
    fig.text(.027,.866,'Bits per 1,000 scored bytes    •    Nine paired starts    •    Each column has its own scale',
             fontsize=13, color=MUTED)
    lefts = [.111,.282,.453,.655,.826]
    width = .153
    for l,r,title,subtitle in [
        (0,2,'Savings from causal centering','Positive values favor the running correction.'),
        (3,4,'Within-document alignment','Each term subtracts the full KL cost.')]:
        x = (lefts[l]+lefts[r]+width)/2
        fig.text(x,.790,title,ha='center',fontsize=15,weight='bold',color=INK)
        fig.text(x,.75,subtitle,ha='center',fontsize=11,color=MUTED)
    fig.add_artist(plt.Line2D([.6305,.6305],[.138,.81],transform=fig.transFigure,color='#c5d4de'))
    for k,(code,title) in enumerate(PANELS.items()):
        ax = fig.add_axes([lefts[k],.192,width,.49])
        ax.set_title(title, fontsize=12, weight='bold', color=INK, pad=9)
        for i in range(0,9,2):
            ax.axhspan(i-.5,i+.5,color='#eff4f7' if k<3 else '#f3f1f8',zorder=-2)
        for y in [4.5,7.5]:
            ax.axhline(y, color='#bdcbd6', lw=1)
        ax.axvline(0, color='#708695', lw=1.05)
        for i,source in enumerate(SOURCES):
            for j,(model,(color,shape)) in enumerate(MODELS.items()):
                y = i+.34*(j-.5)
                lo,x,hi = values[model,source,code]
                ax.plot([lo,hi],[y,y],color=color,lw=1.5)
                ax.scatter([x],[y],s=30,marker=shape,edgecolors=color,zorder=3,
                           facecolors='white' if lo<=0<=hi else color)
        ax.set_yticks(range(9),list(SOURCES.values()) if k==0 else ['']*9)
        ax.set_ylim(8.5,-.5)
        ax.margins(x=.09)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#91a3b2')
        ax.tick_params(axis='y',length=0,pad=11,labelsize=11,colors=INK)
        ax.tick_params(axis='x',length=3,labelsize=10,colors=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
    for x, (m,(color,marker)) in zip([.031,.12],MODELS.items()):
        fig.add_artist(plt.Line2D([x],[.094],transform=fig.transFigure,
                                 marker=marker,color=color,linestyle='none',markersize=7))
        fig.text(x+.013,.094,m.capitalize(),color=INK,fontsize=11,va='center')
    fig.text(.224,.094,'Hollow markers indicate intervals containing zero. Bounds adjust for 90 comparisons.',
             color=INK,fontsize=11,va='center')
    fig.text(.027,.034,'The two right columns isolate a component of the change relative to odds alone. A positive component can coexist with an overall loss.',
        fontsize=10.6,color=MUTED)
    fig.savefig(path,dpi=150)
    plt.close(fig)

if __name__=='__main__':
    render(read(Path('tests.csv')),Path('causal.png'))
