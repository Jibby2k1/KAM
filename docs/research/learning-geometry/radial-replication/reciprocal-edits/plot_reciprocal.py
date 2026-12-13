"""Plot local reciprocal results using aggregate CSVs only.

Run python -B plot_reciprocal.py to write reciprocal.png and reciprocal.svg.
Use --self-test to render a synthetic dataset in memory. An optional path
after --self-test saves a clearly labeled preview for visual inspection.
"""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAVY = '#132e45'
GRAY = '#506778'
GHOST = '#dbe3e8'
SHADE = '#e9f3f1'
PAPER = '#fcfcfb'
GROUP = {'aligned':('Fitted map','#006f70','o'),
         'conjugate':('Conjugated control','#ae4b19','D')}
STEPS = ('slope','0.5','1','-1')
LABELS = ('Slope','+½','+1','−1')


def records(name):
    with Path(name+'.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def read(cells,tests):
    assert len(cells)==576 and len(tests)==33
    arrays = {}
    for m in GROUP:
        chosen = [r for r in cells if r['map']==m and float(r['step'])==1.]
        assert len({(r['width'],r['arch'],r['start'],r['order']) for r in chosen})==len(chosen)==96
        values = np.array([[float(r[k]) for k in
                            ('cc_gain','cs_gain','cc_linear','cs_linear')] for r in chosen])
        assert np.isfinite(values).all()
        arrays[m] = values*1000
    intervals = {}
    for r in tests:
        key = (r['map'],r['step'],r['metric'])
        assert key not in intervals
        intervals[key] = [float(r[k]) if r[k] not in ('',None) else np.nan
                          for k in ('estimate','lo','hi')]
    for m,x in arrays.items():
        a,b,u,v = x.T
        gross = np.mean(abs(a)+abs(b))
        opp = np.mean(((a>1e-7)&(b< -1e-7))|((b>1e-7)&(a< -1e-7)))
        check = {'opposition':opp}
        if gross>1e-7:
            check['cancellation'] = 1-np.mean(abs(a+b))/gross
            check['fidelity'] = 1-np.mean(abs(a-u)+abs(b-v))/gross
        for key,val in check.items():
            np.testing.assert_allclose(val,intervals[m,'1',key][0],atol=1e-10,rtol=0)
    return arrays,intervals


def axis_style(ax):
    ax.spines[:].set_visible(False)
    ax.set_facecolor(PAPER)
    ax.tick_params(axis='both',length=0,pad=5,labelsize=10,colors=GRAY)
    ax.set_axisbelow(True)


def scatter(ax,data,bound,m=None):
    axis_style(ax)
    ax.set(xlim=(-bound,bound),ylim=(-bound,bound))
    ax.set_aspect('equal',adjustable='box')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True))
    ax.axhline(0,color='#8496a3',lw=.8)
    ax.axvline(0,color='#8496a3',lw=.8)
    d = np.array([-bound,bound])
    if m is not None:
        title,col,marker = GROUP[m]
        a,b,u,v = data[m].T
        ax.fill_between([-bound,0],0,bound,color=SHADE,zorder=-3)
        ax.fill_between([0,bound],-bound,0,color=SHADE,zorder=-3)
        ax.plot(d,-d,'--',color=GRAY,lw=1.15,zorder=-1)
        ax.plot(np.stack([u,a]),np.stack([v,b]),color=col,lw=.75,alpha=.46,zorder=1)
        ax.scatter(a,b,color=col,s=20,alpha=.70,lw=0,marker=marker,zorder=2)
        ax.scatter(u,v,facecolors='none',edgecolors=NAVY,s=28,alpha=.6,lw=.85,zorder=3)
        ax.set_xlabel('CC reader gain',fontsize=11)
        ax.set_ylabel('CS reader gain',fontsize=11)
    else:
        title = 'Does the slope predict the edit?'
        ax.plot(d,d,'--',color=GRAY,lw=1.15,zorder=-1)
        for name,(_,col,marker) in GROUP.items():
            a,b,u,v = data[name].T
            ax.scatter(np.r_[u,v],np.r_[a,b],s=16,alpha=.48,color=col,marker=marker,lw=0)
        ax.set_xlabel('Predicted gain',fontsize=11)
        ax.set_ylabel('Measured gain',fontsize=11)
    ax.set_title(title,loc='left',fontsize=14,pad=13,fontweight='bold')


def forest(ax,intervals,metric,title,explanation):
    axis_style(ax)
    ax.set_title(title,loc='left',fontsize=14,pad=28,fontweight='bold')
    ax.text(0,1.04,explanation,ha='left',va='bottom',transform=ax.transAxes,
            fontsize=10,color=GRAY)
    ids = range(1 if metric=='fidelity' else 0,4)
    ax.set_ylim(3.5,min(ids)-.5)
    ax.set_yticks(list(ids),[LABELS[i] for i in ids])
    target = .75 if metric=='fidelity' else .5
    ax.axvline(target,ls='--',lw=1.25,color=NAVY)
    extents = [0,1]
    for j,(m,(_,col,marker)) in enumerate(GROUP.items()):
        for i in ids:
            x,lo,hi = intervals[m,STEPS[i],metric]
            y = i+(j-.5)*.31
            if np.isfinite([x,lo,hi]).all():
                extents.extend([x,lo,hi])
                ax.hlines(y,lo,hi,color=col,lw=2)
                ax.vlines([lo,hi],y-.055,y+.055,color=col,lw=1.3)
                ax.scatter(x,y,s=44,marker=marker,color=col,edgecolors=PAPER,lw=.65,zorder=3)
            else:
                ax.text(.03,y,'Undefined',transform=ax.get_yaxis_transform(),color=col,va='center',fontsize=9)
    ax.grid(axis='x',color=GHOST,lw=.8)
    lo,hi = min(extents),max(extents)
    ax.set_xlim(lo-.04*(hi-lo),hi+.04*(hi-lo))
    if lo>=0:
        ax.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for y in list(ids)[1:]:
        ax.axhline(y-.5,color=GHOST,lw=.55)
    x,lo,hi = intervals['difference','1',metric]
    delta = f'{x:+.3f} [{lo:+.3f}, {hi:+.3f}]' if np.isfinite([x,lo,hi]).all() else 'undefined'
    ax.text(0,-.25,'At +1, fitted − control   '+delta,fontsize=9.9,fontweight='bold',
            transform=ax.transAxes,ha='left',va='center',color=NAVY)


def render(cells,tests,synthetic=False):
    arrays,intervals = read(cells,tests)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelcolor':NAVY,
                         'text.color':NAVY,'axes.titlecolor':NAVY,
                         'svg.fonttype':'none','svg.hashsalt':'reciprocal-v1'})
    fig = plt.figure(figsize=(16,11),facecolor=PAPER)
    label = 'SYNTHETIC FIXTURE' if synthetic else 'KAM   /   MECHANISTIC STUDY'
    fig.text(.049,.964,label+'     •     RECIPROCAL STATE EDITS',fontsize=11,
             fontweight='bold',color='#006f70')
    fig.text(.049,.915,'When one reader gains, does the other lose?',fontsize=28,fontweight='bold')
    fig.text(.049,.88,'At the full step (+1), each point on the left and center pairs two readers. '
             'Gain is NLL saved against the unaligned donor, in millinats per target.',fontsize=12,color=GRAY)
    upper = fig.add_gridspec(1,3,left=.046,right=.985,top=.809,bottom=.506,wspace=.16)
    bound = max(1e-6,1.09*max(abs(x).max() for x in arrays.values()))
    for i,m in enumerate((*GROUP,None)):
        scatter(fig.add_subplot(upper[i]),arrays,bound,m)
    handles = [Line2D([],[],marker=mk,ls='',color=c,markersize=7,label=name)
               for name,c,mk in GROUP.values()]
    handles.extend([Line2D([],[],marker='o',ls='',mfc='none',mec=NAVY,markersize=7,
                           label='Slope prediction (first two plots)'),
                    Patch(facecolor=SHADE,label='Opposite signs')])
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.426),frameon=False,
               ncol=4,fontsize=11,columnspacing=2.5)
    fig.text(.5,.395,'Filled marks show measurements. Segments join each prediction to its measurement. '
             'Dashed lines show exact cancellation on the left and center, exact prediction on the right.',
             ha='center',fontsize=10,color=GRAY)
    lower = fig.add_gridspec(1,3,left=.078,right=.952,top=.303,bottom=.143,wspace=.27)
    for i,args in enumerate([
        ('opposition','Opposite signs','Fraction of pairs with one winner and one loser'),
        ('cancellation','Cancellation','Share of absolute gain and loss that cancels'),
        ('fidelity','Linear fidelity','One minus relative absolute prediction error')]):
        forest(fig.add_subplot(lower[i]),intervals,*args)
    fig.text(.049,.062,'Bars and brackets give nominal 95% familywise intervals for 33 tests. '
             'Dashed cutoffs are 0.50 for opposition and cancellation and 0.75 for fidelity.',
             color=GRAY,fontsize=10.5)
    fig.text(.049,.035,'Illustrative fixture only. 96 pairs, 17 artificial reports, 500 bootstrap draws. No study data.' if synthetic else '96 paired fits share 6 starts, 4 orders and 1,024 reports. '
             '50,000 paired bootstrap draws. CC and CS refer to clamped and signed second-layer training. '
             'Exploratory analysis on an opened panel.',color=GRAY,fontsize=10.5)
    return fig


def fixture():
    # Construct mock tables from scratch in memory without loading experimental data.
    import infer
    rng = np.random.default_rng(14)
    shape = (6,4,2,2,2,2,17)
    d = rng.normal(0,.001,shape)
    d[...,1,0,:] = -.8*d[...,0,0,:]+rng.normal(0,.00015,d[...,0,0,:].shape)
    loss = np.full((*shape[:-1],4,17),4.)
    loss[...,1:,:] += d[...,None,:]*infer.T[:,None]+rng.normal(0,.00025,loss[...,1:,:].shape)
    tables = infer.tables(loss,d,d*d,500)
    return tables['cells'],tables['tests']


if __name__=='__main__':
    if sys.argv[1:2]==['--self-test']:
        fig=render(*fixture(),synthetic=True)
        fig.canvas.draw()
        if len(sys.argv)==3:
            fig.savefig(sys.argv[2],dpi=85)
        print('Synthetic reciprocal figure rendered.')
    elif not sys.argv[1:]:
        fig=render(records('cells'),records('tests'))
        fig.savefig('reciprocal.png',dpi=180)
        fig.savefig('reciprocal.svg',metadata={'Date':None})
    else:
        raise SystemExit('Expected no arguments or --self-test [preview.png]')
    plt.close(fig)
