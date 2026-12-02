"""Render the course's physical commonsense figure from the safe aggregate."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


INK = '#223244'
MUTED = '#4a5c70'
GRID = '#dce5ed'
COLORS = ('#53687f','#127f73','#a34926')


def means(result, slots, condition):
    readers = [result['per_reader'][i] for i in slots]
    return 100 * sum(r['continuation']['all'][condition]['character']['accuracy'] for r in readers) / len(readers)


def plot(doc, path):
    result = doc['results']
    figure = plt.figure(figsize=(12.6,5.7), facecolor='#ffffff')
    specs = figure.add_gridspec(1, 2, left=.17, right=.97, top=.73, bottom=.25, wspace=.83)
    goal, order = (figure.add_subplot(specs[0,i]) for i in range(2))
    figure.text(.037,.927,'Physical commonsense under different scoring rules',
                color=INK,size=21,weight='bold')
    figure.text(.037,.855,'All 1,838 author validation questions · same seven frozen Llama readers',
                color=MUTED,size=12.2)
    for ax in (goal,order):
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=GRID,linewidth=.8)
        for side in ('left','top','right'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#c4cfd9')
        ax.tick_params(axis='both',labelsize=11,colors=INK)
        ax.tick_params(axis='y',length=0,pad=10)
        ax.set_ylim(-.62,2.68)

    group = (('Untouched',(0,)),('KAM',(1,3,5)),('Dot',(2,4,6)))
    for y, (name,slots), color in zip((2,1,0),group,COLORS,strict=True):
        hide, full = (means(result,slots,k) for k in ('hide-goal','full'))
        goal.hlines(y,hide,full,color=color,linewidth=2.5,alpha=.64)
        goal.scatter(hide,y,s=56,color='white',edgecolor=color,linewidth=2.2,zorder=5)
        goal.scatter(full,y,s=56,color=color,zorder=5)
        goal.text(hide-.60,y,f'{hide:.2f}%',ha='right',va='center',size=10,color=color,weight='bold')
        goal.text(full+.62,y,f'{full:.2f}%',ha='left',va='center',size=10,color=color,weight='bold')
    goal.set_yticks([2,1,0],[k for k,_ in group])
    goal.set_xticks([68,72,76,80,84])
    goal.set_xlim(67.1,84.0)
    goal.set_xlabel('Character-normalized accuracy (%)',color=MUTED,size=11,labelpad=10)
    goal.set_title('Supply the physical goal',loc='left',color=INK,weight='bold',size=13,pad=12)
    goal.text(.00,-.36,'○ Goal omitted     ● Goal supplied',transform=goal.transAxes,color=MUTED,size=10)

    names = ('Standard continuation','Two letter orders, pooled','Both letter orders correct')
    summary = result['paired_uncertainty']['all']['paired_contrasts']
    keys = ('full/character/accuracy','letter/pooled','letter/both')
    order.axvline(0,color='#8997a6',linewidth=1.1,zorder=2)
    for y,k in zip((2,1,0),keys,strict=True):
        bound=summary[k]
        point=100*bound['point_KAM_minus_dot']
        lo,hi=[100*b for b in bound['fixed_seed_paired_group_interval_95']]
        color = COLORS[1] if k=='letter/both' else COLORS[0]
        order.errorbar([point],[y],xerr=[[point-lo],[hi-point]],fmt='o',color=color,elinewidth=2,
                       capsize=4,markersize=7,zorder=4)
        order.text(hi+.75,y,f'{point:+.2f}',size=10,color=color,va='center',weight='bold')
    order.set_yticks([2,1,0],names)
    order.set_xlim(-3.1,28)
    order.set_xticks([0,5,10,15,20,25])
    order.set_title('Change how success is counted',loc='left',color=INK,weight='bold',size=13,pad=12)
    order.set_xlabel('KAM minus dot accuracy (percentage points)',color=MUTED,size=11,labelpad=10)
    order.text(.00,-.36,'Bars show paired 95% intervals by source group.',transform=order.transAxes,color=MUTED,size=10)
    figure.savefig(path,dpi=175,facecolor='#ffffff',metadata={'Software':'Matplotlib · KAM research'})
    plt.close(figure)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('safe_result',type=Path)
    p.add_argument('figure',type=Path)
    args=p.parse_args()
    plot(json.loads(args.safe_result.read_bytes()),args.figure)
