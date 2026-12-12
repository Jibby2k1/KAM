"""Validate entropy intervention summaries and render two accounting views."""
import argparse
import json
from math import exp
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK='#142f44'
GRAY='#476277'
RULE='#cedbe4'
BLUE='#305eae'
GREEN='#00786c'
RED='#a24321'
ROLES=[('diagnostic','Web diagnostic'),('apnic','APNIC'),('datacite','DataCite')]
CONTROL=[('zero','Fit mean',GREEN,'D'),('reverse','Reflected',RED,'s'),('sham','Permuted',BLUE,'o')]


def check(table):
    def close(a,b):
        assert abs(a-b)<1e-9,(a,b)
    outcomes=[]
    for (key,_),n in zip(ROLES,(53999,68510,36896)):
        s=table['scores'][key]
        assert s['counts']['all']==n
        assert s['counts']['hit']+s['counts']['miss']==n
        assert max(s['max_binary_error'],s['max_support_error'])<1e-10
        assert s['max_drift']<1e-9
        assert max(s['assigned'])<=s['counts']['eligible']<=n
        v=s['concentration']
        close(v['gap']['mean'],v['kl']['mean']+v['tilt']['mean'])
        assert abs(v['tilt']['mean'])<=v['bound']['mean']+1e-10
        for k,_,_,_ in CONTROL:
            t=s['gap_over'][k]
            levels=s['levels']
            close(exp(levels[k]['token']),levels[k]['ppl'])
            g=t['all']['gain']
            close(g['mean'],levels[k]['event']-levels['gap']['event'])
            close(g['mean'],levels[k]['token']-levels['gap']['token'])
            for j in ('all','eligible','hit_per_total','miss_per_total'):
                q=t[j]
                close(q['alignment']['mean']-q['kl']['mean'],q['gain']['mean'])
                for f in ('alignment','kl','gain'):
                    close(mean(q[f]['by_seed']),q[f]['mean'])
                    assert q[f]['draws']==4000 and q[f]['interval'][0]<=q[f]['interval'][1]
                for a,b,c in zip(q['alignment']['by_seed'],q['kl']['by_seed'],q['gain']['by_seed']):
                    close(a-b,c)
                    assert b>=-1e-10
            for f in ('alignment','kl','gain'):
                close(t['all'][f]['mean'],t['hit_per_total'][f]['mean']+t['miss_per_total'][f]['mean'])
                close(t['eligible'][f]['mean']*s['counts']['eligible']/n,t['all'][f]['mean'])
            flag=min(g['by_seed'])>0 and g['interval'][0]>0
            assert flag==t['consistent']
            if key!='diagnostic':outcomes.append(flag)
    assert len(outcomes)==6 and all(outcomes)==table['consistent']


def plot(table,destination):
    check(table)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,'text.color':INK,
        'axes.titlecolor':INK,'xtick.major.size':0,'ytick.major.size':0})
    fig=plt.figure(figsize=(15,7.8),facecolor='white')
    fig.text(.055,.91,'Does the entropy signal move predictions in the right direction?',size=21,weight='bold')
    fig.text(.055,.846,'Freeze all nine weights. Replace only the entropy gap between two forecasts over remembered tokens.',size=14,color=GRAY)
    layout=fig.add_gridspec(1,2,left=.163,right=.955,top=.69,bottom=.295,wspace=.23)
    costax,controlax=(fig.add_subplot(layout[0,i]) for i in range(2))
    costax.set_title('From the fit mean to the observed gap',weight='bold',size=14,pad=18)
    controlax.set_title('Gain over each replacement',weight='bold',size=14,pad=18)
    for ax in (costax,controlax):
        ax.set_ylim(-.55,2.55)
        ax.set_yticks([2,1,0],[name for _,name in ROLES] if ax==costax else [])
        ax.axvline(0,color=INK,lw=1.1,zorder=0)
        ax.grid(axis='x',color=RULE,alpha=.75)
        ax.set_axisbelow(True)
        ax.set_xlabel('Millinats per token',labelpad=12)
    extent=0.
    for idx,(key,name) in enumerate(ROLES):
        y=2-idx
        rec=table['scores'][key]['gap_over']
        full=rec['zero']['all']
        a,c,g=(1000*full[k]['mean'] for k in ('alignment','kl','gain'))
        extent=max(extent,abs(a),abs(g))
        costax.barh(y+.12,a,height=.19,color=BLUE)
        costax.barh(y-.12,-c,left=a,height=.19,color=RED)
        costax.plot([g,g],[y-.31,y+.29],color=GREEN,lw=2.2)
        costax.text(a+.8,y+.12,f'{a:+.1f}',ha='left',va='center',fontsize=10.5,color=BLUE,weight='bold')
        costax.text(g+c/2,y-.12,f'−{c:.1f}',ha='center',va='center',fontsize=10.5,color='white',weight='bold')
        costax.text(g-.8,y-.12,f'{g:+.1f}',ha='right',va='center',fontsize=10.5,color=GREEN,weight='bold')
        for j,(k,label,color,marker) in enumerate(CONTROL):
            f=rec[k]['all']['gain']
            lo,hi=[1000*p for p in f['interval']]
            p=1000*f['mean']
            b=y+.24-.24*j
            controlax.plot([lo,hi],[b,b],color=color,lw=2.3)
            controlax.scatter([p],[b],marker=marker,color=color,s=86,edgecolor='white',lw=1,zorder=3)
    costax.set_xlim(min(0,costax.get_xlim()[0]),extent*1.19)
    controlax.set_xlim(min(0,controlax.get_xlim()[0]),controlax.get_xlim()[1])
    handles=[Line2D([0],[0],lw=5,ls='-',color=c,label=n) for n,c in [('Alignment',BLUE),('KL cost',RED),('Net gain',GREEN)]]
    costax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.26),frameon=False,ncols=3,fontsize=11,
                  columnspacing=1.5,handlelength=1.25)
    handles=[Line2D([0],[0],lw=1.5,ls='-',color=c,marker=m,ms=6,label=n) for _,n,c,m in CONTROL]
    controlax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.26),frameon=False,ncols=3,fontsize=11,
                     columnspacing=1.25,handlelength=1.2)
    fig.text(.055,.079,'Alignment measures whether the change follows the original errors. The KL cost measures how far the hit probability moved.',size=11,color=GRAY)
    fig.text(.055,.038,'Paired 95% intervals resample hosts or dates. They condition on the three fitted heads and fixed permutations. All panels were opened earlier.',size=10.7,color=GRAY)
    fig.savefig(destination,dpi=135,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    plot(json.loads(args.table.read_text()),args.destination)
