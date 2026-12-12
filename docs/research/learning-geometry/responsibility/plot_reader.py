"""Build reader-learning.png using only aggregate data, NumPy and Matplotlib.

Run python -B plot_reader.py in this folder. Place TRAJECTORY.json and AGG.json
alongside this file or in its parent folder. Optionally specify the data folder
with --data. Use --width 1000 to render at a small display width.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch,Rectangle

HERE = Path(__file__).resolve().parent
W,H = 1080,990
ink='#142e46'
secondary='#465e71'
teal='#007467'
amber='#ae4820'
blue='#245f9f'
grid='#dbe3e6'
zero='#788d9d'
bg='#fbfcfa'
pale='#e9f3ef'
AGES=(0,32,128,256,512)


def saved(panel,q,left,right,age=512):
    """Positive values are log loss saved by the left arm, in millinats."""
    def cost(z):
        packet=panel['scores'][q][z[0]][str(age)][z[1]]
        assert abs(packet['nll'] - np.mean(packet['seed_nll'])) < 1e-11
        assert abs(math.log(packet['ppl']) - packet['nll']) < 1e-11
        return packet['nll']
    return 1000*(cost(right)-cost(left))


def load(root):
    a=json.loads((root/'AGG.json').read_bytes())
    d=json.loads((root/'TRAJECTORY.json').read_bytes())
    assert tuple(a['ages'])==tuple(d['ages'])==AGES and d['paired_seeds']==8
    assert a['family']==18 and a['draws']==24000 and math.isclose(a['adjusted_tail'],.025/18)
    assert a['primary']=='held' and not any(a['held']['decision']['joint'].values())
    assert a['protocol']==d['protocol_sha256']
    assert d['held']['counts']['miss']==75338 and d['held']['counts']['hit']==22966
    for key,n,g in [('held',98304,384),('joss',164288,227)]:
        p=d[key]
        assert a[key]['targets']==p['targets']==n and a[key]['groups']==p['groups']==g
        assert p['counts']['hit']+p['counts']['miss']==n
        for q in ('dot','silu'):
            for comp in ('NM_vs_NB','JM_vs_NM','CM_vs_NM','CM_vs_CC','JM_vs_JC','JM_vs_CM'):
                left,right=comp.split('_vs_')
                curves=p['savings'][q][comp]
                all_data=np.array(curves['all']['per_total'])
                expected=[saved(a[key],q,left,right,step) for step in AGES]
                np.testing.assert_allclose(all_data,expected,atol=1.e-8,rtol=0)
                by_part=np.zeros(len(AGES))
                for part in ('hit','miss'):
                    m=p['counts'][part]
                    u=np.asarray(curves[part]['per_total'])
                    np.testing.assert_allclose(u,np.array(curves[part]['conditional'])*m/n,atol=1.e-8,rtol=0)
                    by_part+=u
                np.testing.assert_allclose(by_part,all_data,atol=1.e-8,rtol=0)
            item=a[key]['tests'][q+'_JM_vs_CM']
            assert abs(item['mean']-saved(a[key],q,'JM','CM'))<1.e-8
            assert abs(np.mean(item['seeds'])-item['mean'])<1.e-8
            assert item['adjusted'][0]<0<item['adjusted'][1] and item['status']=='unresolved'
    def gain(x,y):
        return saved(a['held'],'dot',x,y)
    deploy=gain('NM','NB')
    copy=gain('CM','NM')
    joint=gain('JM','NM')
    extra=gain('JM','CM')
    assert abs(copy+extra-joint)<1.e-8
    assert abs(deploy+joint-gain('JM','NB'))<1.e-8
    triangle=[gain('CM','CC'),gain('JM','JC'),gain('JC','CC'),extra]
    interaction=triangle[1]-triangle[0]
    assert abs(interaction-(triangle[3]-triangle[2]))<1e-9
    return a,d,deploy,copy,joint,extra,triangle,interaction


def pm(x,decimals=3):
    return f'{x:+.{decimals}f}'.replace('-','−')


def plot(root,width):
    a,d,deploy,copy,joint,extra,triangle,interaction=load(root)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,
                         'axes.facecolor':bg,'axes.labelcolor':secondary,'xtick.color':secondary,
                         'ytick.color':secondary, 'axes.unicode_minus':True})
    fig=plt.figure(figsize=(W/90,H/90),dpi=90,facecolor=bg)
    texts=[]
    def label(x,y,s,size=16,c=ink,b=False,align='left',**kwargs):
        t=fig.text(x/W,1-y/H,s,fontsize=.8*size,color=c,weight='bold' if b else 'normal',
                   ha=align,va='center',**kwargs)
        texts.append(t)
    def line(x1,y1,x2,y2,color=grid,lw=1):
        fig.add_artist(Line2D([x1/W,x2/W],[1-y1/H,1-y2/H],color=color,linewidth=lw,transform=fig.transFigure))
    def area(x1,y1,x2,y2,color):
        fig.add_artist(Rectangle((x1/W,1-y2/H),(x2-x1)/W,(y2-y1)/H,facecolor=color,
                                 edgecolor='none',transform=fig.transFigure,zorder=-3))
    def arrow(x1,y1,x2,y2,c):
        fig.add_artist(FancyArrowPatch((x1/W,1-y1/H),(x2/W,1-y2/H),arrowstyle='-|>',lw=1.6,
                       mutation_scale=13,transform=fig.transFigure,color=c,shrinkA=0,shrinkB=0))
    def axis(x,y,w,h):
        ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
        ax.set_axisbelow(True)
        ax.tick_params(length=0,labelsize=11.6,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax
    def section(x,y,k,title):
        label(x,y,k,18,teal,True)
        label(x+31,y,title,20,ink,True)

    label(40,32,'LEARNING TO USE MEMORY     /     NEXT-TOKEN PREDICTION',14,teal,True)
    label(1040,32,'8 paired seeds   ·   512 training steps',15,secondary,False,'right')
    label(39,75,'A longer match helps most at prediction time',35,ink,True)
    label(40,118,'Copy pools what followed the last token. The blend gives half the memory vote to the longest match, up to four tokens.',16,secondary)
    label(40,146,'All gains are log loss saved in millinats per target. Positive values mean better predictions.',16,secondary)
    line(40,170,1040,170)

    section(40,205,'A','Where the training gain came from')
    label(40,240,'Blend training vs ordinary training, both using the blend at test.',15.5,secondary)
    label(40,264,'Web  ·  dot attention  ·  384 hosts  ·  98,304 targets',15.5,secondary)
    ax=axis(78,290,352,181)
    ax.set_xlim(-7,522)
    ax.set_ylim(-11.6,10)
    ax.set_xticks(AGES)
    ax.set_yticks([-10,-5,0,5,10])
    ax.grid(axis='y',color=grid,lw=.9)
    ax.axhline(0,color=zero,lw=1)
    curve=d['held']['savings']['dot']['JM_vs_NM']
    for key,name,color,style,m,dy in [('miss','Misses',teal,'--','s',-3),('hit','Hits',amber,':','D',0),('all','Total',ink,'-','o',5)]:
        values=curve[key]['per_total']
        ax.plot(AGES,values,ls=style,marker=m,lw=2.2 if key=='all' else 2.,color=color,
                ms=6,mec=bg,mew=.8,clip_on=False)
        y=290+181*(10-values[-1])/21.6+dy
        label(439,y,name,15,color,True)
        label(560,y,pm(values[-1],2),15,color,True,'right')
    label(252,519,'Training step',15,secondary,False,'center')
    label(40,551,'The blend gave 22,966 targets a vote. It missed 75,338.',15,secondary)
    label(40,574,'Hit and miss contributions use all targets and add to the total.',15,secondary)

    section(600,205,'B','Separate the two changes')
    label(600,240,'Web  ·  dot attention at step 512  ·  mean gains',15.5,secondary)
    label(600,288,'1   Add the blend at test',18,ink,True)
    label(1040,288,pm(deploy),19,teal,True,'right')
    label(600,318,'Keep the ordinarily trained decoder fixed.',15.5,secondary)
    line(600,345,1040,345)
    label(600,376,'2   Train with the blend',18,ink,True)
    label(1040,376,pm(joint),19,teal,True,'right')
    label(600,407,'Keep the same blend at test for both decoders.',15.5,secondary)
    area(600,432,1041,521,pale)
    label(616,455,'Ordinary training → copy training',15.7,ink)
    label(1024,455,pm(copy),17,ink,True,'right')
    label(616,494,'Copy training → blend training',15.7,ink)
    label(1024,494,pm(extra),17,ink,True,'right')
    label(600,551,'Training with one-token copy already accounts for',15,secondary)
    label(600,574,f'{100*copy/joint:.1f}% of the training gain in these fits.',15,secondary)
    line(40,600,1040,600)

    section(40,634,'C','What did the longer match add?')
    label(40,667,'Web  ·  dot attention  ·  mean gain from each switch',15.5,secondary)
    label(339,701,'READER AT EVALUATION',13,secondary,True,'center')
    label(213,731,'Copy',16,ink,True,'center')
    label(465,731,'Blend',16,ink,True,'center')
    label(40,731,'Training',15,secondary,True)
    for y,method,amt in [(762,'Copy',triangle[0]),(842,'Blend',triangle[1])]:
        label(40,y,method,17,ink,True)
        label(213,y,'●',18,ink,False,'center')
        arrow(226,y,288,y,teal)
        label(339,y,pm(amt),17,teal,True,'center')
        arrow(390,y,451,y,teal)
        label(465,y,'●',18,ink,False,'center')
    for x,amt in [(213,triangle[2]),(465,triangle[3])]:
        arrow(x,775,x,829,blue)
        label(x-10,802,pm(amt),16,blue,True,'right')
    label(40,878,'Interaction',16,ink,True)
    label(155,878,f'{triangle[1]:.3f} − {triangle[0]:.3f} = {pm(interaction)}',17,teal,True)
    label(40,905,'The added value of the longer match barely changed.',15,secondary)

    section(600,634,'D','No clear gain over copy training')
    label(600,667,'Blend vs copy training, both using the blend at test.',15.5,secondary)
    label(600,696,'Mean and adjusted interval at step 512',15,secondary)
    forest=axis(736,715,225,143)
    forest.set_xlim(-.30,.30)
    forest.set_ylim(-.55,3.55)
    forest.set_yticks([])
    forest.set_xticks([-.3,0,.3],['−0.3','0','+0.3'])
    forest.grid(axis='x',color=grid,lw=.8)
    forest.axvline(0,color=zero,lw=1)
    for y,key,q,name in [(3,'held','dot','Web    ·   Dot'),(2,'held','silu','Web    ·   SiLU'),
                         (1,'joss','dot','JOSS  ·   Dot'),(0,'joss','silu','JOSS  ·   SiLU')]:
        v=a[key]['tests'][q+'_JM_vs_CM']
        lo,hi=v['adjusted']
        x=v['mean']
        assert -.3<lo<x<hi<.3
        pos=715+(3.55-y)*143/4.1
        color=blue if key=='held' else secondary
        label(600,pos,name,15.5,color,key=='held')
        label(1040,pos,pm(x),16,color,True,'right')
        line_style='-' if key=='held' else '--'
        forest.plot([lo,hi],[y,y],c=color,lw=1.7,linestyle=line_style,marker='|',ms=8)
        forest.plot(x,y,marker='o' if q=='dot' else 's',ms=7,color=color,mec=bg,mew=.8)
    label(600,905,'Web is primary. JOSS is descriptive (227 papers).',15,secondary)
    line(40,929,1040,929)
    label(40,951,'Neither Web contrast in D cleared the rule of eight positive seeds and an adjusted lower bound above +1.',15,ink,True)
    label(40,976,'Intervals target 95% family coverage across 18 tests, with 24,000 paired resamples of seeds and hosts or papers.',14.7,secondary)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in texts:
        b=t.get_window_extent(renderer)
        assert b.x0>=20 and b.x1<=W-20 and b.y0>=0 and b.y1<=H,(t.get_text(),b.bounds)
    path=HERE/'reader-learning.png'
    fig.savefig(path,dpi=width*90/W,facecolor=bg)
    plt.close(fig)
    print(f'All displayed estimates reconciled. Saved {path.name} at {width} pixels wide.')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=HERE if (HERE/'AGG.json').exists() else HERE.parent)
    parser.add_argument('--width',type=int,default=2160)
    args=parser.parse_args()
    plot(args.data,args.width)
