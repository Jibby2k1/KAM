"""Regenerate from aggregate CSVs with NumPy and Matplotlib."""
import csv
from pathlib import Path
import numpy as np, matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
def rows(name):return list(csv.DictReader((P/name).open()))
hits={(int(r['updates']),r['optimizer'],r['arm'],float(r['factor'])):int(r['joint_hits'])
      for r in rows('counts.csv') if r['model']=='temper'}
gains={(r['reference'],r['optimizer'],round(float(r['scale']),6)):
       np.array([float(r[k]) for k in ('gain','lower','upper')]) for r in rows('gains.csv') if int(r['updates'])==1536}
ink='#162f43';grey='#455969';grid='#e2eaec';green='#207451'
colors={'sgd':'#006a94','adam':'#bc5116'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'xtick.color':ink,
                     'ytick.color':grey,'axes.labelcolor':ink,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':grid,'axes.axisbelow':True})
fig=plt.figure(figsize=(13,9.6))
fig.text(.046,.95,'A different way to train the same query extends its range',size=20,weight='bold')
fig.text(.046,.913,'With the revised SiLU training rule, the 1.4× and 2.4× pairs pass only after the longer schedule.',size=13)
fig.legend(handles=[Line2D([],[],marker='o',lw=0,color=c,label=o) for c,o in zip(colors.values(),['SGD','Adam'])]+[
    Line2D([],[],marker='o',lw=0,color=ink,markerfacecolor='white',label='Single scale'),
    Line2D([],[],marker='o',lw=0,color=ink,label='Three scales'),Line2D([],[],color=green,ls='--',label='410 required')],
    ncol=5,frameon=False,loc='center',bbox_to_anchor=(.5,.865))
factors=[1.4,2,2.4,3.25,7.5]
labels=['1.4×\nheld','2×\ntrained','2.4×\nheld','3.25×\nheld','7.5×\nheld']
for col,step in enumerate([512,1536]):
    a=fig.add_axes([.085+.482*col,.553,.406,.245])
    a.set_title(['Primary test  ·  512 updates','Extension  ·  1,536 updates'][col],fontsize=14,weight='bold',pad=10)
    a.set_ylim(-20,574);a.set_xlim(-.5,4.5)
    a.axvspan(.5,1.5,color='#eff4f7',zorder=-3)
    a.set_yticks([0,128,256,410,512])
    a.set_xticks(range(5),labels)
    a.tick_params(length=0,pad=6)
    a.grid(axis='y',color=grid)
    a.axhline(410,ls='--',color=green,lw=1.5)
    a.get_yticklabels()[3].set_color(green)
    a.get_xticklabels()[1].set_weight('bold')
    if not col:a.set_ylabel('Stable streams out of 512',labelpad=7)
    for j,(opt,c) in enumerate(colors.items()):
        for i,f in enumerate(factors):
            x=i+(.165 if j else -.165)
            y,z=[hits[step,opt,k,f] for k in ('single','mixed')]
            a.plot([x,x],[y,z],color=c,alpha=.65,lw=2)
            a.plot(x,y,'o',mfc='white',mec=c,mew=1.6,ms=8)
            a.plot(x,z,'o',color=c,ms=6)
            a.text(x,max(y,z)+(44 if z==376 else 17),str(z),color=c,weight='bold',size=10.2,ha='center',va='bottom')
fig.text(.046,.456,'At 2.4×, three-scale training clearly reduces drift. The loss gain is less certain.',size=15,weight='bold')
fig.text(.046,.419,'Paired reductions after 1,536 updates. Positive values favor training at three scales. Dashed lines mark required gains.',size=11.3)
for j,(ref,title,limit,unit) in enumerate([('single_loss','Excess loss reduction  ·  millinats',1,1),('single_D','Drift reduction  ·  percentage points',.5,100)]):
    a=fig.add_axes([.147+.462*j,.158,.345,.183])
    a.set_title(title,size=12.2,weight='bold',pad=13)
    a.axvline(limit,ls='--',color=green,lw=1.6)
    a.set_yticks([3,2,1,0],['SGD   2.4×','SGD   1/2.4×','Adam   2.4×','Adam   1/2.4×'])
    a.set_ylim(-.6,3.6);a.tick_params(length=0,pad=6)
    a.set_xlim((-1.1,14.6) if j==0 else (-.08,2.15))
    a.grid(axis='x',color=grid);a.axvline(0,color='#8599a3',lw=1)
    for k,(opt,s) in enumerate([('sgd',2.4),('sgd',1/2.4),('adam',2.4),('adam',1/2.4)]):
        avg,lo,hi=unit*gains[ref,opt,round(s,6)]
        a.errorbar(avg,3-k,xerr=[[avg-lo],[hi-avg]],color=colors[opt],lw=1.8,capsize=4,marker='o',ms=6)
fig.text(.046,.075,'Top labels count mixed streams that passed the interaction and drift checks in both directions. Each optimizer needs 410.',size=11)
fig.text(.046,.042,'Bottom whiskers show paired differences ± 4 standard errors. Every lower limit must exceed its threshold for attribution.',color=grey,size=11)
fig.savefig(P/'temper.png',dpi=150,facecolor='white')
