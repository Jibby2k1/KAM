import csv
import matplotlib.pyplot as plt
import numpy as np
def rows(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
g=rows('geometry')
tests=rows('tests')
ink='#173448'
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.8),gridspec_kw={'width_ratios':[1,1.08]})
fig.subplots_adjust(top=.715,bottom=.23,left=.08,right=.97,wspace=.46)
fig.text(.045,.9,'Does moving past zero improve prediction?',fontsize=21,weight='bold',color=ink)
fig.text(.045,.814,'One new source   ·   World Bank working papers   ·   24 paired fits per model',color=ink,fontsize=12)
for arch,c,mark,u in [('dot','#235d91','o',.14),('radial','#b54c1a','D',-.14)]:
 for l,style in [(1,'--'),(2,'-')]:
  x=[0,32,128,512,1024,1536,2048]
  y=[100*np.mean([float(r['negative_share']) for r in g if r['arch']=='s'+arch and int(r['layer'])==l and int(r['step'])==j]) for j in x]
  a.plot(range(7),y,c=c,ls=style,marker=mark,lw=2,label=arch.capitalize()+' layer '+str(l))
 for i,ref in enumerate('lcb'):
  r=next(q for q in tests if q['contrast']==ref+arch+'-s'+arch and q['metric']=='cal')
  x,lo,hi=[1000*float(r[k]) for k in ('estimate','lo','hi')]
  b.errorbar(x,2-i+u,xerr=[[x-lo],[hi-x]],color=c,capsize=5,fmt=mark,lw=2)
  b.text(x,2-i+u+(.13 if u>0 else -.21),f'{x:+.2f}',fontsize=10,color=c,ha='center')
a.set_xticks(range(7),['0','32','128','512','1,024','1,536','2,048'])
a.set_title('Negative current weights (%)',loc='left',color=ink,weight='bold',pad=10)
a.set_xlabel('Update (checkpoints evenly spaced)',color=ink,labelpad=9)
a.set_ylim(bottom=0)
a.legend(frameon=False,ncol=2,fontsize=9,loc='upper left',bbox_to_anchor=(-.02,-.20))
b.set_title('Signed model savings (millinats per token)',loc='left',color=ink,weight='bold',pad=10)
b.axvline(0,color=ink,lw=1,ls='--')
b.set_yticks(range(3),['vs bias','vs clamped','vs local'])
b.set_ylim(-.54,2.54)
b.margins(x=.12)
b.set_xlabel('Positive values favor signed weights',color=ink,labelpad=9)
for ax,axis in [(a,'y'),(b,'x')]:
 ax.grid(axis=axis,color='#dce3e7')
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6,colors=ink)
fig.text(.55,.057,'Intervals adjust for all 20 registered tests.',color=ink,fontsize=11)
fig.savefig('split.png',dpi=175)
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.8))
fig.subplots_adjust(top=.72,bottom=.24,left=.07,right=.96,wspace=.38)
fig.text(.04,.90,'Training with a constraint and applying it later give different results',fontsize=18,weight='bold',color=ink)
fig.text(.04,.82,'Cost of clamping negative weights to zero   ·   Millinats per target   ·   Positive values favor keeping the signed weights',fontsize=11,color=ink)
gaps=rows('gap')
for arch,c,mark,u in [('dot','#235d91','o',.14),('radial','#b54c1a','D',-.14)]:
 y=[1000*float(r['cal']) for r in gaps if r['arch']==arch]
 a.plot(range(7),y,c=c,marker=mark,lw=2,label=arch.capitalize())
 for i in (1,2):
  r=next(q for q in tests if q['contrast']==f'{arch}-L{i}-clamp-signed')
  x,lo,hi=[1000*float(r[k]) for k in ('estimate','lo','hi')]
  b.errorbar(x,2-i+u,xerr=[[x-lo],[hi-x]],color=c,capsize=5,fmt=mark,lw=2)
  b.text(x,2-i+u+(.12 if u>0 else -.20),f'{x:+.2f}',fontsize=10,color=c,ha='center')
a.set_xticks(range(7),['0','32','128','512','1,024','1,536','2,048'])
a.set_title('Clamp both layers from the start',loc='left',color=ink,weight='bold',pad=10)
a.set_xlabel('Update (checkpoints evenly spaced)',color=ink,labelpad=9)
b.set_title('Clamp one layer after training',loc='left',color=ink,weight='bold',pad=10)
b.axvline(0,color=ink,lw=1,ls='--')
b.set_yticks([0,1],['Layer 2','Layer 1'])
b.set_ylim(-.54,1.54)
b.margins(x=.10)
b.set_xlabel('Change from intact signed model',color=ink,labelpad=9)
for ax,axis in [(a,'y'),(b,'x')]:
 ax.grid(axis=axis,color='#dce3e7')
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6,colors=ink)
fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=2,frameon=False)
fig.text(.5,.045,'Left shows means at seven checkpoints. Right shows paired estimates with adjusted intervals. The interventions differ in scope.',ha='center',fontsize=10,color=ink)
fig.savefig('timing.png',dpi=175)
