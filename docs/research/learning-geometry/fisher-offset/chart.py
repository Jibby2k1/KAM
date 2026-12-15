import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(n):return list(csv.DictReader(open(n+'.csv')))
g=read('gates');m=read('geometry')
def val(p,a,arm,step,metric,removal):
 r,=[r for r in m if (r['panel'],r['axis'],r['arm'],int(r['step']),r['metric'],r['removal'])==(p,a,arm,step,metric,removal)]
 return float(r['cancellation'])*100
panels=['wire','bill','abstract','kube']
names=['Reuters','BillSum','Europe PMC','Kubernetes']
ink='#122b42';paper='#faf9f5';blue='#27669e';red='#bf4d26';green='#007667'
def setup(title,sub):
 f,axes=plt.subplots(1,4,figsize=(14,6),facecolor=paper,sharey=True)
 f.subplots_adjust(left=.137,right=.98,top=.71,bottom=.245,wspace=.16)
 f.text(.045,.892,title,color=ink,size=20,weight='bold')
 f.text(.045,.817,sub,color=ink,size=11.5)
 for ax,n in zip(axes,names):
  ax.set_facecolor('none')
  ax.spines[['top','right','left']].set_visible(False)
  ax.tick_params(length=0,pad=7)
  ax.set_title(n,weight='bold',color=ink,pad=12)
  ax.axvline(0,color='#8497a5',lw=1)
 return f,axes
def limits(axes):
 low=min(a.get_xlim()[0] for a in axes);hi=max(a.get_xlim()[1] for a in axes)
 for ax in axes:ax.set_xlim(low,hi)
f,axes=setup('Do the two parts push probability in opposite directions?','Positive values mean the two changes partly cancel. Each change comes from a different training run on the same passage.')
for ax,p in zip(axes,panels):
 for i,(arm,rm) in enumerate([(a,b) for a in 'UG' for b in ['none','scale','both']]):
  for axis,dy,mark in [('O',.11,'o'),('P',-.11,'s')]:
   r,=[r for r in g if (r['panel'],r['axis'],r['arm'],r['removal'])==(p,axis,arm,rm)]
   y=5-i+dy
   v,l,h,s=[float(r[k])*100 for k in ('cancellation','low','high','wrong_passage')]
   c=('#8693a3' if r['sign']=='0' else (blue if arm=='U' else green))
   ax.plot([l,h],[y,y],color=c,lw=1.7)
   ax.scatter(v,y,marker=mark,color=c,s=22,zorder=3)
   ax.scatter(s,y,marker='x',color=red,s=23,zorder=4)
 ax.axhline(2.5,color='#c5cece',lw=.8)
 ax.set(ylim=(-.55,5.55),yticks=range(5,-1,-1),yticklabels=['Ordinary • all','Remove scale','Alternatives only','Replay • all','Remove scale','Alternatives only'],xlabel='Cancellation (%)')
limits(axes)
f.text(.09,.115,'Circles and squares show the two orientations. Orange crosses pair different passages. Gray marks an unresolved direction. Bars adjust for 48 tests.',size=10)
f.text(.09,.059,'Alternatives only removes the correct token and fits the scale on the remaining words. Eight independent seed pairs per orientation, update 512.',size=10)
f.savefig('fisher-offset.png',dpi=150)
f,axes=setup('How does the reference change the measurement?','Detached replay after removing scale and the correct token. Same fit shares a switched-off prediction. Cross-fit comparisons separate it.')
for ax,p in zip(axes,panels):
 for i,k in enumerate(['same','cross','pair','uniform','wrong']):
  for t,dy,c in [(32,.105,blue),(512,-.105,green)]:
   y=4-i+dy
   v=[val(p,a,'G',t,k,'both') for a in 'OP']
   ax.plot(v,[y,y],color=c,lw=2)
   ax.scatter(v,[y,y],s=25,color=c)
 ax.set(ylim=(-.55,4.55),yticks=range(4,-1,-1),yticklabels=['Same fit','Cross-fit','Paired reference','Equal weights','Wrong passage'],xlabel='Cancellation (%)')
limits(axes)
f.legend(handles=[Line2D([],[],color=c,label=n,lw=2.5) for c,n in [(blue,'Update 32'),(green,'Update 512')]],loc='lower left',bbox_to_anchor=(.08,.085),ncol=2,frameon=False)
f.text(.09,.053,'Lines join the two feature orientations. These are descriptive comparisons. Equal weights give every token the same weight regardless of probability.',size=10)
f.savefig('fisher-reference.png',dpi=150)
from matplotlib.patches import FancyArrowPatch
f,axes=plt.subplots(1,4,figsize=(14,5.4),facecolor=paper)
f.subplots_adjust(left=.05,right=.97,top=.70,bottom=.22,wspace=.18)
f.text(.045,.892,'How much of the second change points back?',color=ink,size=21,weight='bold')
f.text(.045,.808,'A two-dimensional drawing preserving the pooled lengths and angle of the two changes. The dotted lines mark the backward component.',color=ink,size=11)
for ax,p,title in zip(axes,panels,names):
 r,=[q for q in m if list(q.values())[:6]==[p,'O','G','512','cross','both']]
 a,b,c,cos,C=[float(x) for x in list(r.values())[6:]]
 x=1000*np.sqrt(a);y=1000*c/np.sqrt(a);h=1000*np.sqrt(b-c*c/a)
 ax.set(aspect='equal',xlim=(-9,90),ylim=(-10,85));ax.axis('off')
 ax.set_title(title,weight='bold',color=ink,pad=8)
 ax.plot([x,x],[0,h],color='#a2b2bc',ls=':',lw=1.4)
 ax.plot([x+y,x],[h,h],color='#a2b2bc',ls=':',lw=1.4)
 for u,v,color in [((0,0),(x,0),blue),((x,0),(x+y,h),red),((0,0),(x+y,h),ink)]:
  ax.add_patch(FancyArrowPatch(u,v,arrowstyle='-|>',mutation_scale=16,color=color,linewidth=2.4,shrinkA=0,shrinkB=0))
 ax.text(.5,-.07,f'{100*C:.1f}% cancellation',transform=ax.transAxes,ha='center',weight='bold',color=ink)
f.legend(handles=[Line2D([],[],color=c,lw=2.6,label=n) for c,n in [(blue,'Rest of model'),(red,'Restored correction'),(ink,'Vector sum')]],loc='lower left',bbox_to_anchor=(.04,.073),frameon=False,ncol=3)
f.text(.05,.045,'Common scale. Random perpendicular axes, detached replay, independent starts. Both scale and correct-token directions removed. Update 512.',fontsize=10)
f.savefig('fisher-vectors.png',dpi=150)
