"""Plot paired effects, with separate scales for neural and blended deployment."""
import csv
import matplotlib.pyplot as plt
import numpy as np
def data(name): return list(csv.DictReader(open(name+'.csv')))
effects={(r['contrast'],r['metric']):r for r in data('tests')}
assert len(effects)==36
colors=['#007873','#c45128']
fig,axs=plt.subplots(2,3,figsize=(12.9,6.9))
fig.subplots_adjust(left=.205,right=.975,top=.755,bottom=.17,hspace=.64,wspace=.32)
fig.text(.036,.91,'Should the neural model train for the blend?',size=20,color='#19334c',weight='bold')
fig.text(.036,.842,'1,024 RFC abstracts   /   24 paired fits per scorer   /   Positive values favor the first training rule in each row',size=11)
for i,mode in enumerate(['mix','neural']):
 for j,(metric,scale,title) in enumerate([('cal',1000,'Loss saved · millinats'),('logrank',1000,'Log rank saved × 1,000'),('accuracy',100,'Accuracy · points')]):
  ax=axs[i,j]
  ax.set_title(title,loc='left',fontsize=11,weight='bold')
  ax.axvline(0,color='#8a929f',ls='--',lw=1)
  for k,arch in enumerate(['dot','radial']):
   for y,c in enumerate(['ordinary-direct','rolled-direct','ordinary-rolled']):
    r=effects[f'{arch}-{mode}-{c}',metric]
    x,l,h=[scale*float(r[q]) for q in ('estimate','lo','hi')]
    ax.errorbar(x,y+.23*(k-.5),xerr=[[x-l],[h-x]],color=colors[k],fmt='o',ms=5,lw=1.7,capsize=3)
  ax.set_yticks(range(3),['Direct vs ordinary','Direct vs rolled','Rolled vs ordinary'] if not j else ['']*3)
  ax.set_ylim(2.52,-.52);ax.tick_params(axis='y',length=0)
  ax.spines[['left','top','right']].set_visible(False)
  ax.grid(axis='x',alpha=.12)
  if not j:ax.set_ylabel(['With counts','Neural alone'][i],weight='bold',labelpad=12)
fig.text(.04,.066,'● Dot',color=colors[0],weight='bold')
fig.text(.115,.066,'● Radial',color=colors[1],weight='bold')
fig.text(.22,.066,'Intervals adjust for 36 comparisons. Panels have separate scales. Rolled weights move one example within the batch.',fontsize=9.5)
fig.savefig('training.png',dpi=170)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.6,4.7))
fig.subplots_adjust(left=.075,right=.97,top=.7,bottom=.28,wspace=.25)
fig.text(.04,.9,'How the weight on each token changes during learning',size=17,weight='bold',color='#19334c')
fig.text(.04,.81,'Fixed training probe   /   32 windows   /   4,800 positions per fit   /   24 fits per line',size=10)
w=data('weights')
for i,key in enumerate(['mean','mean_within_fit_sd']):
 a=axes[i]
 for k,arch in enumerate(['dot','radial']):
  for v,style in [('direct','-'),('rolled','--')]:
   rows=sorted([(int(r['step']),float(r[key])) for r in w if r['arch']==arch and r['variant']==v])
   assert len(rows)==9
   a.plot(range(9),[y for x,y in rows],color=colors[k],ls=style,marker='o' if v=='direct' else 'x',ms=4,lw=1.7)
 a.set_xticks(range(9),[str(x) for x,y in rows],rotation=35)
 a.set_title(['Mean weight','Spread across target positions'][i],weight='bold',loc='left',fontsize=11)
 a.grid(alpha=.15);a.spines[['top','right']].set_visible(False)
fig.text(.045,.08,'● Dot',color=colors[0],weight='bold')
fig.text(.135,.08,'● Radial',color=colors[1],weight='bold')
fig.text(.25,.08,'Solid = direct. Dashed = rolled. Horizontal ticks mark updates. Spread is the mean within-fit SD.',size=9)
fig.savefig('weights.png',dpi=165)
