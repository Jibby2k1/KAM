import csv
import numpy as np
import matplotlib.pyplot as plt
def read(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
tests=read('tests')
geometry=read('geometry')
ink='#143044'
colors=['#285f98','#ab441a']
fig,axes=plt.subplots(1,2,figsize=(12.4,5.7),sharex=True)
fig.subplots_adjust(left=.12,right=.96,top=.71,bottom=.24,wspace=.24)
fig.text(.045,.90,'Does the training gain carry over to a wider decoder?',color=ink,weight='bold',fontsize=20)
fig.text(.045,.813,'Saving from signed training with nonnegative inference   ·   Millinats per token   ·   Positive values favor signed training',color=ink,fontsize=11)
for ax,control,title in zip(axes,['clamp','local'],['Against clamped training','Against plain local attention']):
 for y,w in enumerate([384,192]):
  for j,(arch,c) in enumerate(zip(['dot','radial'],colors)):
   row=next(r for r in tests if r['metric']=='cal' and r['contrast']==f'{w}-{arch}-{control}')
   x,lo,hi=[float(row[k])*1000 for k in ('estimate','lo','hi')]
   h=y+(.155 if not j else -.155)
   ax.errorbar(x,h,xerr=[[x-lo],[hi-x]],capsize=5,lw=2,fmt=['o','D'][j],color=c,label=arch.capitalize() if y==0 else None)
   ax.text(x,h+(.125 if not j else -.205),f'{x:+.2f}',ha='center',weight='bold',color=c)
 ax.axvline(0,ls='--',color=ink,lw=1)
 ax.set_title(title,loc='left',weight='bold',color=ink,pad=10)
 ax.set_yticks([0,1],['5.19M','1.71M'])
 ax.set_ylim(-.55,1.55)
 ax.grid(axis='x',color='#dce3e7')
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6,colors=ink)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.082),ncol=2,frameon=False)
fig.text(.5,.045,'1,024 PNNL reports   ·   Six initializations × four orders per model   ·   Intervals adjust for 20 tests.',ha='center',color=ink)
fig.savefig('split.png',dpi=170)
fig,ax=plt.subplots(1,2,figsize=(12,5.6),sharey=True)
fig.subplots_adjust(left=.08,right=.96,top=.73,bottom=.26,wspace=.10)
fig.text(.05,.898,'When do the learned weights cross zero?',fontsize=19,color=ink,weight='bold')
fig.text(.05,.815,'Current-token weights below zero during signed training   ·   Percent of head decisions on the report panel',color=ink,fontsize=11)
for l,a in enumerate(ax,1):
 for j,(arch,c) in enumerate(zip(['dot','radial'],colors)):
  for w,style in [(192,'--'),(384,'-')]:
   steps=[0,32,128,512,1024,1536,2048]
   y=[100*np.mean([float(row['negative_before_clamp']) for row in geometry if int(row['layer'])==l and row['fit']=='SS' and int(row['width'])==w and row['arch']==arch and int(row['step'])==k]) for k in steps]
   a.plot(range(7),y,color=c,ls=style,marker=['o','D'][j],label=arch.capitalize()+' · '+str(w))
 a.set_title('Layer '+str(l),loc='left',weight='bold',color=ink)
 a.set_xticks(range(7),['0','32','128','512','1,024','1,536','2,048'])
 a.grid(axis='y',color='#dce3e7')
 a.spines[:].set_visible(False)
 a.tick_params(length=0,pad=5,colors=ink)
ax[0].set_ylabel('Negative weight (%)',color=ink)
fig.legend(*ax[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,.09),frameon=False)
fig.text(.5,.055,'Each point averages 24 fits. Checkpoints shown at equal spacing. Applying the clamp at inference removes these negative weights.',ha='center',color=ink)
fig.savefig('timing.png',dpi=170)
