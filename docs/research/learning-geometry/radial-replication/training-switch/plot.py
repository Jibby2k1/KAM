import csv,numpy as np,matplotlib.pyplot as p
from matplotlib.lines import Line2D
tr=list(csv.DictReader(open('trace.csv')))
tests={(r['contrast'],r['metric']):r for r in csv.DictReader(open('tests.csv'))}
ink='#183149'
p.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#97a7b7'})
fig,axs=p.subplots(2,2,figsize=(12,7.9),gridspec_kw={'height_ratios':[1.35,1]})
fig.subplots_adjust(left=.09,right=.965,top=.79,bottom=.145,hspace=.54,wspace=.2)
fig.text(.05,.928,'The loss after warmup changes the outcome',weight='bold',size=21)
fig.text(.05,.88,'Each schedule changes the weight given to a target during training. Lower loss is better.',size=12)
variants=['OO','DO','OD','DD']
colors=['#163956','#148772','#b56105','#af3655']
labels=['Ordinary throughout','Weighted first 32 only','Weighted after 32 only','Weighted throughout']
fig.legend([Line2D([],[],color=c,lw=3) for c in colors],labels,ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,.855))
for j,a in enumerate(['dot','radial']):
 ax,b=axs[:,j]
 ax.set_title(a.title()+'   /   Extra neural loss vs ordinary',loc='left',weight='bold',size=12)
 vals={k:np.array([float(r['nll']) for r in tr if r['arch']==a and r['arm']==k]) for k in variants}
 steps=[r['step'] for r in tr if r['arch']==a and r['arm']=='OO']
 ax.axvline(1,ls='--',lw=1,color=ink)
 ax.text(1.12,1.59,'Switch',size=9)
 for k,c in zip(variants,colors):
  ax.plot(np.arange(9),vals[k]-vals['OO'],color=c,lw=2,marker='o',ms=4)
 ax.set_xticks(range(9),steps,fontsize=9);ax.set_ylim(-.12,1.8);ax.set_xlabel('Training update')
 b.set_title('Cost of weighting the first 32 updates',loc='left',weight='bold',size=11)
 for i,key in enumerate(['DO-OO','DD-OD']):
  r=tests[a+'-neural-'+key,'cal']
  v,l,h=[float(r[k])*1000 for k in ['estimate','lo','hi']]
  b.errorbar(v,1-i,xerr=[[v-l],[h-v]],color=colors[1+2*i],fmt='o',capsize=5,lw=2)
  b.text(v,1.19-i,f'{v:.1f}',ha='center',weight='bold')
 b.axvline(0,c=ink,lw=.8);b.set_yticks([1,0],['Ordinary\nlater','Weighted\nlater']);b.set_xlim(-14,200);b.set_ylim(-.47,1.55)
 b.set_xlabel('Extra millinats per target')
 ax.grid(axis='y',alpha=.18);b.grid(axis='x',alpha=.18)
 if j==0:ax.set_ylabel('Nats per target')
fig.text(.05,.034,'1,024 RFC abstracts, 24 fits per scorer. Top checkpoints are equally spaced. Bottom intervals adjust for 60 comparisons.',size=10)
fig.savefig('switch.png',dpi=160)
