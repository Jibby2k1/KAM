import csv, matplotlib.pyplot as plt,numpy as np
from matplotlib.lines import Line2D
ink='#102c40';blue='#145b88';red='#aa4821'
rows=list(csv.DictReader(open('tests.csv')))
seq=list(csv.DictReader(open('trajectory.csv')))
pairs=[(a+'-'+x,a+'-'+y) for x,y in ['UC','PC','UL'] for a in ['dot','radial']]+[('radial-U','dot-U')]
labels=['Uniform vs counts','Shuffled vs counts','Uniform vs ordinary','Radial vs dot']
fig,axs=plt.subplots(1,2,figsize=(12.5,6.8),sharey=True)
fig.subplots_adjust(left=.26,right=.98,top=.775,bottom=.18,wspace=.12)
fig.text(.04,.923,'Which training decisions move the right token up?',fontsize=20,weight='bold',color=ink)
fig.text(.04,.86,'●  Lower calibrated loss',color=blue,weight='bold',size=12)
fig.text(.30,.86,'◆  Lower log rank',color=red,weight='bold',size=12)
fig.text(.56,.86,'Positive values favor the first option in each row.',color=ink,size=11)
lim=max(abs(float(r[k])) for r in rows for k in ('lo','hi'))*1080
for ax,panel,title in zip(axs,['text','speech'],['Five text sources','Municipal transcripts']):
 ax.axvline(0,lw=1.2,color=ink)
 for y in [1.5,3.5,5.5]:ax.axhline(y,lw=.8,color='#c8d4d9')
 for i,(a,b) in enumerate(pairs):
  for j,k in enumerate(['cal','logrank']):
   r,=[r for r in rows if (r['first'],r['second'],r['panel'],r['metric'])==(a,b,panel,k)]
   v,l,h=[-1000*float(r[key]) for key in ('estimate','hi','lo')]
   c=[blue,red][j]
   ax.errorbar(v,6-i+.145-.29*j,xerr=[[v-l],[h-v]],lw=1.9,color=c,fmt='oD'[j],ms=6,capsize=3,mfc='white' if r['decision']=='unresolved' else c)
 ax.set_xlim(-lim,lim);ax.set_ylim(-.55,6.55)
 ax.set_yticks(range(6,-1,-1),[labels[i//2]+'   ·   '+('dot' if i%2==0 else 'radial') for i in range(6)]+['Radial vs dot   ·   uniform'],color=ink)
 ax.set_title(title,loc='left',fontsize=13,pad=8,color=ink,weight='bold')
 ax.grid(axis='x',alpha=.22);ax.tick_params(length=0,pad=6,colors=ink)
 for s in ax.spines.values():s.set_visible(False)
fig.text(.04,.082,'Millinats per token at step 2,048. Bars give simultaneous 95% intervals over 28 comparisons. Hollow points did not pass all criteria.',color=ink,fontsize=10.5)
fig.text(.04,.038,'Paired over nine training starts and text blocks or calendar months. Both panels have been used in previous studies.',color=ink,fontsize=10.5)
fig.savefig('comparison.png',dpi=150)
fig,axs=plt.subplots(2,2,figsize=(11.8,6.6))
fig.subplots_adjust(top=.76,bottom=.15,left=.09,right=.98,wspace=.20,hspace=.48)
fig.text(.06,.916,'When do the training signals diverge?',weight='bold',size=20,color=ink)
fig.text(.06,.842,'Changes relative to ordinary training, in millinats per token. Lower is better. Shading marks training after advice ends.',size=11,color=ink)
for j,caption in enumerate(['Five text sources','Municipal transcripts']):
 for i,measure in enumerate(['cal','logrank']):
  ax=axs[i,j]
  def vec(arch,arm):return np.array([float(r[measure]) for r in seq if r['panel']==['text','speech'][j] and r['model']==arch+'-'+arm])
  ax.axvspan(4,6.1,color='#edf2f6')
  ax.axhline(0,color='#738799',lw=.9)
  for arch,style in [('dot','--'),('radial','-')]:
   for arm,c in zip('CUP',[blue,red,'#358264']):
    ax.plot(1000*(vec(arch,arm)-vec(arch,'L')),ls=style,marker='o',ms=3,c=c)
  ax.set_xticks(range(7),['0','32','128','512','1024','1536','2048'])
  ax.set_xlim(-.1,6.1);ax.set_title(caption+'  /  '+['calibrated loss','log rank'][i],loc='left',weight='bold',color=ink,fontsize=11)
  ax.grid(axis='y',alpha=.22);ax.tick_params(length=0,colors=ink)
  for s in ax.spines.values():s.set_visible(False)
fig.legend([Line2D([],[],color=c,ls=s) for c,s in [(blue,'-'),(red,'-'),('#358264','-'),(ink,'--'),(ink,'-')]],['Count teacher','Uniform','Shuffled teacher','Dot','Radial'],loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.008))
fig.savefig('curves.png',dpi=150)
