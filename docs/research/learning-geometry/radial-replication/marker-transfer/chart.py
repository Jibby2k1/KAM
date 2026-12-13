import numpy as np,csv
from matplotlib import pyplot as plt
t=list(csv.DictReader(open('tests.csv')))
fig,axs=plt.subplots(3,3,figsize=(12.5,8),sharey='row',gridspec_kw={'height_ratios':[1.35,1,1]})
fig.subplots_adjust(left=.17,right=.975,top=.80,bottom=.12,hspace=.42,wspace=.11)
fig.text(.04,.935,'What does the extra marker actually buy?',weight='bold',fontsize=20,color='#152b45')
fig.text(.04,.88,'Loss saved in millinats per target. Right of zero favors the first model. Bars show 95% intervals adjusted over 57 comparisons.',fontsize=11)
for row,(keys,labels) in enumerate([(['L-B','L-S','M-U','L-T'],['Mixed + bit vs mixed','Real vs shuffled bit','Plain + bit vs plain','Detached vs late']),(['B-U','L-U','L-M'],['Mixed vs plain','Mixed + bit vs plain','Both marked, mixed vs plain']),(['U','M','L'],['Plain','Plain + bit','Mixed + bit'])]):
 limit=1.08*max(abs(float(r[k]))*1000 for r in t if r['contrast'] in keys for k in ('lo','hi'))
 for col,s in enumerate(('XSum','arXiv','C4')):
  ax=axs[row,col];ax.axvline(0,c='#718599',lw=.95)
  if row==0:ax.set_title(s,weight='bold')
  for i,k in enumerate(keys):
   for j,m in enumerate(['dot','radial'] if row!=2 else ['radial-vs-dot']):
    r,=[r for r in t if (r['model'],r['source'],r['contrast'])==(m,s,k)]
    x,l,h=[float(r[q])*1000 for q in ('saving','lo','hi')]
    color={'dot':'#1c609a','radial':'#c15023','radial-vs-dot':'#03715e'}[m]
    ax.errorbar(x,len(keys)-1-i+(.125-.25*j if row!=2 else 0),xerr=[[x-l],[h-x]],fmt='so'[j],ms=5,color=color,mfc=color if r['passed']=='True' else 'white',lw=1.45,label=m if i==0 else None)
  ax.set_yticks(range(len(keys)-1,-1,-1),labels,fontsize=9)
  ax.set_xlim(-limit,limit);ax.set_ylim(-.5,len(keys)-.5)
  ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
  ax.locator_params(axis='x',nbins=5)
fig.text(.19,.835,'■ Dot attention',color='#1c609a',weight='bold')
fig.text(.35,.835,'● Radial attention',color='#c15023',weight='bold')
fig.text(.53,.835,'■ Radial vs dot attention (bottom row)',color='#03715e',weight='bold')
fig.text(.04,.046,'Filled points pass the interval and start-count criteria. Each source contributes 1,536 windows. Scales differ by row.',fontsize=10)
fig.savefig('transfer.png',dpi=155)
