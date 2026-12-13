"""Development distance vs prediction, with paired directions sharing the same isometry."""
import csv
import numpy as np
import matplotlib.pyplot as plt
def rows(name):return list(csv.DictReader(open(name+'.csv')))
def key(r):return r['start'],r['order']
def point(r):return (1-float(r['aligned'])/float(r['identity']))*100
dev=rows('geometry_cells')
d={(r['width']+'-'+r['arch'],key(r)):point(r) for r in dev}
scores={(r['contrast'],key(r)):1000*float(r['estimate']) for r in rows('contrasts') if r['metric']=='cal'}
tests={r['contrast']:r for r in rows('tests') if r['metric']=='cal'}
assert len(d)==96 and len(tests)==44
fig,axs=plt.subplots(1,3,figsize=(13,5.6),gridspec_kw={'width_ratios':[1,1,1.13]})
fig.subplots_adjust(left=.075,right=.98,top=.73,bottom=.26,wspace=.41)
fig.text(.025,.9,'Can a closer representation be read more accurately?',size=19,weight='bold',color='#163345')
fig.text(.025,.815,'Each marker pairs a distance measurement on 512 development windows with a loss change on 1,024 PNNL reports.',size=11)
colors=['#087972','#b65328']
groups=['192-dot','192-radial','384-dot','384-radial']
for j,(reader,description) in enumerate([('cc','Clamped reader'),('cs','Signed-run reader')]):
 ax=axs[j]
 ax.axhline(0,color='#7d909b',ls='--',lw=1)
 ax.set_title(description,weight='bold',loc='left')
 for k,group in enumerate(groups):
  label=group+'-'+reader+'-identity'
  pts=np.array([(x,scores[label,i]) for (g,i),x in d.items() if g==group])
  assert pts.shape==(24,2)
  ax.scatter(*pts.T,marker=['o','^'][k//2],color=colors[k%2],alpha=.65,s=26)
  r=tests[label]
  x,l,h=[1000*float(r[v]) for v in ('estimate','lo','hi')]
  assert abs(x-pts[:,1].mean())<1e-9
  axs[2].errorbar(x,2*k+.45*j,xerr=[[x-l],[h-x]],color=colors[k%2],capsize=3,fmt='os'[j],mfc=colors[k%2] if not j else 'white')
 ax.set_xlabel('State MSE reduction (%)')
 ax.set_ylabel('Loss saved (millinats)')
last=axs[2]
last.axvline(0,color='#7d909b',ls='--',lw=1)
last.set_yticks(np.arange(4)*2+.225,[s.replace('-',' ') for s in groups])
last.invert_yaxis()
last.set_title('Alignment vs direct swap',weight='bold',loc='left')
last.set_xlabel('Loss saved (millinats)')
for ax in axs:
 ax.spines[['top','right']].set_visible(False)
 ax.grid(alpha=.12)
fig.text(.04,.105,'Scatter    ● 192    ▲ 384',size=10)
fig.text(.26,.105,'Dot',color=colors[0],weight='bold')
fig.text(.31,.105,'Radial',color=colors[1],weight='bold')
fig.text(.48,.105,'Intervals    ● Clamped reader     □ Signed-run reader',size=10)
fig.text(.04,.04,'Rightward means closer states in the scatter plots. Positive savings mean better predictions. Intervals adjust for 88 tests.',size=10)
fig.savefig('alignment.png',dpi=170)
