from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
def read(name):
 return list(csv.DictReader((Path(__file__).parent/(name+'.csv')).open()))
times=read('times')
fig,ax=plt.subplots(1,2,figsize=(11.4,5.3))
fig.subplots_adjust(top=.72,left=.082,right=.97,bottom=.24,wspace=.32)
ink='#1b3749'
fig.text(.045,.9,'What does the extra output layer learn?',size=20,color=ink,weight='bold')
fig.text(.045,.825,'Original 256 abstracts    /    16 paired starts    /    Higher saves more log loss',size=12,color=ink)
for i,m in enumerate(['dot','radial']):
 t=[x for x in times if x['model']==m]
 for field,c in [('remainder','#087b70'),('constrained','#b95619')]:
  y=[1000*float(x[field]) for x in t]
  ax[0].plot([int(x['updates']) for x in t],y,marker=['o','s'][i],ls=['-','--'][i],color=c,lw=2)
 ax[0].set_xticks([0,32,64,128])
 ax[0].set_xlabel('Updates in final pass')
 ax[0].set_ylabel('Millinats saved per target')
 ax[0].set_ylim(6.2,9.2)
 ax[0].text(49,8.85,'Project after fitting',color='#087b70')
 ax[0].text(6,6.43,'Train with projection',color='#b95619')
ax[0].set_title('Same start, different trajectories',loc='left',color=ink)
for a in ax:
 a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.18)
fig.text(.06,.063,'Circles = dot attention      /      Squares = radial attention      /      All results here use development data.',size=10,color=ink)
ax[1].set_title('Whose prediction change helps?',loc='left',color=ink)
for i,m in enumerate(['dot','radial']):
 d=next(r for r in read('donormean-scores') if r['model']==m)
 s=next(r for r in read('static-scores') if r['model']==m and r['source']=='articles')
 vals=[1000*float(v) for v in [d['own'],d['mean'],d['average'],s['position'],s['token']]]
 y=np.arange(5)[::-1]+(.11 if i==0 else -.11)
 ax[1].scatter(vals,y,marker=['o','s'][i],color=['#087b70','#b95619'][i],s=40,zorder=4)
ax[1].set_yticks(np.arange(5)[::-1],['Own','Mean of 3','Random 1 of 3','Position','Token bias'],fontsize=9)
ax[1].axvline(0,color='#95a7af',lw=1)
ax[1].margins(x=.1,y=.13)
ax[1].set_xlabel('Millinats saved per target')
fig.savefig(Path(__file__).parent/'context.png',dpi=160)
