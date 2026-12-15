import csv,numpy as np,matplotlib.pyplot as plt
from pathlib import Path
r=list(csv.DictReader(open('gates.csv')))
ink='#153148';cs=['#107d72','#bb4922','#5060a8','#74409a']
fig,axes=plt.subplots(2,3,figsize=(12.5,7.2),sharey=True)
fig.subplots_adjust(left=.127,right=.97,bottom=.165,top=.775,hspace=.5,wspace=.21)
fig.text(.03,.917,'Which parts need to keep learning?',color=ink,weight='bold',size=20)
fig.text(.03,.848,'Loss change relative to full training   ·   Left of zero favors the alternative   ·   Adjusted intervals across 208 comparisons',size=11.5)
for ax,(test,title) in zip(axes.flat,[('lines-free','Fix lines at 128'),('readout-free','Fix output weights at 128'),('all-free','Fix both at 128'),('dictionary-free','Fix lines from the start'),('affine-free','Train an affine head'),('dot-free','Train plain dot attention')]):
 ax.set_title(title,color=ink,weight='bold',size=12)
 for y,p in enumerate(['kube','abstract','bill','wire']):
  if y%2:ax.axhspan(y-.5,y+.5,color='#eef3f7')
  for j,k in enumerate(['ON','OC','PN','PC']):
   u=y+.3-.2*j
   row,=[z for z in r if (z['panel'],z['arm'],z['test'])==(p,k,test)]
   lo,v,hi=[float(row[t])*1000 for t in ['low','gain','high']]
   ax.plot([lo,hi],[u,u],lw=1.35,c=cs[j])
   ax.plot(v,u,'os'[j//2],ms=4.5,mec=cs[j],mfc='white' if j%2 else cs[j])
 ax.axvline(0,c='#526f7a',lw=1)
 ax.set_ylim(-.5,3.5);ax.set_yticks(range(4),['Kubernetes','Europe PMC','BillSum','Reuters'])
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5)
 ax.locator_params(axis='x',nbins=5)
for j,title in enumerate(['Random, original','Random, centered','Diagonal, original','Diagonal, centered']):
 fig.text(.065+.237*j,.079,title,size=11,weight='bold',color=cs[j])
fig.text(.065,.025,'Millinats per target. Each chart has its own scale. All variants use the same 16 starts. Only the bottom row changes training from the start.',size=10)
fig.savefig('plasticity.png',dpi=170)
