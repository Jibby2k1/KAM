import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
z={(r['panel'],r['metric']):np.array([float(r[k]) for k in ('millinats','lo','hi')]) for r in csv.DictReader(open('effects.csv'))}
navy='#16304a'
fig,(a,b)=plt.subplots(1,2,figsize=(11,5.2),gridspec_kw={'width_ratios':[1.55,1]})
fig.subplots_adjust(top=.71,bottom=.26,left=.145,right=.96,wspace=.32)
fig.text(.03,.91,'A weaker network can make a stronger pair',weight='bold',size=21,color=navy)
fig.text(.03,.84,'Change from ordinary to anchored training   /   millinats saved per target   /   higher is better',color=navy,size=12)
for ax in (a,b):
 ax.spines[:].set_visible(False);ax.tick_params(length=0,labelcolor=navy,pad=5)
 ax.axvline(0,c=navy,lw=1);ax.grid(axis='x',alpha=.25);ax.set_axisbelow(True)
a.set_title('Where the 50/50 blend gains',loc='left',color=navy,weight='bold',pad=12)
b.set_title('Extra gain for radial over dot',loc='left',color=navy,weight='bold',pad=12)
for i,p in enumerate(['rfc','cordis']):
 for j,h in enumerate(['dot','radial']):
  y=3-2*i-j
  d=z[p,h+'_standalone'][0]/2;e=z[p,h+'_gap_change'][0];t,l,u=z[p,h+'_blend']
  assert abs(d+e-t)<1e-9
  a.barh(y,d,height=.6,color='#ab4929');a.barh(y,e,height=.6,color='#09796f')
  for v in (d,e):a.text(v*.51,y,f'{v:+.1f}',ha='center',va='center',color='white',weight='bold')
  a.text(24,y,f'= {t:+.1f}',va='center',color=navy,weight='bold')
 t,l,u=z[p,'radial_extra_gain']
 b.plot([l,u],[1-i]*2,color=navy,lw=2)
 b.scatter([t],[1-i],c='#146ba1',s=70,zorder=3)
 b.text(t,1.18-i,f'{t:+.2f}  [{l:+.2f}, {u:+.2f}]',ha='center',color=navy)
a.set(yticks=[3,2,1,0],yticklabels=['RFC   dot','RFC   radial','CORDIS   dot','CORDIS   radial'],xlim=(-18,35))
b.set(yticks=[1,0],yticklabels=['RFC','CORDIS'],ylim=(-.45,1.55),xlim=(-3,3))
fig.text(.03,.13,'■  Half the network loss change',color='#ab4929',weight='bold')
fig.text(.34,.13,'■  Change in the averaging benefit',color='#09796f',weight='bold')
fig.text(.03,.055,'Each panel has 1,024 works. Intervals adjust for 20 exploratory contrasts. Both intervals on the right include zero.',color=navy)
fig.savefig('tradeoff.png',dpi=170)
