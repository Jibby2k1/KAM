import csv,numpy as np,matplotlib.pyplot as plt
rows=list(csv.DictReader(open('gates.csv')))
fig,ax=plt.subplots(2,3,figsize=(12,7.6),sharey=True,sharex='col')
fig.subplots_adjust(left=.17,right=.974,bottom=.16,top=.79,wspace=.18,hspace=.24)
fig.text(.035,.93,'What happens when a learned bend goes back in time?',weight='bold',size=18,color='#193246')
fig.text(.035,.869,'Late decoder at 512 updates   /   Earlier factors from update 128   /   Higher loss means worse prediction',size=12)
colors=['#0c746b','#b85529','#6755a1']
for i,(ts,name) in enumerate([(['strength','output','feature'],'Cost of going back'),(['ma','mo','mf'],'Extra cost vs control')]):
 for c,(test,head) in enumerate(zip(ts,['Strength','Output direction','Bend location + angle'])):
  a=ax[i,c];a.axvline(0,color='#678393',lw=1)
  if not i:a.set_title(head,weight='bold',color=colors[c],pad=10)
  for y,p in enumerate(['kube','abstract','bill','wire']):
   if y%2:a.axhspan(y-.5,y+.5,color='#f3f6f8')
   for j,k in enumerate(['ON','OC','PN','PC']):
    r,=[r for r in rows if (r['panel'],r['arm'],r['test'])==(p,k,test)]
    l,x,h=[float(r[t])*1000 for t in ['low','gain','high']]
    u=y+.3-.20*j
    a.plot([l,h],[u,u],lw=1.4,color=colors[c],alpha=.6)
    a.plot(x,u,'os'[j//2],ms=5,mec=colors[c],mfc=colors[c] if j%2==0 else 'white')
  a.set_yticks(range(4),['Kubernetes','Europe PMC','BillSum','Reuters'])
  a.set_ylim(-.52,3.52);a.spines[:].set_visible(False);a.tick_params(length=0,pad=5)
  a.locator_params(axis='x',nbins=4)
  if c==0:a.set_ylabel(name,labelpad=12,weight='bold')
fig.text(.035,.073,'Millinats per target  •  Adjusted intervals  •  Circles = random, squares = diagonal  •  Filled = original, open = centered',size=10.8)
fig.text(.035,.029,'Bottom row compares each factor alone to an edit matched for response size on training inputs. Each column has its own scale.',size=10)
fig.savefig('exchange.png',dpi=175)
