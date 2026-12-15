import csv,matplotlib.pyplot as plt
r=list(csv.DictReader(open('gates.csv')))
ink='#15334a';green='#087970';red='#ba5026'
fig,axes=plt.subplots(1,2,sharey=True,sharex=True,figsize=(11.6,5.8))
fig.subplots_adjust(left=.125,right=.968,wspace=.09,bottom=.225,top=.74)
fig.text(.038,.91,'Can we leave the offsets fixed?',size=19,weight='bold',color=ink)
fig.text(.038,.82,'Green band = prespecified tolerance of ±0.1 millinat per target, about ±0.01% in perplexity.',size=12)
for i,(a,k,title) in enumerate(zip(axes,['startV-free','projection-free'],['Fixed at zero from initialization','Frozen at update 128'])):
 a.axvspan(-.1,.1,color='#e3f3ef')
 for j,p in enumerate(['kube','abstract','bill','wire']):
  for t,b in enumerate(['ON','OC','PN','PC']):
   z,=[z for z in r if (z['test'],z['arm'],z['panel'])==(k,b,p)]
   u=j+.3-.2*t
   l,x,h=[float(z[v])*1000 for v in ['low','gain','high']]
   color=red if int(z['sign']) else green
   a.plot([l,h],[u,u],lw=1.5,color=color)
   a.plot(x,u,'os'[t//2],ms=5,mec=color,mfc=color if t%2==0 else 'white')
 a.set_yticks(range(4),['Kubernetes','Europe PMC','BillSum','Reuters'])
 a.set_ylim(-.55,3.55);a.set_xlim(-.109,.109)
 a.set_xticks([-.1,-.05,0,.05,.1])
 a.set_title(title,pad=12,weight='bold',color=ink)
 a.axvline(0,color=ink,lw=.7)
 a.spines[:].set_visible(False);a.tick_params(length=0,pad=6)
 a.set_xlabel('Loss with fixed offsets − fully learned loss')
fig.text(.04,.089,'Intervals account for 320 comparisons. Orange marks a detectable difference that still fits inside the tolerance.',size=10.8)
fig.text(.04,.04,'Within each sample, top to bottom: random original, random centered, diagonal original, diagonal centered.',size=10.5)
fig.savefig('equivalence.png',dpi=175)
