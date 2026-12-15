import csv,numpy as np,matplotlib.pyplot as plt
rows=list(csv.DictReader(open('gates.csv')))
ink='#193246'
fig,axes=plt.subplots(2,3,figsize=(12.3,7.1),sharey=True)
fig.subplots_adjust(left=.126,right=.97,bottom=.178,top=.772,hspace=.57,wspace=.24)
fig.text(.03,.924,'Which freedom improves prediction?',size=20,weight='bold',color=ink)
fig.text(.03,.862,'Left and middle measure what each part saves while the other stays fixed. Right compares those savings directly.',size=11)
for i,(ax,test,title) in enumerate(zip(axes.flat,['dictionary-startO','dictionary-startV','startV-startO','lines-offset','lines-projection','projection-offset'],['Allow offsets','Allow projections','Offset advantage']*2)):
 for y,p in enumerate(['kube','abstract','bill','wire']):
  if y%2:ax.axhspan(y-.5,y+.5,color='#eff4f7')
  for j,a in enumerate(['ON','OC','PN','PC']):
   z,=[r for r in rows if (r['panel'],r['arm'],r['test'])==(p,a,test)]
   lo,x,hi=[float(z[k])*1000 for k in ['low','gain','high']]
   c=['#007768','#c25b25','#58509b'][i%3]
   u=y+.3-.2*j
   ax.plot([lo,hi],[u,u],lw=1.4,color=c)
   ax.plot(x,u,'os'[j//2],ms=4.7,mec=c,mfc='white' if j%2 else c)
 ax.set_ylim(-.5,3.5);ax.set_yticks(range(4),['Kubernetes','Europe PMC','BillSum','Reuters'])
 ax.axvline(0,lw=1,color='#758898')
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=4);ax.locator_params(axis='x',nbins=4)
 ax.set_title(title,size=12,color=c,weight='bold')
 if i%3==0:ax.set_ylabel(['From the start','After step 128'][i//3],weight='bold',labelpad=7)
fig.text(.04,.083,'Millinats per target  ·  Adjusted intervals  ·  Random (circles) or diagonal (squares)  ·  Original (filled) or centered (open)',size=10.5)
fig.text(.04,.038,'The right column subtracts the projection saving from the offset saving on the same examples. Each chart uses its own scale.',size=10.5)
fig.savefig('offsets.png',dpi=175)
