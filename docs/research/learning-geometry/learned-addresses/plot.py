import numpy as np,csv,matplotlib.pyplot as plt
ink='#193448';teal='#006c67';red='#b24b26'
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.1),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.19,right=.97,bottom=.22,top=.72,wspace=.48)
fig.text(.04,.9,'A useful partner on familiar text loses ground elsewhere',weight='bold',color=ink,size=18)
fig.text(.04,.81,'Savings from replacing the additive head with the spline head in a 50/50 blend. Higher is better.',size=11,color=ink)
names={'wire':'Reuters','bill':'BillSum','ropensci':'rOpenSci','carpentries':'Carpentries'}
rows=[r for r in csv.DictReader(open('rank.csv')) if r['comparison']=='spline']
a.axvline(0,color=ink,lw=1,ls=':')
ys=[6,5,4,2,1,0]
for i,row in enumerate(rows):
 m,l,h=[1000*float(row[k]) for k in ['mean','low','high']];col=teal if m>0 else red
 a.errorbar(m,ys[i],xerr=[[m-l],[h-m]],fmt='o',capsize=4,lw=2,color=col)
 a.text(h+2,ys[i],f'{m:+.1f}',va='center',color=col,size=9,weight='bold')
a.set_yticks(ys,[names[r['source']]+' → '+names[r['panel']] for r in rows])
a.set(xlim=(-57,24),ylim=(-.5,6.5),xlabel='Millinats saved per target')
a.set_title('Training mixture → evaluation text',loc='left',weight='bold',color=ink)
r=list(csv.DictReader(open('null.csv')))
for i,k in enumerate(['exchange_disjoint','observed_disjoint']):
 b.barh(np.array([5,4,2,1])+.17*(1-2*i),[100*float(v[k]) for v in r],height=.31,color=[ink,red][i],label=['Reassigned','Observed'][i])
b.set_yticks([5,4,2,1],['R → rOpenSci','R → Carpentries','B → rOpenSci','B → Carpentries'])
b.set(xlim=(0,100),ylim=(-.45,5.6),xlabel='Shared histories with no common next token (%)')
b.set_title('Same history, different answers',loc='left',weight='bold',color=ink)
b.legend(frameon=False,ncol=2,loc='lower left',fontsize=9)
for ax in [a,b]:ax.tick_params(length=0);ax.spines[:].set_visible(False)
fig.text(.04,.04,'Left panel shows adjusted paired intervals over three starts and document groups. Right panel shows exact reassignment within each observed history. R = Reuters, B = BillSum.',fontsize=9,color=ink)
fig.savefig('partners.png',dpi=160)
