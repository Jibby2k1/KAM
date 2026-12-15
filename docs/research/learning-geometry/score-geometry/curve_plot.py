import numpy as np,csv,matplotlib.pyplot as plt
data=list(csv.DictReader(open('curve-scores.csv')))
y=np.arange(6)[::-1]
a,b,c,d,e,f=1000*np.array([[float(row[k]) for k in ['ordinary','corrected','slope','kl','mid','gain_over_bound']] for row in data]).T
np.testing.assert_allclose(a-b,c-d,atol=1e-8)
np.testing.assert_allclose(e,(a-b)/2+f,atol=1e-8)
fig,(l,r)=plt.subplots(1,2,figsize=(11.6,5.6),layout='constrained',sharey=True)
for i in y:
 l.plot([c[i],a[i]-b[i]],[y[i]]*2,color='#acb4b9',lw=3)
 r.plot([(a[i]-b[i])/2,e[i]],[y[i]]*2,color='#acb4b9',lw=3)
for ax,x1,x2,h1,h2,title in [(l,c,a-b,'Initial slope','Full saving','The line shows the KL cost'),(r,(a-b)/2,e,'Half of full saving','Actual half saving','Half correction beats the chord bound')]:
 ax.plot(x1,y,'o',color='#b14e2b',label=h1,ms=6)
 ax.plot(x2,y,'D',color='#007367',label=h2,ms=5)
 ax.axvline(0,color='#516572',lw=1)
 ax.set_xlabel('Millinats per target   → better')
 ax.spines[['left','right','top']].set_visible(False)
 ax.tick_params(axis='y',length=0)
 ax.grid(axis='x',alpha=.13)
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=9,frameon=False)
 ax.set_title(title,pad=13)
l.set_yticks(y,['Reuters → Reuters','Reuters → Swift','Reuters → Julia','BillSum → BillSum','BillSum → Swift','BillSum → Julia'])
fig.suptitle('Subtracting a fixed score shift in the full decoder',fontsize=15,weight='bold')
fig.savefig('curve.png',dpi=180)
