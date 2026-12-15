import matplotlib.pyplot as plt,numpy as np,csv
t=list(csv.DictReader(open('tests.csv')))
m=list(csv.DictReader(open('motion.csv')))
fig,ax=plt.subplots(1,2,figsize=(11,5.3),layout='constrained',sharey=True)
names=['Reuters','Reuters → rOpenSci','Reuters → Carpentries','BillSum','BillSum → rOpenSci','BillSum → Carpentries']
for a,k,title in zip(ax,'SD',['Spline','Additive']):
 a.axvline(0,color='#939ca5',lw=1)
 for i,(key,label,color) in enumerate(zip(['HR','DR','BD','DO'],['Confidence vs random','Decoder loss vs random','Relative vs decoder loss','Decoder loss vs ordinary'],['#be4b37','#0c8177','#a76e02','#3554a5'])):
  rows=[r for r in t if r['kind']==k and r['contrast']==key]
  g,l,h=np.array([[float(r[v]) for v in ['gain','lo','hi']] for r in rows]).T
  a.errorbar(g,np.arange(6)[::-1]+(.30-.20*i),xerr=[g-l,h-g],fmt='o',color=color,ms=5,label=label,lw=1.5)
 for j in [1,3,5]:a.axhspan(j-.48,j+.48,color='#f3f5f8',zorder=-3)
 a.set_yticks(np.arange(6)[::-1],names);a.set_title(title,weight='bold')
 a.spines[['right','left','top']].set_visible(False)
 a.tick_params(axis='y',length=0)
 a.set_xlabel('Saving in millinats per token   → better')
ax[0].legend(loc='lower center',bbox_to_anchor=(1,1.07),ncol=2,frameon=False,fontsize=9)
fig.suptitle('Which examples deserve more learning weight?',fontsize=16,weight='bold')
fig.savefig('ranking.png',dpi=160)
