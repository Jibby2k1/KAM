import matplotlib.pyplot as plt,numpy as np,csv
r=list(csv.DictReader(open('runscore-controls.csv')))
g=list(csv.DictReader(open('runscore-gates.csv')))
fig,(a,b)=plt.subplots(1,2,figsize=(11.4,4.8),sharey=True)
for ax,tests in [(a,[(g,'coupled','raw','One ordinary model'),(r,'same','AA','Two ordinary models')]),(b,[(r,'same','TT','Same start'),(r,'cross','TT','Different starts')])]:
 for i,(source,m,ref,label) in enumerate(tests):
  vals=[v for v in source if v['arm']=='D' and v['method']==m and v['baseline']==ref]
  assert [v['panel'] for v in vals]==['abstract','kube','wire','bill']
  x,l,h=np.array([[float(v[k]) for v in vals] for k in ['gain','low','high']])*1000
  ax.errorbar(x,np.arange(4)[::-1]+.12-.24*i,xerr=[x-l,h-x],color=['#1a6c75','#af4d24'][i],fmt='o',capsize=3,label=label)
 ax.axvline(0,color='#52576a',lw=1);ax.set_ylim(-.45,3.5)
 ax.spines[:].set_visible(False);ax.tick_params(length=0)
 ax.set_xlabel('Millinats saved per token')
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,frameon=False,fontsize=9)
a.set_yticks(np.arange(4)[::-1],['Europe PMC','Kubernetes','Reuters','BillSum'])
a.set_title('Compared with ordinary models',loc='left')
b.set_title('Compared with two specialist models',loc='left')
fig.suptitle('Does mixing one ordinary model with one specialist help?',fontsize=15,fontweight='bold')
fig.subplots_adjust(left=.12,right=.99,bottom=.28,top=.80,wspace=.12)
fig.text(.53,.025,'Dot attention  ·  positive favors the mixed pair  ·  95% intervals adjusted within each experiment',ha='center',fontsize=9)
fig.savefig('trust.png',dpi=130)
