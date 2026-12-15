import matplotlib.pyplot as plt
import csv
def read(f):
 with open(f+'.csv') as src:return [r for r in csv.DictReader(src) if r['arm']=='O']
m=read('metrics')
s=read('sensitivity')
fig,axes=plt.subplots(1,2,figsize=(11.5,5.3),sharey=True)
fig.subplots_adjust(left=.215,right=.98,top=.72,bottom=.205,wspace=.09)
for ax,panel,title in zip(axes,['abstract','kube'],['Europe PMC','Kubernetes']):
 ax.set_title(title,loc='left',weight='bold',fontsize=13)
 ax.axvline(0,c='#52657c')
 ax.axhspan(1.55,2.45,color='#edf4f8')
 for i,k in enumerate(['raw','target','original','proportions','familiar']):
  if i<2: a,b=[float(r['gain'])*1000 for r in m if r['panel']==panel and r['match']==k]
  else:
   r,=[r for r in s if r['panel']==panel and r['match']=='context' and r['rule']==k]
   a,b=[float(r[x])*1000 for x in ('familiar','external')]
  ax.plot([a,b],[4-i]*2,c='#aab6c4',lw=2)
  for x,c,marker in [(a,'#116669','o'),(b,'#b43d17','D')]:
   ax.scatter(x,4-i,c=c,marker=marker,s=60,zorder=5,edgecolor='white')
 ax.set(xlim=(-18,7),ylim=(-.5,4.5),xticks=[-15,-10,-5,0,5],yticks=range(5),yticklabels=['Familiar proportions*','Smaller proportion*','Token + context','Token only','Original samples'])
 ax.tick_params(length=0,pad=7,labelsize=11)
 ax.spines[:].set_visible(False)
fig.text(.035,.91,'The same query correction can help or hurt as the token mix changes',size=17,weight='bold',color='#172f47')
fig.text(.035,.833,'●  Reuters + BillSum',color='#116669',size=12)
fig.text(.26,.833,'◆  External source',color='#b43d17',size=12)
fig.text(.49,.833,'Millinats saved per token    ← hurts      helps →',size=11)
fig.text(.035,.054,'Shaded row uses the smaller count in each shared cell.   * Exploratory weights on the same shared cells.',size=11)
fig.savefig('mix.png',dpi=170)
