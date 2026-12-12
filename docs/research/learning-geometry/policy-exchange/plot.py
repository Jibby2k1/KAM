import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
r=json.load(open('results.json'));b=json.load(open('broader.json'))
fig,axes=plt.subplots(1,3,figsize=(14.3,6.1))
fig.subplots_adjust(left=.065,right=.975,bottom=.26,top=.71,wspace=.39)
fig.text(.035,.9,'Can a model read a signal without relying on it?',weight='bold',fontsize=21,color='#173346')
fig.text(.035,.816,'Block two   /   Change one coordinate of the query input while keeping keys, values and the residual path fixed.',fontsize=12,color='#405867')
for j,ax in enumerate(axes):
 for i,(arm,color) in enumerate([('dot','#245985'),('radial','#b34d2a')]):
  ys=[]
  for n in r:
   a=r[n][arm];p=b[n]['all'][arm]
   y=[np.array(a['balanced']['fits'])*100,np.array(a['specific']['fits']),np.array(p['query']['avg']['fits'])][j]
   ys.append(y)
  x=np.arange(3)+(i-.5)*.32
  for xx,y in zip(x,ys):
   ax.scatter(xx+np.linspace(-.08,.08,9),y,color=color,s=16,alpha=.48,lw=0)
  ax.scatter(x,np.mean(ys,1),color=color,s=150,marker='_',lw=3,label=arm.capitalize())
 ax.set_xticks(range(3),['C4','arXiv','PubMed'])
 ax.set_title(['Identify the encoding','Swap vs equal-size control','Swap vs native query'][j],fontsize=12,pad=12)
 ax.set_ylabel(['Balanced accuracy (%)','Extra loss (millinats per target)','Extra loss (millinats per target)'][j])
 ax.grid(axis='y',alpha=.13);ax.spines[['left','right','top']].set_visible(False);ax.tick_params(length=0,pad=5)
 ax.axhline(0 if j else 50,color='#788b98',lw=1)
 ax.set_xlim(-.48,2.48)
 ax.set_xlabel('Same next token' if j<2 else 'All eligible next tokens',labelpad=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.066),ncol=2,frameon=False)
fig.text(.035,.035,'Bars show means. Dots show three training seeds crossed with three assignments of text to encodings. All scored positions share the last four input tokens.',fontsize=10,color='#405867')
fig.savefig('policy.png',dpi=150)
