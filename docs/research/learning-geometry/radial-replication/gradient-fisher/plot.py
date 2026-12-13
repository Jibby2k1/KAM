import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
data=list(csv.DictReader(open('scores.csv')))
ink='#102f43';colors=['#006f63','#b44821']
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink})
def vec(a,k,f='kl'):
 return np.array([float(r[f]) for r in data if r['arm']==a and r['edit']==k])
fig,axs=plt.subplots(1,3,figsize=(13.7,6.1))
fig.subplots_adjust(left=.083,right=.98,top=.725,bottom=.265,wspace=.47)
fig.text(.032,.91,'Do equally large weight changes move predictions equally?',weight='bold',size=19)
fig.text(.032,.84,'Each dot represents a training start. The first two panels measure movement. The last asks whether the model assigned more probability to the true token.',size=10.7)
for ax,title in zip(axs,['Output sensitivity','Effect of inherited history','Change in prediction loss']):
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,labelsize=9,pad=5)
 ax.grid(axis='y',alpha=.18)
 ax.set_title(title,weight='bold',size=12,loc='left',pad=10)
for a,c,i in zip('IR',colors,[-1,1]):
 for ax,keys in zip(axs[:2],['SF','VW']):
  vals=np.stack([vec(a,k) for k in keys])
  xx=np.arange(2)+i*.055
  ax.plot(xx,vals,color=c,lw=1,alpha=.35,marker='o',ms=4)
  ax.plot(xx,np.exp(np.log(vals).mean(1)),color=c,lw=2.2,marker='D',ms=6)
  ax.set_yscale('log')
  ax.set_ylabel('Symmetric KL  ·  nats per target',size=9,labelpad=5)
  ax.set_xlim(-.28,1.28)
  ax.set_xticks([0,1],['Row signs','Actual'] if keys=='SF' else ['Scaled','With history'])
 x=(i+1)/2
 v=vec(a,'F','nll')*1e6
 axs[2].scatter(x+np.linspace(-.12,.12,9),v,color=c,s=24)
 axs[2].plot([x-.17,x+.17],[v.mean()]*2,color=c,lw=2)
axs[2].set_xlim(-.42,1.42)
axs[2].axhline(0,color=ink,lw=.95)
axs[2].set_ylabel('Full minus stopped  ·  micronats per target',size=9)
axs[2].set_xticks([0,1],['Full path','Reflected path'])
fig.legend([Line2D([],[],color=c,marker='o') for c in colors],['Full training path','Reflected training path'],loc='lower center',bbox_to_anchor=(.5,.083),frameon=False,ncol=2)
fig.text(.032,.04,'Diamonds show geometric means on log axes. Horizontal colored lines show arithmetic means. Negative loss change favors including the penalty derivative.',size=9.6)
fig.savefig('sensitivity.png',dpi=160)
