import matplotlib.pyplot as plt,numpy as np,csv
from pathlib import Path
assert Path('scores.done').exists()
fig,axes=plt.subplots(1,3,figsize=(11.2,4.8))
fig.subplots_adjust(left=.06,right=.97,bottom=.21,top=.72,wspace=.25)
fig.text(.043,.895,'What follows the training corpus?',weight='bold',size=20,color='#123046')
fig.text(.043,.806,'Each line holds the evaluation text and start fixed. Training switches between Reuters and BillSum.',size=11,color='#314d5a')
rows=list(csv.DictReader(open('scores.csv')))
for ax,label,fn in zip(axes,['Next-token loss (nats)','Top choice correct (%)','Target term (millinats)'],[
 lambda r:(float(r['linear_nll'])+float(r['spline_nll']))/2,
 lambda r:(float(r['linear_top1'])+float(r['spline_top1']))*50,
 lambda r:float(r['target'])*1000]):
 for p,col,dx in [('wire','#006e68',-.04),('bill','#b24c21',.04)]:
  z=np.array([[fn(r) for r in rows if r['eval']==p and r['train']==t] for t in ['wire','bill']])
  x=np.array([0,1])+dx
  ax.plot(x,z,'o-',color=col,alpha=.37,ms=4,lw=1)
  ax.plot(x,z.mean(1),'o-',color=col,ms=7,lw=2.5)
 ax.set_xlabel('Training mixture');ax.set_xticks([0,1],['Reuters','BillSum'])
 ax.set_xlim(-.17,1.17);ax.set_title(label,fontsize=12,weight='bold',pad=12)
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['bottom','left']].set_color('#ced6d8');ax.tick_params(length=0,pad=5)
 ax.grid(axis='y',alpha=.15);ax.margins(y=.15)
fig.text(.04,.075,'Reuters evaluation',color='#006e68',weight='bold')
fig.text(.235,.075,'BillSum evaluation',color='#b24c21',weight='bold')
fig.text(.435,.075,'Dark lines show means. Each mixture also contains ACL abstracts.',fontsize=10)
fig.text(.04,.018,'Loss and accuracy average both models. The target term measures the effect of exchanging their queries and keys relative to their midpoint.',color='#44596b',size=9.5)
fig.savefig('crossover.png',dpi=165)
