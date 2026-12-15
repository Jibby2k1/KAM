import matplotlib.pyplot as plt
import numpy as np,csv
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#162d40','axes.labelcolor':'#162d40','xtick.color':'#29435a','ytick.color':'#29435a'})
freq=list(csv.DictReader(open('frequency.csv')))
scores=list(csv.DictReader(open('scores.csv')))
fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.7))
fig.subplots_adjust(left=.12,right=.98,bottom=.18,top=.73,wspace=.53)
fig.text(.02,.91,'Most loops sit outside the leading choices',fontsize=21,weight='bold')
fig.text(.02,.833,'Full next-token forecasts across 262,592 positions. Lower log loss means a better prediction.',fontsize=12)
for j,(name,label,col) in enumerate([('held','Web','#086e71'),('joss','JOSS','#bd542a')]):
 row=next(r for r in freq if r['panel']==name and r['type']=='with_prior')
 vals=[100*int(row[k])/int(row['prefixes']) for k in ['any','involves_top','among_top3']]
 s={r['arm']:float(r['nll']) for r in scores if r['panel']==name}
 for ax,v,fmt in [(a,vals,'%.1f%%'),(b,[1000*(s['wb1']-s[k]) for k in ['mode','project','product','count']],'%.2f')]:
  bars=ax.barh(np.arange(len(v))+.35*(j-.5),v,height=.31,color=col,label=label)
  ax.bar_label(bars,fmt=fmt,padding=4,fontsize=10)
a.set(yticks=range(3),yticklabels=['Anywhere','Includes #1','Among top 3'],xlim=(0,109))
b.set(yticks=range(4),yticklabels=['One reference','Projected','Product','Exact count tilt'],xlim=(0,22))
for ax in (a,b):ax.invert_yaxis();ax.tick_params(length=0);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
a.legend(loc='lower right',frameon=False)
a.set_title('Cycle incidence in eligible prefixes (%)',loc='left',pad=12,weight='bold')
b.set_title('Savings over WB1 (millinats per token)',loc='left',pad=12,weight='bold')
fig.text(.02,.045,'Left uses 34,459 Web and 51,694 JOSS prefixes with three or more choices. Right includes every target, even when absent from memory.',fontsize=10)
fig.savefig('cycles.png',dpi=160)
