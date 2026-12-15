import numpy as np, matplotlib.pyplot as plt,csv
scores={(r['panel'],r['ref']):r for r in csv.DictReader(open('capscores.csv'))}
slices={(r['panel'],r['slice']):float(r['contribution']) for r in csv.DictReader(open('capslices.csv'))}
doc=['scipy','sklearn','pandas'];web=['c4','fineweb','pubmed','arxiv']
names=['SciPy','scikit-learn','pandas'];colors=['#147562','#bc4923'];fg='#183349'
plt.rcParams.update({'font.size':11,'text.color':fg,'xtick.color':fg,'ytick.color':fg,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(left=.11,right=.968,top=.72,bottom=.19,wspace=.52)
fig.text(.03,.9,'After repeated spaces, the expensive mistake was missing the exit',weight='bold',fontsize=19)
fig.text(.03,.82,'Savings from scaling the memory update, in millinats per predicted token. Positive values mean lower loss.',fontsize=12)
for j,(key,label) in enumerate([('continue','Same symbol next'),('exit','Different symbol next')]):
 v=[slices[k,key] for k in doc]
 bars=a.barh(np.arange(3)+.32*(j-.5),v,.31,color=colors[1-j],label=label)
 a.bar_label(bars,padding=3,fmt='%+.1f',fontsize=10)
a.set(xlim=(-95,310),yticks=range(3),yticklabels=names);a.invert_yaxis()
a.legend(loc='upper center',bbox_to_anchor=(.5,-.11),frameon=False,ncol=2,fontsize=10)
a.set_title('Documentation  /  contribution by outcome',loc='left',fontsize=12,weight='bold')
for i,k in enumerate(web):
 r=scores[k,'split'];v,lo,hi=[float(r[t]) for t in ['gain','lo','hi']]
 b.plot([lo,hi],[i,i],lw=2,c=fg)
 b.scatter([v],[i],s=50,c=colors[int(lo< -1)],zorder=5)
b.axvspan(-2.3,-1,color='#ffdfcd',alpha=.8)
b.axvline(-1,ls='--',color=colors[1])
b.set(xlim=(-2.3,10.2),ylim=(3.45,-.45),yticks=range(4),yticklabels=['C4','FineWeb-Edu','PubMed','arXiv'])
b.set_title('Articles  /  total and adjusted interval',fontsize=12,loc='left',weight='bold')
for ax in (a,b):ax.axvline(0,c='#6e8892',lw=1);ax.tick_params(length=0)
fig.text(.565,.075,'Orange marks harm beyond the registered tolerance of 1.',fontsize=10)
fig.savefig('exit-cost.png',dpi=160)
