import csv,numpy as np
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('cross.csv')))
xs=['stale','later_features','later_logits','delayed']
fig,axs=plt.subplots(1,2,figsize=(12,5),sharex=True,sharey=True)
ink='#163047'
fig.subplots_adjust(left=.21,right=.97,top=.73,bottom=.23,wspace=.14)
fig.text(.04,.91,'What does the extra readout need during training?',size=20,color=ink,weight='bold')
fig.text(.04,.826,'Scientific abstracts   /   Savings against the pass-two base in millinats per target   /   16 paired starts',size=12,color=ink)
data=np.array([[1000*next(float(r['saving']) for r in rows if (r['source'],r['model'],r['arm'])==('articles',m,a)) for a in xs] for m in ['dot','radial']])
for i,ax in enumerate(axs):
 ax.set_title(['Dot','Radial'][i],color=ink,weight='bold')
 ax.axvline(0,color=ink,lw=1)
 ax.set_yticks([3,2,1,0],['Both from pass 1','New states only','New scores only','Both from pass 2'])
 ax.set_xlim(min(-10,data.min()-47),max(22,data.max()+22))
 ax.tick_params(length=0,pad=8,labelcolor=ink)
 ax.spines[:].set_visible(False)
 for j,v in enumerate(data[i]):
  col='#117e76' if v>0 else '#b24c27'
  ax.barh(3-j,v,color=col,height=.53)
  ax.text(v+(1.8 if v>0 else -1.8),3-j,f'{v:+.2f}',va='center',ha='left' if v>0 else 'right',color=col,weight='bold')
fig.text(.04,.064,'Every readout is evaluated with the same pass-two model. Only the inputs to readout training change.',size=11,color=ink)
fig.savefig('training.png',dpi=180)
