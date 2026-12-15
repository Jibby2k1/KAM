import numpy as np
import matplotlib.pyplot as plt
import csv
rows=list(csv.DictReader(open('scores.csv')))
fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
for ax,src,label in zip(axes,['wire','bill'],['Reuters mixture','BillSum mixture']):
 rr=[r for r in rows if r['source']==src]
 for j,r in enumerate(rr):
  v=float(r['ppl']);color='#006b65' if not j else '#4c5d80'
  ax.barh(-j,v,.57,color=color)
  ax.text(v+max(float(q['ppl']) for q in rr)*.02,-j,f'{v:.1f}',va='center',color=color,weight='bold')
 ax.set_yticks(-np.arange(8),['Two-token blend','Decoder','Count table','One-token blend','Unigram blend','Shifted blend','Calibrated decoder','Uniform blend'])
 ax.set_xlim(0,max(float(q['ppl']) for q in rr)*1.24)
 ax.set_title(label,loc='left',weight='bold')
 ax.set_xlabel('Perplexity  ·  lower is better')
 ax.spines[:].set_visible(False);ax.tick_params(length=0)
fig.suptitle('Predicting the next token on 88 new articles',fontsize=16,weight='bold')
fig.tight_layout();fig.savefig('transfer.png',dpi=165)
