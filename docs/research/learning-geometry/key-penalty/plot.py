import json,numpy as np,matplotlib.pyplot as plt
from pathlib import Path
s=json.loads(Path(__file__).with_name('results.json').read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.6))
fig.subplots_adjust(top=.75,bottom=.21,left=.09,right=.975,wspace=.32)
fig.suptitle('Can AdamW recover the original training path?',fontsize=17,x=.03,ha='left',weight='bold')
keys=['uncorrected','partial','mapped','identity']
for i,(k,color,label) in enumerate(zip(keys,['#a44c20','#e1a130','#007e72','#485781'],['Uncorrected','Native clipping norm omitted','Fully mapped','Identity implementation'])):
 v=np.array(s['mean_abs_training_drift'][k]).reshape(-1,16).mean(1)
 a.plot(np.arange(8,513,16),v,color=color,lw=2,label=label)
 z=[np.mean(np.abs(s['sources'][n]['drift'][k])) for n in ['c4','arxiv','pubmed']]
 b.bar(np.arange(3)+.19*(i-1.5),z,color=color,width=.17)
a.set(yscale='log',xlabel='Training update',ylabel='Mean absolute batch loss gap (nats)')
b.set(xticks=range(3),xticklabels=['C4','arXiv','PubMed'],ylabel='Mean absolute cost gap (millibits / byte)',yscale='log')
a.set_title('During training',loc='left',weight='bold')
b.set_title('At the end of training',loc='left',weight='bold')
for ax in [a,b]:
 ax.grid(axis='y',alpha=.2);ax.spines[['right','top']].set_visible(False)
fig.legend(loc='lower center',ncol=4,frameon=False)
fig.savefig(Path(__file__).with_name('transport.png'),dpi=160)
