from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
def read(file):
 with (root/file).open() as f:return list(csv.DictReader(f))
def components(rows):
 t={r['contrast']:float(r['mean'])*1000 for r in rows}
 a,b,c=[t['dot_S_'+x] for x in ['I_vs_B','J_vs_I','J_vs_B']]
 assert abs(a+b-c)<1e-7
 return a,b,c
replay=read('replay-tests.csv')
data={k:components([r for r in replay if r['source']==s]) for s,k in [('books','Books'),('wire','News'),('bill','Bills')]}
for key,name in [('journal','Journals'),('nlp','NLP')]:
 if (root/(key+'-tests.csv')).exists():data[name]=components(read(key+'-tests.csv'))
fig,ax=plt.subplots(figsize=(9,4.8))
x=np.arange(len(data))
for i,(label,c) in enumerate(zip(['Repeat odds','Within each group','Combined'],['#08786f','#bf5427','#343f69'])):
 vals=np.array(list(data.values()))[:,i]
 bars=ax.bar(x+(i-1)*.25,vals,.22,color=c,label=label)
 ax.bar_label(bars,fmt='%+.1f',fontsize=9,padding=3)
ax.set_xticks(x,list(data),fontsize=11)
ax.set_ylabel('Millinats saved per token')
ax.axhline(0,color='#465365',lw=.9)
ax.grid(axis='y',alpha=.15)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.margins(y=.23)
ax.legend(ncol=3,frameon=False,loc='upper left',bbox_to_anchor=(-.02,1.13))
fig.suptitle('Which part of calibration travels across sources?',fontweight='bold',x=.09,ha='left',fontsize=16)
fig.text(.09,.03,'Dot attention, transition training, 16 starts. First three sources previously examined. Positive means lower loss.',fontsize=9)
fig.tight_layout(rect=[0,.065,1,.97])
fig.savefig(root/'group-odds.png',dpi=175)
