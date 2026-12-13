"""Paired effects for the two questions, with separate scales and adjusted intervals."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
rows={(r["contrast"],r["metric"]):r for r in csv.DictReader(open("tests.csv"))}
assert len(rows)==42
fig,axs=plt.subplots(2,3,figsize=(13,7.3))
fig.subplots_adjust(left=.19,right=.975,top=.79,bottom=.17,hspace=.49,wspace=.32)
fig.text(.04,.93,"What survives when both models use counts?",fontsize=21,color='#17364b',weight='bold')
fig.text(.04,.87,"RFC abstracts    /    1,024 windows    /    24 paired fits per scorer    /    Positive values favor the change",fontsize=11)
colors=['#0d756c','#bb5124']
for i,(categories,labels) in enumerate([(['neural','mixed','interaction'],['Signed alone','Signed in blend','Change in gain']),(['neural-ss','neural-cc','count-ss','count-cc'],['Blend vs signed','Blend vs clamped','Signed blend vs count','Clamped blend vs count'])]):
 for j,(metric,title,scale) in enumerate([('cal','Loss saved · millinats',1000),('logrank','Log rank saved × 1,000',1000),('accuracy','Accuracy · points',100)]):
  ax=axs[i,j]
  ax.set_title(title,fontsize=11,loc='left',weight='bold')
  ax.axvline(0,color='#8394a4',ls='--',lw=1)
  for k,arch in enumerate(['dot','radial']):
   for y,c in enumerate(categories):
    r=rows[arch+'-'+c,metric]
    x,lo,hi=[scale*float(r[t]) for t in ('estimate','lo','hi')]
    ax.errorbar(x,y+.26*(k-.5),xerr=[[x-lo],[hi-x]],color=colors[k],lw=1.7,capsize=3,fmt='o',ms=5)
  ax.set_yticks(range(len(labels)),labels if not j else ['']*len(labels))
  ax.tick_params(axis='y',length=0)
  ax.margins(x=.08,y=.15)
  ax.invert_yaxis()
  ax.spines[['left','top','right']].set_visible(False)
  ax.grid(axis='x',alpha=.15)
fig.text(.04,.065,"● Dot",color=colors[0],weight='bold')
fig.text(.12,.065,"● Radial",color=colors[1],weight='bold')
fig.text(.22,.065,"Paired intervals adjusted across 42 tests. Each panel has its own scale. Blends average probabilities.",size=10)
fig.savefig('mix.png',dpi=165)
