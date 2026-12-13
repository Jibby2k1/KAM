import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
data=list(csv.DictReader(open('stages.csv')))
ink='#102f43';colors=['#006f63','#b44821']
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink})
fig,axs=plt.subplots(1,3,figsize=(13.6,5.9))
fig.subplots_adjust(left=.063,right=.985,top=.72,bottom=.29,wspace=.26)
fig.text(.032,.91,'How much of the turn reaches an AdamW step?',weight='bold',size=20)
fig.text(.032,.831,'Same incoming optimizer state for both candidates. Thin lines show the nine starts. Measurements pool the last 512 training updates.',size=11)
for ax,(field,title) in zip(axs,[('loss','Directional gap  ·  1 − cosine'),('relative','Relative distance'),('rms_change','Absolute distance  ·  RMS × 1,000')]):
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,labelsize=9,pad=6)
 ax.grid(axis='y',alpha=.18)
 ax.set_title(title,weight='bold',size=12,loc='left',pad=10)
 labels=['Clipped','Scaled','Momentum','Decay'] if field!='rms_change' else ['Scaled','Momentum','Decay']
 keys='CVMW' if field!='rms_change' else 'VMW'
 ax.set_xticks(range(len(labels)),labels,rotation=18,ha='right')
 for a,c in zip('IR',colors):
  z=np.array([[float(r[field]) for r in data if r['arm']==a and r['end']=='2048' and r['stage']==k] for k in keys])
  if field=='rms_change':z*=1000
  ax.plot(z,lw=.9,alpha=.17,color=c)
  ax.plot(z.mean(1),lw=2.5,marker='o',ms=5,color=c)
 ax.set_ylim(bottom=0)
fig.legend([Line2D([],[],color=c,marker='o') for c in colors],['Full training path','Reflected training path'],loc='lower center',bbox_to_anchor=(.5,.075),frameon=False,ncol=2)
fig.text(.032,.039,'Relative distance uses the root mean square of the two lengths as its unit. Absolute distances begin after scaling, in units of parameter change.',size=9.7)
fig.savefig('optimizer.png',dpi=160)
