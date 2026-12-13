import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
data=list(csv.DictReader(open('scores.csv')))
ink='#102f43';colors=['#235eab','#006f63','#b44821']
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink})
def vec(panel,arm,mode,k):
 return np.array([float(r[k]) for r in data if r['panel']==panel and r['arm']==arm and r['mode']==mode])
fig,axs=plt.subplots(2,2,figsize=(12.5,8.3),sharex='col')
fig.subplots_adjust(left=.18,right=.96,top=.786,bottom=.15,wspace=.29,hspace=.24)
fig.text(.038,.924,'Does the radial rule change what a gradient can do?',fontsize=19,weight='bold')
fig.text(.038,.864,'Each dot is one start. The left panel tests sensitivity at the original scale. The right panel tests usefulness after calibration.',fontsize=11)
for row,p in enumerate(['dev','text']):
 for j,ax in enumerate(axs[row]):
  ax.spines[:].set_visible(False)
  ax.grid(axis='x',alpha=.18)
  ax.tick_params(length=0,pad=6,labelsize=9)
  ax.axvline(1 if j==0 else 0,color='#8e9ca4',lw=1)
  ax.set_yticks([2,1,0],['Dot','Radial','Penalty only'] if j==0 else [])
  ax.set_ylim(-.5,2.5)
  if j==0:ax.set_ylabel(['Dev windows','Five text sources'][row],weight='bold',labelpad=14)
  if row==0:ax.set_title(['Symmetric KL relative to row signs','Loss change at matched calibration cost'][j],loc='left',weight='bold',pad=14,fontsize=12)
  if row==1:ax.set_xlabel(['Ratio  ·  larger means more movement','Micronats per target  ·  lower is better'][j],labelpad=10)
  for i,k in enumerate('DRP'):
   if j==0:
    vals=vec(p,k,'native','kl')/vec(p,k,'signs','kl')
    center=np.exp(np.log(vals).mean())
   else:
    vals=vec(p,k,'matched','nll')*1e6
    center=vals.mean()
   y=2-i
   ax.scatter(vals,y+np.linspace(-.18,.18,9),s=24,color=colors[i],alpha=.65)
   ax.scatter([center],[y],marker='D',s=75,edgecolor='white',zorder=3,color=colors[i])
fig.text(.038,.036,'Diamonds give geometric mean ratios and arithmetic mean loss changes. Penalty only isolates the derivative of the key length term in the radial model.',size=9.5)
fig.savefig('comparison.png',dpi=160)
fig,axs=plt.subplots(1,2,figsize=(12.8,5.6))
fig.subplots_adjust(left=.13,right=.96,top=.73,bottom=.28,wspace=.41)
fig.text(.032,.913,'Equal calibration cost, different effects on other text',weight='bold',size=19)
fig.text(.032,.835,'Every direction was sized to the same KL target on separate windows. Each bar below averages nine starts on the five text sources.',size=10.4)
for j,ax in enumerate(axs):
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6,labelsize=9);ax.grid(axis='x',alpha=.18)
 ax.set_axisbelow(True)
 ax.axvline(1 if j==0 else 0,color=ink,lw=1,ls='--')
 ax.set_yticks([2,1,0],['Dot','Radial','Temperature'])
 ax.set_title(['Realized movement / target','Prediction loss saved'][j],weight='bold',loc='left',size=12,pad=12)
 ax.set_xlabel(['Multiple of calibration KL','Micronats per target'][j],labelpad=10)
 ax.set_xlim(0,[11.3,22][j])
 for i,(arm,mode) in enumerate([('D','matched'),('R','matched'),('R','temperature')]):
  value=vec('text',arm,mode,['kl','nll'][j]).mean()*[1e9,-1e6][j]
  ax.barh(2-i,value,.48,color=colors[i])
  ax.text(value+.22,2-i,f'{value:.2f}',va='center',fontsize=10,weight='bold')
fig.text(.032,.062,'Temperature uses the radial model and changes confidence without reordering tokens. These are local changes from each direction’s own reference.',size=9.8)
fig.savefig('budget.png',dpi=160)
