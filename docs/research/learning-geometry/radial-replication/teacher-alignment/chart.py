import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
read=lambda f:list(csv.DictReader(open(f+'.csv')))
tests=read('tests')
colors=['#12675d','#9b4520']
fig,axs=plt.subplots(1,4,figsize=(14,6),sharey=True)
fig.subplots_adjust(left=.14,right=.98,top=.74,bottom=.18,wspace=.16)
fig.text(.02,.92,'Does the right advice reach the right token?',fontsize=21,weight='bold',color='#112d44')
fig.text(.02,.85,'Each control loss    −    one-token teacher loss     •     Positive values mean lower loss with aligned advice     •     After withdrawal',fontsize=12,color='#42566a')
src=['wire','reviews','xsum','arxiv','c4']
for ax,arm,title in zip(axs,'LUGP',['Hard labels','Uniform','Token frequency','Shuffled advice']):
 ax.axvline(0,color='#68798a',lw=1)
 for i in range(5):
  if i%2==0:ax.axhspan(2*i-.5,2*i+1.5,color='#edf4f7',zorder=-1)
 for row in tests:
  if row['step']!='2048' or row['arm']!='C' or row['against']!=arm:continue
  m=int(row['model']=='radial')
  y=2*src.index(row['source'])+m
  cal=row['kind']=='cal'
  y+=.16 if cal else -.16
  a,b,c=[float(row[k])*1000 for k in ('lo','saving','hi')]
  color=colors[m]
  ax.plot([a,c],[y,y],color=color,lw=1.25)
  ax.scatter([b],[y],s=33,edgecolors=color,facecolors='white' if cal else color,zorder=3)
 ax.set_title('vs '+title,fontsize=12,weight='bold')
 ax.xaxis.set_major_locator(MaxNLocator(4))
 ax.spines[['top','right','left']].set_visible(False)
 ax.tick_params(axis='y',length=0)
ax.set_yticks(range(10),[s+'   '+m for s in ['Reuters','Reviews','XSum','arXiv','C4'] for m in ['dot','radial']])
ax.set_ylim(9.5,-.5)
fig.text(.02,.08,'Filled = raw     ○ = dev-calibrated        |        Savings in millinats per target, with separate panel scales and adjusted intervals',fontsize=11,color='#213c53')
fig.text(.02,.025,'Nine paired starts × 32-document blocks    /    Five previously evaluated sources    /    Lower loss is better',fontsize=10,color='#516477')
fig.savefig('marginal.png',dpi=150)
