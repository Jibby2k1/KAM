import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(n):return list(csv.DictReader(open(n+'.csv')))
g=read('gates');m=read('means')
def loss(p,a,s,k):
 r,=[r for r in m if (r['panel'],r['axis'],int(r['step']),r['arm'])==(p,a,s,k)]
 return float(r['NLL'])*1000
def gate(p,a,k):
 r,=[r for r in g if (r['panel'],r['axis'],r['test'])==(p,a,k)]
 return np.array([float(r[v]) for v in ('mnat','low','high','sign')])
panels=['wire','bill','abstract','kube']
names=['Reuters','BillSum','Europe PMC','Kubernetes']
ink='#122b42';paper='#faf9f5';blue='#27669e';red='#bf4d26';green='#007667'
def setup(title,sub):
 f,axes=plt.subplots(1,4,figsize=(14,6),facecolor=paper,sharey=True)
 f.subplots_adjust(left=.12,right=.98,top=.71,bottom=.245,wspace=.16)
 f.text(.045,.892,title,color=ink,size=21,weight='bold')
 f.text(.045,.817,sub,color=ink,size=12)
 for ax,n in zip(axes,names):
  ax.set_facecolor('none')
  ax.spines[['top','right','left']].set_visible(False)
  ax.tick_params(length=0,pad=7)
  ax.set_title(n,weight='bold',color=ink,pad=12)
 return f,axes
f,axes=setup('Does the rest of the model move in the opposite direction?','Switch the correction off after training, then restore it. The two changes sum to the difference against ordinary dot attention.')
for ax,p in zip(axes,panels):
 ax.axhline(0,color='#94a3b3',lw=1)
 for k,ls in [('U','-'),('G','--')]:
  def parts(s):
   z,off,on=[np.mean([loss(p,a,s,v) for a in 'OP']) for v in ['Z',k+'0',k]]
   return z-off,off-on,z-on
  for v,c in zip(np.array([parts(s) for s in [8,32,128,512]]).T,[blue,red,ink]):
   ax.plot(range(4),v,color=c,ls=ls,lw=2,marker='o' if k=='U' else 's',ms=4.5,mfc=c if k=='U' else paper)
 ax.set(xticks=range(4),xticklabels=[8,32,128,512],xlim=(-.2,3.2),xlabel='Update')
axes[0].set_ylabel('Savings (millinats per target)')
f.legend(handles=[Line2D([],[],color=c,ls=l,label=n,lw=2.5) for c,l,n in [(blue,'-','Dot to switched off'),(red,'-','Restore correction'),(ink,'-','Combined'),('#747a89','-','Ordinary learning'),('#747a89','--','Detached replay')]],loc='lower left',bbox_to_anchor=(.075,.075),ncol=5,frameon=False)
f.text(.09,.045,'Averages across both orientations. In detached replay the correction receives recorded weights and sends no extra gradient into the query.',size=10)
f.savefig('coupling.png',dpi=150)
f,axes=setup('Isolating the effect of the extra gradient','The upper four rows measure savings by switching to the trained decoder with its correction off. The last two compare intact models.')
for ax,p in zip(axes,panels):
 ax.axvline(0,color='#8497a5',lw=1)
 for i,k in enumerate(['Z-U0','Z-G0','Z-P0','Z-Q0','Z-U','Z-H']):
  for a,dy,marker in [('O',.126,'o'),('P',-.126,'s')]:
   y=5-i+dy;v,l,h,s=gate(p,a,k)
   c=green if s>0 else red if s<0 else '#77899c'
   ax.plot([l,h],[y,y],color=c,lw=1.7)
   ax.scatter(v,y,marker=marker,color=c,s=20,zorder=3)
 ax.set(yticks=range(5,-1,-1),yticklabels=['Full training','Detached replay','Swapped layers','Swap + detach*','Full, intact','Detached, intact'],xlabel='Millinats per target')
lim=max(abs(k) for ax in axes for k in ax.get_xlim())
for ax in axes:ax.set_xlim(-lim,lim)
f.text(.09,.115,'All rows compare with dot. Green indicates a gain, orange a loss and gray an unresolved effect. Circles and squares indicate random and diagonal axes.',size=10)
f.text(.09,.059,'* The swapped replay includes correction gradients in clipping. Detached intact learns its own weights. Intervals adjust for 144 tests.',size=10)
f.savefig('coupling-tests.png',dpi=150)
