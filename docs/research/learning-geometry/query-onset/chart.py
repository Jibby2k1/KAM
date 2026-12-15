import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
rows=list(csv.DictReader(open('gates.csv')))
panels=['wire','bill','abstract','kube']
names=['Reuters','BillSum','Europe PMC','Kubernetes']
ink='#122b42';paper='#faf9f5';blue='#27669e';red='#bf4d26';green='#007667'
def values(p,a,test):
 r,=[r for r in rows if r['panel']==p and r['arm']==a and r['test']==test]
 return [float(r[k]) for k in ('delta_mnat','low','high','sign')]
def setup(title,sub):
 f,axes=plt.subplots(1,4,figsize=(14,6),facecolor=paper,sharey=True)
 f.subplots_adjust(left=.1,right=.98,top=.71,bottom=.245,wspace=.16)
 f.text(.045,.892,title,color=ink,size=21,weight='bold')
 f.text(.045,.817,sub,color=ink,size=12)
 for ax,n in zip(axes,names):
  ax.set_facecolor('none')
  ax.spines[['top','right','left']].set_visible(False)
  ax.tick_params(length=0,pad=7)
  ax.set_title(n,weight='bold',color=ink,pad=12)
 return f,axes
f,axes=setup('What did each part contribute as the model learned?','Positive values mean lower prediction loss when the component is restored. Each point averages two restoration orders.')
steps=[1,8,32,128,512]
for ax,p in zip(axes,panels):
 ax.axhline(0,color='#94a3b3',lw=1)
 for a,style in zip('OP',['-','--']):
  for k,c in [('affine',blue),('residual',red)]:
   q=np.array([values(p,a,k+str(s)) for s in steps])
   ax.plot(range(5),q[:,0],ls=style,color=c,lw=2)
   for i,(val,lo,hi,sign) in enumerate(q):
    ax.scatter(i,val,facecolor=c if sign else paper,edgecolor=c,s=26,zorder=5)
 ax.set(xticks=range(5),xticklabels=steps,xlim=(-.2,4.2),xlabel='Update')
axes[0].set_ylabel('Savings (millinats per target)')
f.legend(handles=[Line2D([],[],color=c,ls=l,label=n,lw=2.5) for c,l,n in [(blue,'-','Affine part'),(red,'-','Remaining bend'),(ink,'-','Random axes'),(ink,'--','Diagonal axes')]],loc='lower left',bbox_to_anchor=(.085,.075),ncol=4,frameon=False)
f.text(.10,.045,'Filled dots pass the adjusted direction test. Lines connect measured checkpoints. Both components share the same trained weights.',size=10)
f.savefig('onset.png',dpi=150)
f,axes=setup('Does training on the bend alone beat ordinary attention?','Positive values favor the model on the right of each comparison. Bars show adjusted intervals over paired starts and data groups.')
tests=['D-U','D-A','D-R','A-R','U-R','S-R','R-F']
for ax,p in zip(axes,panels):
 ax.axvline(0,color='#8497a5',lw=1)
 for i,k in enumerate(tests):
  for a,dy,marker in [('O',.126,'o'),('P',-.126,'s')]:
   y=6-i+dy;v,l,h,s=values(p,a,k)
   c=green if s>0 else red if s<0 else '#77899c'
   ax.plot([l,h],[y,y],color=c,lw=1.7)
   ax.scatter(v,y,marker=marker,color=c,s=20,zorder=3)
 ax.set(yticks=range(6,-1,-1),yticklabels=['Dot → Full','Dot → Affine','Dot → Bend','Affine → Bend','Full → Bend','Sham → Bend','Bend → Refresh'],xlabel='Millinats per target')
lim=max(abs(k) for ax in axes for k in ax.get_xlim())
for ax in axes:ax.set_xlim(-lim,lim)
f.text(.10,.115,'Circles show random axes. Squares show diagonal axes. Green favors the right model, orange the left. Gray is unresolved.',size=11)
f.text(.10,.059,'16 paired starts per orientation. All four samples had been examined previously. Each model received 512 updates.',size=10)
f.savefig('onset-models.png',dpi=150)
