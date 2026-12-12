import numpy as np, csv,math
import matplotlib.pyplot as plt
r=list(csv.DictReader(open('contrasts.csv')))
def find(d,p,c):
 return next(x for x in r if x['decoder']==d and x['panel']==p and x['contrast']==c and x['adjusted']=='True')
fig,axes=plt.subplots(1,2,figsize=(12,5.3),dpi=150)
bg='#fbfaf7';navy='#203348'
fig.patch.set_facecolor(bg)
fig.text(.055,.92,'Does the timing signal help on new articles?',fontsize=19,weight='bold',color=navy)
fig.text(.055,.85,'Millinats per target   /   bars show simultaneous 95% intervals   /   filled points pass the seed and interval checks',fontsize=10.5,color=navy)
for j,(ax,tests,title) in enumerate(zip(axes,[['G','vsSham'],['H','R','H-S']],['All positions · loss saved','Inactive positions · what remains?'])):
 ax.set_facecolor(bg);ax.axvline(0,color='#85929c',lw=1)
 ax.set_title(title,loc='left',weight='bold',color=navy,fontsize=12,pad=9)
 ax.set_yticks(range(3,-1,-1),['Dot · XSum','Dot · arXiv','Radial · XSum','Radial · arXiv'])
 ax.tick_params(length=0,pad=5,labelcolor=navy)
 ax.spines[:].set_visible(False)
 ax.set_ylim(-.56,3.56)
 ax.grid(axis='x',alpha=.18)
 for i,(d,p) in enumerate([(a,b) for a in ['Dot','Radial'] for b in ['XSum','arXiv']]):
  for t,c in enumerate(tests):
   v=find(d,p,c)
   x,lo,hi=map(float,[v[k] for k in ('millinats','lo','hi')])
   color=['#007a72','#b44923','#6e55aa'][t]
   leg={'G':'vs baseline','vsSham':'vs shuffled rows','H':'Removal cost','R':'Gain left','H-S':'Excess vs sham'}
   ax.errorbar(x,3-i+(.5*(len(tests)-1)-t)*.22,xerr=[[x-lo],[hi-x]],fmt=['o','D','s'][t],color=color,mfc=color if v['pass_positive']=='True' else bg,label=leg[c] if not i else None,ms=6,capsize=2.5,lw=1.4)
 ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.11),ncol=len(tests),fontsize=9,handlelength=1,columnspacing=1)
fig.subplots_adjust(left=.13,right=.97,wspace=.41,top=.73,bottom=.25)
fig.text(.05,.045,'Inactive means the real indicator is off at both current and previous positions. Excess also requires the shuffled indicator to be off twice.',color=navy,fontsize=9)
fig.savefig('replication.png')
