import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
scores=read('scores')
tests=read('tests')
ink='#102f43';teal='#107665';orange='#bc4b21';blue='#245fa9';gold='#a2730a'
panels=['text','speech','books'];titles=['Five text sources','Municipal transcripts','Textbook prose']
def series(p,a,k):
 return np.array([float(r[k]) for r in scores if r['panel']==p and r['arm']==a])
def style(ax):
 ax.grid(axis='y',alpha=.18);ax.tick_params(colors=ink,length=0,pad=6,labelsize=9)
 for s in ax.spines.values():s.set_visible(False)
fig,axs=plt.subplots(2,3,figsize=(13.3,7.4),sharey='row')
fig.subplots_adjust(left=.083,right=.98,top=.754,bottom=.18,hspace=.34,wspace=.10)
fig.text(.045,.918,'What does each block learn from the key penalty?',fontsize=20,weight='bold',color=ink)
fig.text(.045,.852,'All four radial variants make predictions the same way. The lines show which blocks receive the extra gradient during training.',color=ink,fontsize=11)
x=np.arange(7);keys=['cal','logrank'];desc=['Loss saved','Log rank reduction']
for i,k in enumerate(keys):
 for j,p in enumerate(panels):
  ax=axs[i,j];style(ax)
  ax.axvspan(4,6.13,color='#f0f3f5')
  ax.axhline(0,lw=1,color='#58717b')
  for a,c,marker in zip('NBAC',[gold,orange,blue,teal],'s^oD'):
   y=1000*(series(p,'D',k)-series(p,a,k))
   ax.plot(x,y,color=c,lw=2,marker=marker,ms=4)
  ax.set_xlim(-.12,6.12);ax.set_xticks(x,['0','32','128','512','1024','1536','2048'])
  if not i:ax.set_title(titles[j],loc='left',weight='bold',color=ink,fontsize=12,pad=10)
  if not j:ax.set_ylabel(desc[i],color=ink,weight='bold')
fig.legend([Line2D([],[],color=c,marker=m,lw=2) for c,m in zip([gold,orange,blue,teal],'s^oD')],['Neither','Second only','First only','Both'],loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.064))
fig.text(.045,.032,'Millinats per target relative to dot attention. Higher is better. Shading marks ordinary training after count guidance ends. Checkpoints are evenly spaced.',fontsize=9.6,color=ink)
fig.savefig('learning.png',dpi=150)
fig,axs=plt.subplots(1,3,figsize=(13,5.9),sharey=True)
fig.subplots_adjust(left=.20,right=.98,top=.73,bottom=.21,wspace=.12)
fig.text(.04,.91,'Which differences survive at the final checkpoint?',fontsize=19,weight='bold',color=ink)
fig.text(.04,.834,'●  Calibrated loss saved',color=blue,weight='bold',fontsize=12)
fig.text(.30,.834,'◆  Log rank reduction',color=orange,weight='bold',fontsize=12)
fig.text(.54,.834,'Positive values favor the first choice in each row.',color=ink)
lo=min(-float(r['hi'])*1000 for r in tests);hi=max(-float(r['lo'])*1000 for r in tests);pad=(hi-lo)*.055
for j,p in enumerate(panels):
 ax=axs[j];style(ax);ax.grid(False);ax.grid(axis='x',alpha=.2)
 ax.axvline(0,lw=1,color=ink)
 for i,pair in enumerate(['AB','CN','CA','CB','ND']):
  for h,k in enumerate(keys):
   r,=[v for v in tests if v['panel']==p and v['first']+v['second']==pair and v['metric']==k]
   v,l,u=[-float(r[key])*1000 for key in ['estimate','hi','lo']]
   c=[blue,orange][h]
   ax.errorbar(v,4-i+.13-.26*h,xerr=[[v-l],[u-v]],fmt='oD'[h],capsize=2.5,color=c,ms=6,lw=1.7,mfc='white' if r['decision']=='unresolved' else c)
 ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(-.5,4.5)
 ax.set_yticks(range(4,-1,-1),['First vs second only','Both vs neither','Both vs first only','Both vs second only','Neither vs dot'])
 ax.set_title(titles[j],color=ink,weight='bold',loc='left',fontsize=12)
fig.text(.04,.102,'Millinats per target. Bars give simultaneous 95% intervals for 30 contrasts. Hollow markers indicate inconclusive tests.',color=ink)
fig.text(.04,.05,'“Neither” retains the radial penalty in the forward calculation but blocks its direct derivative in both layers.',color=ink)
fig.savefig('endpoints.png',dpi=155)
