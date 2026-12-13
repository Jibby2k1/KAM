import matplotlib.pyplot as plt,numpy as np,csv
from pathlib import Path
from analysis import save
blue,red,ink='#176c88','#b24b21','#143344'
panels=['text','speech','books']
def read(p):return list(csv.DictReader(open(p)))
def style(ax):
 ax.grid(axis='x',alpha=.17);ax.tick_params(colors=ink,length=0,pad=6)
 for s in ax.spines.values():s.set_visible(False)
def compare():
 data=[read('../xpiececostsplit-v1b/tests.csv'),read('tests.csv')]
 rows=[]
 for i,t in enumerate(data):
  for r in t:rows.append(dict(control=['rotation','matched'][i],**r))
 save('controls',rows)
def chart():
 data=read('controls.csv')
 fig,axes=plt.subplots(1,2,figsize=(12.3,6.2),sharey=True)
 fig.subplots_adjust(left=.16,right=.97,top=.725,bottom=.2,wspace=.09)
 fig.text(.047,.91,'What changes when we isolate the nonlinear score?',color=ink,fontsize=19,weight='bold')
 fig.text(.047,.827,'●  Calibrated loss',weight='bold',color=blue,fontsize=12)
 fig.text(.246,.827,'◆  Log rank',weight='bold',color=red,fontsize=12)
 fig.text(.415,.827,'Positive means the targeted edit did more harm than the comparison.',color=ink,fontsize=11)
 for a,(arch,title) in enumerate([('radial','Remove from radial'),('dot','Insert into dot')]):
  ax=axes[a];ax.axvline(0,color=ink,lw=1)
  for h in [2.5,5.5]:ax.axhline(h,color='#bccad0',lw=.8)
  for i,p in enumerate(panels):
   for j,(ctrl,ref) in enumerate([('rotation','native'),('rotation','rotated'),('matched','rotated')]):
    for k,m in enumerate(['cal','logrank']):
     r,=[r for r in data if [r[t] for t in ('panel','arch','control','reference','metric')]==[p,arch,ctrl,ref,m]]
     v,l,u=[float(r[t])*1000 for t in ['estimate','lo','hi']]
     ax.errorbar(v,8-3*i-j+.132-.264*k,xerr=[[v-l],[u-v]],fmt='oD'[k],color=[blue,red][k],capsize=2.5,lw=1.8,ms=5)
  ax.set_yticks(range(8,-1,-1),sum(([p+'  /  native','rotation','matched rotation'] for p in ['Text','Speech','Books']),[]))
  ax.set_ylim(-.5,8.55);ax.set_title(title,loc='left',size=13,weight='bold',color=ink);style(ax)
 fig.text(.047,.086,'Differences in millinats per target. Bars show 95% intervals adjusted within each study. Axis ranges differ across panels.',color=ink)
 fig.text(.047,.04,'Each matched rotation preserves the amount of attention change for each query, measured by forward KL. Native means no intervention.',color=ink,fontsize=9.5)
 fig.savefig('effects.png',dpi=155)
def geometry():
 rows=[]
 for arch in ['dot','radial']:
  for seed in range(46101,46110):
   with np.load(f'receipts/{arch}-{seed}-C.npz') as f:
    for i in range(2):
     for h in range(3):
      co=f['coef'+str(i)][h];s=f['sv'+str(i)][h]
      radius2=2*co[0]+co[1:]@co[1:]
      assert radius2>0
      for panel in ['wire','reviews','xsum','arxiv','c4','denver','king','alameda','openstax']:
       v=f[panel+'_stats'][:,0,i,h].mean(0)
       rows.append(dict(arch=arch,seed=seed,layer=i+1,head=h,panel=panel,radius=np.sqrt(radius2),cond=s[0]/s[-1],shift=np.linalg.norm(co[1:]),relative=2*np.sqrt(v[2])/radius2,offset=2*v[1]/radius2))
 save('geometry',rows)
def scatter():
 data=read('geometry.csv')
 fig,axs=plt.subplots(1,2,figsize=(12,5.8),sharey=True,sharex=True)
 fig.subplots_adjust(left=.092,right=.968,top=.73,bottom=.24,wspace=.1)
 fig.text(.05,.91,'How closely do learned keys follow a sphere?',weight='bold',color=ink,fontsize=19)
 fig.text(.05,.825,'●  Dot',color=blue,weight='bold',fontsize=12);fig.text(.15,.825,'▲  Radial',color=red,weight='bold',fontsize=12)
 fig.text(.31,.825,'One point per trained head on textbook inputs. Each layer has 27 heads per rule.',color=ink)
 for i,ax in enumerate(axs):
  for j,arch in enumerate(['dot','radial']):
   cells=[r for r in data if r['arch']==arch and r['layer']==str(i+1) and r['panel']=='openstax']
   assert len(cells)==27
   ax.scatter([float(r['radius']) for r in cells],[100*float(r['relative']) for r in cells],color=[blue,red][j],marker='o^'[j],alpha=.78,edgecolor='white',s=66)
  style(ax);ax.grid(axis='y',alpha=.17);ax.set_title('Block '+str(i+1),loc='left',weight='bold',color=ink)
  ax.set_xlabel('Fitted radius in key coordinates',color=ink)
 axs[0].set_ylabel('RMS deviation of squared radius (%)',color=ink)
 fig.text(.05,.065,'The sphere is fitted on development text. Zero deviation would put every evaluated key exactly on that sphere.',color=ink)
 fig.text(.05,.02,'The vertical axis divides RMS squared-distance error by the fitted radius squared. Both measurements use all 64 dimensions.',color=ink,fontsize=9.5)
 fig.savefig('geometry.png',dpi=155)
if __name__=='__main__':compare();chart();geometry();scatter()
