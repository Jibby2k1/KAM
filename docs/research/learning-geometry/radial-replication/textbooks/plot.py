import csv, numpy as np,matplotlib.pyplot as plt
from pathlib import Path
def read(k):return list(csv.DictReader(open(k)))
def make():
 rank=Path('../xpiecerank-v1')
 panels=[('text',rank/'tests.csv'),('speech',rank/'transfer/tests.csv'),('books',Path('tests.csv'))]
 table=[]
 for name,file in panels:
  items=[r for r in read(file) if r.get('step','2048')=='2048']
  items+=[r for r in read('../xpiecerankcontrols-v1/tests.csv') if r['panel']==name]
  for r in items:
   decision=r.get('decision','win' if r.get('passes')=='True' else 'unresolved')
   table.append(dict(panel=name,**{k:r[k] for k in ('first','second','metric','estimate','lo','hi','wins')},decision=decision))
 assert len(table)==68
 with open('across.csv','w') as f:
  out=csv.DictWriter(f,fieldnames=list(table[0]));out.writeheader();out.writerows(table)
def display():
 table=read('across.csv')
 colors=['#145b88','#ba4a20'];ink='#102c40'
 fig,axs=plt.subplots(1,3,figsize=(13,6),sharey=True)
 fig.subplots_adjust(left=.17,right=.978,top=.73,bottom=.22,wspace=.12)
 fig.text(.045,.91,'Does radial attention keep its advantage across domains?',fontsize=19,weight='bold',color=ink)
 fig.text(.045,.827,'●  Calibrated loss saved',color=colors[0],weight='bold',fontsize=12)
 fig.text(.29,.827,'◆  Reduction in log rank',color=colors[1],weight='bold',fontsize=12)
 fig.text(.56,.827,'Positive values favor radial over matched dot attention.',color=ink,fontsize=11)
 t=[r for r in table if r['first'].startswith('radial') and r['second'].startswith('dot')]
 bounds=np.array([[-1000*float(r[k]) for k in ('hi','lo')] for r in t])
 for ax,panel,title in zip(axs,['text','speech','books'],['Five text sources','Municipal transcripts','Textbook prose']):
  ax.axvline(0,lw=1,color=ink)
  for y in [.5,1.5,2.5]:ax.axhline(y,color='#e3ebf1',lw=.9)
  for i,arm in enumerate('LCUP'):
   rows=[r for r in t if r['panel']==panel and r['first']=='radial-'+arm]
   if not rows:
    ax.text(.5,.135,'No registered contrast',transform=ax.transAxes,ha='center',color='#697c8a',fontsize=9)
    continue
   for j,k in enumerate(['cal','logrank']):
    r,=[r for r in rows if r['metric']==k]
    v,l,h=[-1000*float(r[key]) for key in ('estimate','hi','lo')]
    ax.errorbar(v,3-i+.135-.27*j,xerr=[[v-l],[h-v]],lw=2,color=colors[j],fmt='oD'[j],ms=6,capsize=3,mfc='white' if r['decision']=='unresolved' else colors[j])
  ax.set_xlim(min(-4,bounds.min()-2),bounds.max()+2)
  ax.set_ylim(-.5,3.5);ax.set_yticks(range(3,-1,-1),['Ordinary','Count teacher','Uniform','Shuffled teacher'])
  ax.set_title(title,color=ink,loc='left',fontsize=12,weight='bold')
  ax.grid(axis='x',alpha=.19);ax.tick_params(length=0,pad=6,colors=ink)
  for s in ax.spines.values():s.set_visible(False)
 fig.text(.045,.105,'Millinats per target at step 2,048. Bars give 95% intervals adjusted within each registered family. Hollow points are inconclusive.',color=ink)
 fig.text(.045,.055,'The same nine paired starts appear in all panels. Each row fixes the training objective in the first pass. All second passes use ordinary targets.',fontsize=9.5,color=ink)
 fig.savefig('domains.png',dpi=160)
if __name__=='__main__':make();display()
