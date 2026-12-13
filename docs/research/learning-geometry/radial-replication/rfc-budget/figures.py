import csv,json
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
ink='#142f44'
blue,red='#1b679b','#b5511a'
def read(file):
 return list(csv.DictReader(open(file+'.csv')))
def frame(title,sub,foot,share=False):
 fig,ax=plt.subplots(1,2,figsize=(12.8,5.9),sharex=share)
 fig.subplots_adjust(left=.145,right=.975,top=.72,bottom=.23,wspace=.20)
 fig.text(.035,.90,title,color=ink,weight='bold',size=19)
 fig.text(.035,.815,sub,color=ink,size=11)
 fig.text(.035,.05,foot,color=ink,size=10)
 for a in ax:
  a.spines[:].set_visible(False);a.tick_params(length=0,pad=8,labelcolor=ink)
 return fig,ax
def group(ax,index):
 ax.set_yticks([3,2,1,0],['Local · Dot','Local · Radial','Full · Dot','Full · Radial'] if index==0 else [])
 ax.axhline(1.5,c='#dce1e4',lw=1)
 ax.set_ylim(-.55,3.56)
def idx(r):return 3-2*int(r['context']=='full')-int(r['arch']=='radial')
tests={r['contrast']:r for r in read('tests') if r['metric']=='cal'}
fig,axes=frame('Does the advantage persist after two more passes?','Signed training, clamped inference   /   Millinats saved per target   /   Adjusted paired intervals','Positive favors signed training. Both loss and log rank must pass. The two checkpoints use the same training trajectories.',True)
for col,(a,ctrl) in enumerate(zip(axes,['clamp','plain'])):
 group(a,col)
 a.set_title(['Over always clamped','Over plain attention'][col],color=ink,weight='bold',pad=12)
 a.axvline(0,c=ink,ls='--',lw=1)
 for i,label in enumerate(['local-dot','local-radial','full-dot','full-radial']):
  for b,c,sign in [(2,blue,1),(4,red,-1)]:
   row=tests[f'{label}-{b}-{ctrl}']
   x,l,h=[1000*float(row[z]) for z in ['estimate','lo','hi']]
   y=3-i+sign*.155
   a.hlines(y,l,h,color=c,lw=2);a.plot(x,y,'o' if b==2 else 'D',c=c,label=f'{b} passes' if i==0 else None)
   a.text(x,y+sign*.19,f'{x:+.2f}',color=c,ha='center',va='center',size=9,weight='bold')
axes[0].legend(loc='upper left',bbox_to_anchor=(-.03,-.105),ncol=2,frameon=False)
fig.savefig('budget.png',dpi=175)
scores=read('scores')
count=json.load(open('counts/scores.json'))
fig,axes=frame('Which models assign more probability to the observed tokens?','Perplexity   /   Lower is better   /   Same 153,600 targets for every point','The count model observes each distinct training window once. The neural models repeat the same examples. Each fits temperature on development data.',True)
for col,(a,b) in enumerate(zip(axes,['2','4'])):
 group(a,col);a.set_title(b+' training passes',weight='bold',color=ink,pad=12)
 a.axvline(count['ppl'],ls='--',c='#66558e',label='Two-token counts')
 for r in scores:
  if r['budget']!=b:continue
  j=['plain','CC-C','SS-C'].index(r['variant'])
  a.scatter(float(r['ppl']),idx(r)+(.22-j*.22),color=['#76848c',blue,red][j],marker=['s','o','D'][j],s=52,label=['Plain','Always clamped','Signed training'][j] if idx(r)==3 else None)
 a.margins(x=.1)
axes[0].legend(loc='upper left',bbox_to_anchor=(-.04,-.12),ncol=4,frameon=False)
fig.savefig('absolute.png',dpi=175)
rows=read('shift')
fig,axes=frame('A favorable score change can still cost probability','Clamp a frozen signed model   /   Fraction of targets   /   Fixed original temperature','A certificate guarantees a gain given the realized logits. Small edits within numerical tolerance are excluded. Panels use different horizontal scales.')
for col,a in enumerate(axes):
 group(a,col);a.xaxis.set_major_formatter(PercentFormatter(1))
 a.set_title(['Positive centered shift, worse loss','Certified gains among all targets'][col],color=ink,weight='bold',pad=12)
 for r in rows:
  b=int(r['passes'])
  x=float(r['offset_by_KL' if col==0 else 'either_certificate'])
  y=idx(r)+(.175 if b==2 else -.175)
  a.barh(y,x,.25,color=blue if b==2 else red,label=f'{b} passes' if idx(r)==3 else None)
  a.annotate(f'{x:.2%}',(x,y),xytext=(5,0),textcoords='offset points',va='center',color=ink,size=9)
 a.margins(x=.26)
axes[0].legend(loc='upper left',bbox_to_anchor=(-.03,-.12),ncol=2,frameon=False)
fig.savefig('certificates.png',dpi=175)
