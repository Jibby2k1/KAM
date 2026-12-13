import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
read=lambda name:list(csv.DictReader(open(name+'.csv')))
s=read('summary')
paths=read('paths')
tests=read('tests')
labels=['Reuters','Reviews','XSum','arXiv','C4','Books','Manuals','Reports','BillSum']
ink='#192d43';teal='#007a78';orange='#bb5525';gray='#65798b'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axs=plt.subplots(2,3,figsize=(13,8.5),gridspec_kw={'width_ratios':[1.55,1,1]})
fig.subplots_adjust(left=.09,right=.975,bottom=.15,top=.79,wspace=.26,hspace=.47)
fig.text(.024,.945,'How quickly can the decoder learn whose advice to trust?',fontsize=19,weight='bold')
fig.text(.024,.905,'Left, savings over odds alone in bits per 1,000 bytes. Right, average weight on the centered predictor in each quarter of a sequence.',fontsize=11)
for row,model in enumerate(['dot','radial']):
 ax=axs[row,0]
 rows=[r for r in s if r['model']==model]
 y=np.arange(9)
 ax.axvline(0,color=gray,lw=.9)
 for k,color,d,txt,marker in [('block',gray,-.22,'Reset every 32','s'),('Pgain',teal,0,'Reset every sequence','o'),('Fgain',orange,.22,'Fixed half weight','^')]:
  ax.scatter([float(r[k]) for r in rows],y+d,s=22,color=color,label=txt,marker=marker,zorder=5)
 t=[r for r in tests if r['model']==model and r['contrast']=='PA']
 ax.hlines(y,[float(r['lo']) for r in t],[float(r['hi']) for r in t],lw=1.4,color=teal)
 ax.set_yticks(y,labels);ax.set_ylim(8.6,-.65);ax.set_title(model.capitalize()+'   /   prediction savings',loc='left',weight='bold')
 ax.grid(axis='y',color='#edf1f4');ax.tick_params(length=0,pad=5)
 for j,subset in enumerate(['present','absent']):
  ax=axs[row,j+1]
  ax.set_title(['Rare token observed','No rare token'][j],loc='left',weight='bold')
  ax.axhline(.5,lw=.9,color=gray,ls='--')
  for i,r in enumerate(rows):
   match=[p for p in paths if p['model']==model and p['source']==r['source'] and p['subset']==subset]
   if not match or int(match[0]['n'])<2:continue
   vals=[float(match[0]['Q'+str(q)]) for q in range(1,5)]
   ax.plot(range(1,5),vals,color=[orange,'#8053a7',teal,'#3557ae'][i] if i<4 else '#8295a6',lw=2 if i<4 else 1,alpha=1 if i<4 else .55,marker='o',ms=3,zorder=10-i,label=labels[i])
  ax.set_xticks(range(1,5),['Q1','Q2','Q3','Q4']);ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1]);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.tick_params(length=0)
  ax.grid(axis='y',color='#edf1f4')
axs[0,0].legend(loc='lower left',bbox_to_anchor=(-.22,1.15),ncol=3,frameon=False,columnspacing=.6,handletextpad=.3,fontsize=9)
handles=[Line2D([],[],color=c,label=t,lw=2) for c,t in zip([orange,'#8053a7',teal,'#3557ae','#8295a6'],labels[:4]+['Other sources'])]
axs[0,1].legend(handles=handles,loc='lower left',bbox_to_anchor=(-.15,1.15),ncol=5,frameon=False,columnspacing=1,handletextpad=.4,fontsize=9)
lo=min(a.get_xlim()[0] for a in axs[:,0]);hi=max(a.get_xlim()[1] for a in axs[:,0])
for a in axs[:,0]:a.set_xlim(lo,hi)
fig.text(.024,.065,'Intervals cover the sequence-reset comparison with odds alone, adjusted across 72 tests. The 32-sequence calculation is exploratory.',fontsize=10)
fig.text(.024,.035,'Right panels group sequences by the outcome afterward. The online predictor only sees past tokens. Groups with fewer than two sequences are omitted.',fontsize=10)
plt.savefig('posterior.png',dpi=180)
plt.savefig('/private/tmp/posterior-preview.png',dpi=80)
