import csv,sys,math
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
def read(k):
 with open(k+'.csv') as f:return list(csv.DictReader(f))
def panel(rows,m,s,a,step):
 r,=[v for v in rows if v['model']==m and v.get('panel',v.get('source'))==s and v['arm']==a and v['step']==str(step)]
 return r
def draw(phase):
 fig,axes=plt.subplots(1,2,figsize=(12,5.4),dpi=155)
 colors={'B':'#557190','F':'#b45127','T':'#007a70'}
 names={'B':'Baseline','F':'Input marker','T':'Training only'}
 bg='#faf9f5'; ink='#162f43'
 fig.patch.set_facecolor(bg)
 fig.text(.045,.925,'Reading the marker and predicting the next token',fontsize=19,fontweight='bold',color=ink)
 count='Three' if phase=='pilot' else 'Nine'
 fig.text(.045,.856,count+' paired starts   /   after 9.83 million training targets   /   dots are individual starts, diamonds are means',fontsize=11,color=ink)
 models=['dot','radial'];sources=['XSum','arXiv']
 for j,ax in enumerate(axes):
  ax.set_facecolor(bg);ax.set_axisbelow(True);ax.grid(axis='x',color='#dce2e3',lw=.8)
  ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,labelcolor=ink)
  ax.set_title(['Empirical marker information lower bound','Next-token loss saved vs baseline'][j],loc='left',weight='bold',color=ink,fontsize=12,pad=10)
  ax.set_xlabel(['Bits per marker  ·  larger is better','Millinats per token  ·  larger is better'][j],color=ink)
  ax.set_yticks(range(3,-1,-1),['Dot · XSum','Dot · arXiv','Radial · XSum','Radial · arXiv'])
  ax.set_ylim(-.65,3.65)
  if j:ax.axvline(0,color='#91a3b0',lw=1.3)
  for i,(m,s) in enumerate((m,s) for m in models for s in sources):
   for a in ('BFT' if j==0 else 'FT'):
    rows=read(phase+'-points')
    x=np.array([float(v['bits' if j==0 else 'saving']) for v in rows if v['model']==m and v['source']==s and v['arm']==a])
    y=3-i+(.225*(1-'BFT'.index(a)) if j==0 else .14*(1-2*'FT'.index(a)))
    ax.scatter(x,np.full(len(x),y),s=17,c=colors[a],alpha=.4,edgecolor='none')
    ax.scatter(x.mean(),y,s=62,marker='D',c=colors[a],edgecolor='white',linewidth=.7)
 fig.subplots_adjust(left=.135,right=.975,bottom=.25,top=.735,wspace=.48)
 for x,k in zip([.14,.39,.66],'BFT'):fig.text(x,.065,'◆  '+names[k],color=colors[k],weight='bold',fontsize=11)
 fig.savefig('learning.png')
def training(phase):
 r=read(phase+'-trajectory')
 fig,axes=plt.subplots(2,2,figsize=(11.6,6.7),dpi=150)
 ink='#142e48';bg='#faf9f6'
 fig.patch.set_facecolor(bg)
 fig.text(.07,.93,'What changes during two passes through the training data?',fontsize=17,color=ink,weight='bold')
 for j,m in enumerate(['dot','radial']):
  for i,k in enumerate(['assigned_accuracy','cosine']):
   ax=axes[i,j];ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
   ax.axvline(1024,color='#a7abb3',ls='--',lw=1)
   if not i:ax.set_title(m.title()+' decoder',fontsize=12,fontweight='bold',loc='left',color=ink)
   if not j:ax.set_ylabel(['Binary accuracy (%)','Gradient cosine'][i])
   if i:ax.set_xlabel('Training update');ax.axhline(0,color='#8494a5',lw=1)
   for arm,color,label in zip('TRE',['#007a70','#b45127','#7761af'],['Timing','Shuffled','Token priority']):
    part=[v for v in r if v['arm']==arm and v['model']==m]
    ax.plot([float(v['step']) for v in part],[float(v[k])*(100 if i==0 else 1) for v in part],lw=2,c=color,label=label)
   ax.set_xticks([0,512,1024,1536,2048]);ax.tick_params(length=0,pad=4)
 fig.subplots_adjust(left=.105,right=.975,top=.809,bottom=.155,wspace=.22,hspace=.28)
 fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,ncol=3,loc='lower center')
 fig.savefig('trajectory.png')
if __name__=='__main__':draw(sys.argv[1]);training(sys.argv[1])
