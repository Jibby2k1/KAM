import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,json
e=json.load(open('effects.json'))
def vals(k,m):return np.mean([v['seeds'] for v in e[k][m].values()],axis=0)
fig,(a,b)=plt.subplots(1,2,figsize=(12.5,6.1),gridspec_kw=dict(width_ratios=[1,1.1]))
fig.subplots_adjust(top=.72,bottom=.25,left=.085,right=.967,wspace=.28)
fig.text(.046,.898,'Where does the model learn to rely on its attention rule?',fontsize=19,weight='bold',color='#173346')
fig.text(.046,.816,'Both encodings use the same vocabulary and text. Restricting merges at whitespace changes the first block most.',color='#405867',fontsize=11)
colors=['#08766d','#bb5328'];xx=[0,128,512]
for k,ls,mk in [('S','-','o'),('F','--','s')]:
 for i,m in enumerate(['first','second']):
  y=np.array([vals(k+str(j),m) for j in xx])
  a.plot(xx,y.mean(1),color=colors[i],lw=2.4,ls=ls,marker=mk)
  a.fill_between(xx,y.min(1),y.max(1),color=colors[i],alpha=.11)
a.set_xticks(xx);a.set_xlabel('Training updates',labelpad=8);a.set_ylabel('Millibits per target byte')
a.set_title('Contribution to the training × rule interaction',fontsize=11,pad=12)
for j,k in enumerate(['fineweb','c4','arxiv','pubmed']):
 r=e['SF']['net'][k]
 b.scatter([j]*3,r['seeds'],s=43,facecolor='white',edgecolor='#325b95',lw=1.6,zorder=4)
 b.plot([j-.22,j+.22],[r['mean']]*2,lw=3,color='#173346')
b.set_xticks(range(4),['FineWeb','C4','arXiv','PubMed']);b.set_ylabel('Millibits saved per target byte')
b.set_title('Change in radial advantage with restricted merges',fontsize=11,pad=12)
b.set_ylim(-4.5,15);b.set_xlim(-.55,3.55)
for ax in [a,b]:
 ax.axhline(0,color='#657884',lw=.85,zorder=0);ax.grid(axis='y',alpha=.13);ax.spines[['left','right','top']].set_visible(False);ax.tick_params(length=0,pad=6)
handles=[Line2D([],[],color=c,ls=l,marker=m,label=t,lw=2) for c,l,m,t in [(colors[0],'-',None,'First block'),(colors[1],'-',None,'Second block'),('#526373','-','o','Restricted'),('#526373','--','s','Free')]]
a.legend(handles=handles,ncol=2,loc='upper right',fontsize=8.6,frameon=False)
b.legend(handles=[Line2D([],[],marker='o',mfc='white',color='#325b95',ls='',label='One seed'),Line2D([],[],color='#173346',lw=3,label='Mean')],loc='lower center',bbox_to_anchor=(.5,-.33),ncol=2,frameon=False)
fig.text(.046,.055,'Left   Shading spans three seeds averaged over four sources.     Right   Below zero, restricting merges reduced the advantage at update 512.',fontsize=10,color='#405867')
fig.savefig('blocks.png',dpi=160)
