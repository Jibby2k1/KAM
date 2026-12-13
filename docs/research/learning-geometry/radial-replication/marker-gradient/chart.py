import csv,numpy as np
from matplotlib import pyplot as plt
def read(p):return list(csv.DictReader(open(p+'.csv')))
train=read('training');tests=read('tests');scores=read('scores')
fig,axs=plt.subplots(2,2,figsize=(12,7.6))
fig.subplots_adjust(left=.10,right=.975,bottom=.11,top=.80,hspace=.46,wspace=.29)
fig.text(.05,.93,'When does supervision change the decoder?',fontsize=20,weight='bold',color='#152b45')
fig.text(.05,.875,'All models receive the exact marker. Only the extra training gradient into the first block changes.',fontsize=12)
for c,m in enumerate(['dot','radial']):
 ax=axs[0,c]
 ax.set_title(m.title()+' attention',weight='bold')
 for a,label,color,ls in zip('LHETO',['None','Always','Early','Late','Rotated'],['#126b66','#b23626','#d8930d','#3c69b3','#715597'],['-','-','--','--',':']):
  v=np.array([float(r['length']) for r in train if r['arm']==a and r['model']==m]).reshape(9,64)
  print(m,a,'last 32 length',round(v[:,-1].mean(),3),'zero cost',[(r['source'],round(1000*(float(r['zero'])-float(r['nll'])),2)) for r in scores if r['arm']==a and r['model']==m and r['step']=='2048'])
  ax.plot(np.arange(32,2049,32),v.mean(0),ls,color=color,lw=2.4,label=label)
 ax.set_xscale('log',base=2);ax.set_xticks([32,128,256,512,1024,2048],['32','128','256','512','1024','2048'])
 ax.axvline(256,ls=':',lw=.9,c='#182238')
 ax.set_xlabel('Training updates');ax.set_ylim(bottom=0)
 if c==0:ax.set_ylabel('Added vector length')
 ax=axs[1,c]
 ax.axvline(0,lw=1,c='#888')
 for j,s in enumerate(['XSum','arXiv']):
  for i,k in enumerate(['E-L','H-T','T-L','H-E','H-O','H-L','O-L','interaction']):
   r,=[r for r in tests if (r['model'],r['source'],r['contrast'])==(m,s,k)]
   x,l,h=[float(r[key])*1000 for key in ('cost','lo','hi')]
   ax.errorbar(x,7-i+.12-.24*j,xerr=[[x-l],[h-x]],fmt='os'[j],color=['#14716a','#a9441d'][j],ms=4,lw=1.4,label=s if not i else None)
 ax.set_yticks(range(7,-1,-1),['E − L','H − T','T − L','H − E','H − O','H − L','O − L','Interaction'])
 ax.set_xlabel('Extra loss in millinats per target')
 ax.legend(loc='lower right',bbox_to_anchor=(1,1),ncol=2,frameon=False)
for ax in axs.flat:ax.spines[['top','right']].set_visible(False)
b=max(abs(float(r[k])) for r in tests for k in ['lo','hi'])*1080
for ax in axs[1]:ax.set_xlim(-b,b)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.874),ncol=5,frameon=False)
fig.text(.04,.018,'L none    H always    E early    T late    O rotated     •     Nine paired starts. Bars show adjusted 95% intervals. Positive means the first schedule cost more.',fontsize=9)
fig.savefig('timing.png',dpi=155)
