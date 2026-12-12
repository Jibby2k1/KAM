import numpy as np
import matplotlib.pyplot as plt
r=np.load('case.npz')
m=r['x'].mean((1,2))
ink='#172f45'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,5.7))
fig.subplots_adjust(left=.09,right=.96,top=.73,bottom=.23,wspace=.27)
fig.text(.05,.91,'What happens when capital letters are missing from training?',fontsize=17,weight='bold')
fig.text(.05,.84,'C4 web pages   /   Capital-bearing tokens make up 11.03% of targets   /   Averages over nine starts and two orders',fontsize=11)
d=m[:,:,1,:,0]*307200/r['n'][1]
for j,(name,c) in enumerate(zip(['News','PubMed'],['#00796b','#8358a0'])):
 x=np.arange(2)+(j-.5)*.32
 v=d[j,1]
 b=ax.bar(x,v,width=.3,color=c,label=name)
 ax.bar_label(b,fmt='%.2f',padding=3)
ax.set_title('Radial loss per token in each group',weight='bold',fontsize=11)
ax.set_ylabel('Nats per token')
ax.set_xticks([0,1],['No ASCII capitals','Contains a capital'])
ax.legend(frameon=False,ncol=2,loc='upper left')
ax.set_ylim(0,d.max()*1.27)
for j,(name,c) in enumerate(zip(['Dot','Radial'],['#527797','#da702e'])):
 x=np.arange(3)+(j-.5)*.36
 v=np.exp(m[1,j,1].sum(0)[[0,3,4]])
 b=bx.bar(x,v,width=.34,color=c,label=name)
 bx.bar_label(b,fmt='%.0f',padding=3,fontsize=9)
bx.set_title('PubMed models on C4',weight='bold',fontsize=11)
bx.set_ylabel('Perplexity')
bx.axhline(2046,color=ink,lw=1,ls='--')
bx.set_xticks(range(3),['Original','Group mass','Mass + token\nfrequencies'])
bx.legend(frameon=False,ncol=2,loc='upper right')
bx.set_ylim(0,bx.get_ylim()[1]*1.18)
for a in [ax,bx]:
 a.spines[:].set_visible(False)
 a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
fig.text(.05,.055,'The dashed line is uniform prediction. Both adjustments use additional news counts. Neither changes the input text.',fontsize=10)
fig.savefig('case.png',dpi=175)
