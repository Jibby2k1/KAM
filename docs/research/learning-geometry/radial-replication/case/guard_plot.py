import matplotlib.pyplot as plt
import numpy as np
x=np.load('mixed.npz')['x'].mean((1,2))
v=np.exp(x[:,1].reshape(4,3))
ink='#152e45'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(11,5.5),gridspec_kw={'width_ratios':[1,1.2]})
fig.subplots_adjust(left=.09,right=.96,top=.71,bottom=.19,wspace=.34)
fig.text(.055,.91,'A one-bit safeguard for unfamiliar capitalization',fontsize=19,weight='bold')
fig.text(.055,.84,'Radial models   /   Perplexity from pooled token loss   /   Lower is better',fontsize=11)
colors=['#446987','#cf6924','#007767']
for j,name in enumerate(['Original','Prefix counts','Mixture']):
 b=axs[0].bar(j,v[3,j],color=colors[j],width=.66)
 axs[0].bar_label(b,fmt='%.0f',padding=3)
 axs[1].bar(np.arange(3)+.25*(j-1),v[:3,j],color=colors[j],width=.24)
axs[0].set_title('PubMed → C4',weight='bold')
axs[0].set_xticks(range(3),['Original','Prefix counts','Mixture'])
axs[0].set_ylim(0,3600)
axs[0].axhline(2046,color=ink,lw=1,ls='--')
axs[0].text(1.35,2120,'Uniform',ha='center')
axs[1].set_title('Other transfers',weight='bold')
axs[1].set_xticks(range(3),['News → arXiv','News → C4','PubMed → arXiv'])
for ax in axs:
 ax.spines[:].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.text(.055,.055,'The mixture can use the original prediction or adapt to the prefix. The guarantee applies to cumulative log loss per article.',fontsize=10)
fig.savefig('guard.png',dpi=175)
