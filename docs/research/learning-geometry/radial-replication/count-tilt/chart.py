import numpy as np,csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(name):return list(csv.DictReader(open(name+'.csv')))
v={(r['model'],r['source'],r['arm']):float(r['ppl']) for r in read('scores')}
fig,ax=plt.subplots(1,2,figsize=(13,5.8),gridspec_kw={'width_ratios':[1.1,1]})
ink='#173349';teal='#007869';orange='#bd4c22';grey='#607689';bg='#fcfbf6'
fig.set_facecolor(bg)
for a in ax:
 a.set_facecolor(bg);a.spines[:].set_visible(False);a.tick_params(colors=ink,length=0,pad=8)
 a.grid(axis='x',alpha=.18);a.set_axisbelow(True)
fig.subplots_adjust(left=.14,right=.97,bottom=.2,top=.76,wspace=.34)
fig.text(.035,.91,'Two ways to combine memory and a decoder',fontsize=21,color=ink,weight='bold')
fig.text(.035,.845,'Nine starts per architecture    /    230,400 next tokens per source    /    Previously evaluated articles',color=grey,fontsize=12)
arms=['R','Z','Half','Static','Gate','Fstatic','Alt']
for j,(s,c) in enumerate(zip(['XSum','arXiv','C4'],[teal,orange,grey])):
 for m,mk in [('dot','o'),('radial','^')]:
  x=[v[m,s,a] for a in arms]
  ax[0].scatter(x,np.arange(7)+(j-1)*.21,s=45,marker=mk,facecolors=c if mk=='o' else bg,edgecolors=c,lw=1.4,label=s if mk=='o' else None)
ax[0].set_yticks(range(7),['Residual','Zero start','Half each','Static blend','Learned gate','Local blend','Extra smoothing'])
ax[0].invert_yaxis();ax[0].set_xlabel('Perplexity   ·   lower is better',color=ink,labelpad=12)
ax[0].legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
for m,ls in [('dot','-'),('radial','--')]:
 r=[r for r in read('curves') if r['model']==m and r['arm']=='R']
 for k,c,label in [('lift',teal,'Target lift'),('cost',orange,'KL cost'),('saving',ink,'Net saving')]:
  ax[1].plot([int(z['step']) for z in r],[float(z[k]) for z in r],ls,marker='o',ms=4,lw=2,color=c,label=label if m=='dot' else None)
ax[1].legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False,columnspacing=1.1)
ax[1].axhline(0,color=grey,lw=.7)
ax[1].set_ylabel('Nats per token',color=ink);ax[1].set_xlabel('Residual training updates',labelpad=12,color=ink)
fig.text(.035,.04,'Left    ● dot    △ radial                 Right    Solid dot, dashed radial. Same 32 development news articles at each step.',color=grey,fontsize=11)
fig.savefig('tilt.png',dpi=160)
