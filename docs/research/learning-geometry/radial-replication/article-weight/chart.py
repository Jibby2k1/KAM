import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
rows=list(csv.DictReader(open('paths.csv')))
ink='#15334a';green='#007969';red='#b64c24';bg='#fcfbf7'
fig,ax=plt.subplots(2,5,figsize=(14,6.4),sharex=True,sharey='row')
fig.subplots_adjust(left=.08,right=.98,top=.74,bottom=.16,wspace=.12,hspace=.2)
fig.set_facecolor(bg)
fig.text(.035,.903,'Learning how much to trust the decoder',color=ink,size=21,weight='bold')
fig.text(.035,.829,'Each article starts at 50%. The next weight uses only earlier tokens. Curves average nine fits and all articles in each source.',color=ink,size=12)
for col,(s,name) in enumerate(zip(['wire','reviews','xsum','arxiv','c4'],['Reuters','Reviews','XSum','arXiv','C4'])):
 ax[0,col].set_title(name,color=ink,pad=9)
 for i,k in enumerate(['share','saving_to_date']):
  a=ax[i,col]
  a.set_facecolor(bg);a.spines[:].set_visible(False);a.tick_params(length=0,pad=5,colors=ink)
  a.axhline(50 if i==0 else 0,color=ink,alpha=.55,lw=.9)
  a.grid(axis='y',alpha=.14);a.set_xticks([1,75,150])
  for m,c in [('dot',green),('radial',red)]:
   for arm,style in [('L','-'),('F','--')]:
    y=[float(r[k])*(100 if i==0 else 1) for r in rows if r['model']==m and r['arm']==arm and r['source']==s]
    assert len(y)==150
    a.plot(range(1,151),y,style,lw=1.8,color=c,label=m+(' full' if arm=='L' else ' local'))
ax[0,0].set_ylabel('Decoder share (%)',color=ink)
ax[1,0].set_ylabel('Nats saved vs. 50/50\nper article so far',color=ink)
fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=4,loc='lower left',bbox_to_anchor=(.04,.01),frameon=False)
fig.text(.65,.049,'Target position within each article  →',color=ink,size=11)
fig.savefig('posterior.png',dpi=145)
