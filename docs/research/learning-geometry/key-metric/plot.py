import matplotlib.pyplot as plt,csv,numpy as np
x=list(csv.DictReader(open('summary.csv')))
fig,axes=plt.subplots(1,2,figsize=(11,5))
fig.subplots_adjust(top=.70,left=.18,right=.97,wspace=.18,bottom=.22)
for ax,key,title in zip(axes,['squared_norm','kl'],['Squared query movement','Change in attention (KL)']):
 for i,arm in enumerate(['ON','OC','PN','PC']):
  vals={r['edit']:float(r[key]) for r in x if r['arm']==arm}
  for j,(e,c) in enumerate(zip(['radial','u','v'],['#b54722','#5d6297','#09756f'])):
   ax.barh(3-i+.22-.22*j,vals[e]/vals['full'],height=.18,color=c)
 ax.set(ylim=(-.5,3.5),yticks=range(4),yticklabels=['Diagonal · centered','Diagonal · original','Random · centered','Random · original'])
 ax.axvline(1,ls=':',color='#334155')
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6)
 ax.set_title(title,loc='left',weight='bold',fontsize=13)
axes[1].tick_params(labelleft=False)
lim=max(a.get_xlim()[1] for a in axes)
for a in axes:a.set_xlim(0,max(1.1,lim))
fig.text(.04,.90,'Where does the first learned update move attention?',fontsize=18,weight='bold',color='#152f45')
for pos,label,c in zip([.04,.29,.59],['Radius','Survives a 90° turn','Changes sign after a 90° turn'],['#b54722','#5d6297','#09756f']):
 fig.text(pos,.80,'■  '+label,color=c,fontsize=12)
fig.text(.04,.045,'Each bar removes one component. 1 = removing the entire update. Effects can overlap. Average across 16 starts.',size=10.5)
fig.savefig('routing.png',dpi=170)
