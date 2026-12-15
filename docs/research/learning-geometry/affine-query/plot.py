import matplotlib.pyplot as plt,csv,numpy as np
rows=list(csv.DictReader(open('gates.csv')))
fig,axes=plt.subplots(2,2,figsize=(11,7.6),sharex=True,sharey=True)
fig.subplots_adjust(top=.77,left=.19,right=.97,wspace=.1,hspace=.30,bottom=.16)
for ax,panel,title in zip(axes.ravel(),['wire','bill','abstract','kube'],['Reuters','BillSum','Europe PMC','Kubernetes']):
 ax.axvline(0,color='#64748b',lw=1.1)
 for i,arm in enumerate(['ON','OC','PN','PC']):
  for d,key,c in zip([.22,0,-.22],['full-head','full-second','full-plane'],['#00766c','#6655ab','#bb4920']):
   r,=[r for r in rows if (r['arm'],r['panel'],r['test'])==(arm,panel,key)]
   y=3-i+d
   ax.plot([float(r[k])*1000 for k in ['low','high']],[y,y],c=c,lw=1.5)
   ax.scatter(float(r['gain'])*1000,y,s=33,edgecolor=c,facecolor=c if int(r['sign']) else 'white',zorder=4)
 ax.spines[:].set_visible(False)
 ax.set(ylim=(-.5,3.5),yticks=range(4),yticklabels=['Diagonal · centered','Diagonal · original','Random · centered','Random · original'])
 ax.tick_params(length=0,pad=5)
 ax.set_title(title,loc='left',fontsize=13,weight='bold')
fig.text(.04,.92,'Do the bends help beyond a fitted affine query?',fontsize=18,color='#182f48',weight='bold')
for pos,label,c in zip([.04,.34,.65],['Head fit · sample A','Head fit · sample B','Coordinate pairs · A'],['#00766c','#6655ab','#bb4920']):
 fig.text(pos,.854,'●  '+label,color=c,fontsize=12)
fig.text(.04,.065,'Millinats saved per token by keeping the learned curve      ← affine better       curve better →',size=12)
fig.text(.04,.021,'Open circles indicate unresolved effects. Intervals adjust for 64 comparisons across 16 starts.',size=10.5)
fig.savefig('fits.png',dpi=170)
