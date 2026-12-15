import matplotlib.pyplot as plt,csv
rows=list(csv.DictReader(open('gates.csv')))
fig,axes=plt.subplots(1,2,figsize=(11,5.1),sharey=True)
fig.subplots_adjust(left=.17,right=.98,top=.725,bottom=.21,wspace=.12)
for ax,arm,label in zip(axes,['ON','OC'],['Original training','Centered training']):
 ax.axvline(0,color='#8796a6')
 for i,p in enumerate(['abstract','kube','wire','bill']):
  for test,c,dy in [('shift','#b43d17',.13),('variation','#116669',-.13)]:
   r,=[r for r in rows if r['panel']==p and r['arm']==arm and r['test']==test]
   y=3-i+dy
   ax.plot([1000*float(r[x]) for x in ('low','high')],[y]*2,c=c,lw=2)
   ax.scatter(1000*float(r['gain']),y,facecolors=c if int(r['sign']) else 'white',edgecolor=c,s=55,zorder=5)
 ax.set(ylim=(-.5,3.5),yticks=range(4),yticklabels=['BillSum','Reuters','Kubernetes','Europe PMC'],xlim=(-7,7.5),xticks=range(-6,7,2))
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=7,labelsize=11)
 ax.set_title(label,loc='left',weight='bold',size=13)
fig.text(.035,.91,'What changes when every query gets the same correction?',size=17,weight='bold',color='#172f47')
fig.text(.035,.825,'●  Add the training mean',color='#b43d17',size=12)
fig.text(.32,.825,'●  Restore input dependence',color='#116669',size=12)
fig.text(.65,.825,'Millinats saved per token',size=12)
fig.text(.035,.06,'Random perpendicular projections   •   16 starts   •   Open circles indicate unresolved effects after 64 comparisons.',size=10.5)
fig.savefig('anchor.png',dpi=170)
