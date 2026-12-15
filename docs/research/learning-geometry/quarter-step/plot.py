import matplotlib.pyplot as plt,csv
rows=list(csv.DictReader(open('scores.csv')))
fig,axes=plt.subplots(1,3,figsize=(11,4.6),sharey=True)
fig.subplots_adjust(left=.22,right=.98,top=.68,bottom=.25,wspace=.17)
for ax,n,label in zip(axes,['full','radial','add_v'],['Full update','Radius alone','Quarter-turn effect']):
 for i,r in enumerate(r for r in rows if r['contrast']==n):
  c=['#116669','#b43d17'][i%2]
  ax.plot([float(r[k]) for k in ('low','high')],[3-i]*2,c=c,lw=2)
  ax.scatter(float(r['micro']),3-i,c=c,s=65)
 ax.set(ylim=(-.6,3.6),yticks=range(4),yticklabels=['Diagonal · centered','Diagonal · original','Random · centered','Random · original'],xlim=(0,4.4),xticks=range(5))
 ax.spines[:].set_visible(False)
 ax.grid(axis='x',color='#e4e9ef')
 ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=7,labelsize=11)
 ax.set_title(label,fontsize=13,weight='bold',loc='left')
fig.text(.04,.89,'Centering strengthens the directional effect but shrinks the total gain',size=16,weight='bold',color='#172f47')
fig.text(.04,.80,'Millionths of a nat saved per token on the next batch after one update   •   CPU replication',size=12)
fig.text(.04,.075,'Right panel removes only the part that flips sign after a 90° turn. Intervals adjust for 20 tests over 16 starts.',size=11)
fig.savefig('quarter.png',dpi=170)
