import csv,matplotlib.pyplot as plt
r=list(csv.DictReader(open('metrics.csv')))
ink='#19354d';bg='#fbfaf6'
fig,axes=plt.subplots(1,2,figsize=(12,5.8),dpi=155)
fig.patch.set_facecolor(bg)
labels=[('Baseline','#53657f'),('Input marker','#c16427'),('Training only','#087967')]
for k,ax in enumerate(axes):
 ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7,labelcolor=ink);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
 ax.set_yticks(range(4),['Dot · XSum','Dot · arXiv','Radial · XSum','Radial · arXiv'] if not k else ['']*4)
 ax.set_ylim(3.6,-.6)
 ax.set_title(['Minimum coverage over nine starts','Erasure cost beyond controls'][k],loc='left',weight='bold',color=ink)
 if k==0:ax.set_xlim(0,100);ax.axvline(50,ls='--',color=ink,alpha=.55)
 else:ax.axvline(0,color=ink,alpha=.5)
 ax.set_xlabel(['Percent of 128 targets per start','Millinats per target'][k])
 for item in r:
  if item['rule']!='primary':continue
  i=2*int(item['model']=='radial')+int(item['source']=='arXiv')
  j='BFT'.index(item['arm']);color=labels[j][1];y=i+(j-1)*.23
  if k==0:ax.barh(y,100*int(item['min_n'])/128,height=.16,color=color)
  else:
   ax.plot([float(item['lo']),float(item['hi'])],[y,y],c=color,lw=1.4)
   ax.scatter(float(item['effect']),y,edgecolor=color,facecolor=color if int(item['min_n'])>=64 else bg,s=42,zorder=3)
for j,(lab,c) in enumerate(labels):fig.text(.15+.25*j,.05,'●  '+lab,color=c,weight='bold',fontsize=11)
fig.text(.06,.92,'Does removing the coordinate hurt more than a matched edit?',fontsize=17,weight='bold',color=ink)
fig.text(.06,.855,'Final checkpoint  /  open dots fall below 50% coverage in at least one start  /  paired 95% intervals',fontsize=11,color=ink)
fig.subplots_adjust(left=.155,right=.96,top=.75,bottom=.23,wspace=.21)
fig.savefig('matched.png')
