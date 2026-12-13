import csv,numpy as np,matplotlib.pyplot as plt
rows=list(csv.DictReader(open('scores.csv')))
fig,axes=plt.subplots(1,2,figsize=(12,5.6),sharey=True)
fig.subplots_adjust(left=.085,right=.97,bottom=.25,top=.73,wspace=.11)
ink='#15374a'
fig.text(.06,.91,'What changes when we hold the token list fixed?',color=ink,fontsize=20,weight='bold')
fig.text(.06,.84,'Outside cost saved by radial attention  ·  Millinats per token  ·  Positive values favor radial',fontsize=12,color=ink)
for a,arm,title in zip(axes,'LC',['Ordinary training','Early count guidance']):
 a.set_title(title,loc='left',color=ink,weight='bold')
 a.axhline(0,color=ink,lw=1)
 for k,label,c,m in zip(['dot_outside','radial_outside','moving_outside','outside'],['Dot list','Radial list','Moving list','Fixed lists, averaged'],['#6688bf','#ad72a9','#ae461f','#007466'],'^vsD'):
  v=[1000*float(row[k]) for row in rows if row['arm']==arm and row['city']=='Equal city']
  a.plot(v,color=c,marker=m,lw=1.4 if k.endswith('_outside') and k!='moving_outside' else 2.6,label=label)
 a.set_xticks(range(7),[0,32,128,512,1024,1536,2048])
 a.grid(axis='y',alpha=.15)
 a.spines[:].set_visible(False)
 a.tick_params(colors=ink,length=0,pad=6)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.085),ncol=4,frameon=False,fontsize=11)
fig.text(.5,.04,'Training updates (uneven spacing)   ·   Nine paired starts   ·   533 MeetingBank meetings   ·   Equal city weights',ha='center',color=ink)
fig.savefig('split.png',dpi=160)
