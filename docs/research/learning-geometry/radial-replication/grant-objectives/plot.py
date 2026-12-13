import csv,numpy as np,matplotlib.pyplot as plt
rows=list(csv.DictReader(open('scores.csv')))
tests=list(csv.DictReader(open('tests.csv')))
fig,axes=plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(left=.08,right=.965,bottom=.24,top=.73,wspace=.2)
ink='#15374a'
fig.text(.06,.91,'Does the advantage transfer to grant objectives?',color=ink,fontsize=20,weight='bold')
fig.text(.06,.84,'Dot minus radial  ·  Positive values favor radial  ·  Final bars show adjusted 95% intervals',fontsize=12,color=ink)
for a,metric,title in zip(axes,['cal','logrank'],['Loss saved, millinats per token','Reduction in mean log rank × 1,000']):
 a.set_title(title,loc='left',color=ink,weight='bold')
 a.axhline(0,color=ink,lw=1)
 for arm,label,c,m,shift in [('L','Ordinary training','#007466','o',-.055),('C','Early count guidance','#944316','s',.055)]:
  def get(arch):return np.array([float(r[metric]) for r in rows if r['arm']==arch+'-'+arm])
  v=1000*(get('dot')-get('radial'))
  r=next(r for r in tests if r['first']=='radial-'+arm and r['second']=='dot-'+arm and r['metric']==metric)
  a.plot(np.arange(7)+shift,v,color=c,marker=m,lw=2,label=label)
  a.vlines(6+shift,-1000*float(r['hi']),-1000*float(r['lo']),color=c,lw=2)
 a.set_xticks(range(7),[0,32,128,512,1024,1536,2048])
 a.grid(axis='y',alpha=.15)
 a.spines[:].set_visible(False)
 a.tick_params(colors=ink,length=0,pad=6)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.085),ncol=2,frameon=False,fontsize=11)
fig.text(.5,.04,'Training updates (uneven spacing)   ·   Nine paired starts   ·   1,024 objectives   ·   247 funding calls',ha='center',color=ink)
fig.savefig('split.png',dpi=160)
