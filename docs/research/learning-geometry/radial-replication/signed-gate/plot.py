import csv
import matplotlib.pyplot as plt
import numpy as np
def read(f):
 with open(f+'.csv') as fp:return list(csv.DictReader(fp))
rows=read('gradients')
ink='#163044'
fig,ax=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
fig.subplots_adjust(top=.8,left=.10,right=.96,bottom=.18,hspace=.28,wspace=.10)
fig.text(.06,.92,'How much does each head move away from local attention?',weight='bold',fontsize=18,color=ink)
fig.text(.06,.862,'Positive coefficients move toward the alternative. Negative coefficients move away. A value of zero keeps the local output.',fontsize=11,color=ink)
for a,arch,name in zip(ax.flat,['gdot','gradial','sdot','sradial'],['Full alternative · Dot','Full alternative · Radial','Current token · Dot','Current token · Radial']):
 for layer,c in [(1,'#286490'),(2,'#b74d18')]:
  r=[v for v in rows if v['arch']==arch and int(v['layer'])==layer]
  y=np.array([float(v['coefficient']) for v in r]).reshape(24,7,3).transpose(0,2,1).reshape(72,7)
  x=np.arange(7)
  a.plot(x,y.T,c=c,lw=.5,alpha=.10)
  a.plot(x,y.mean(0),marker='o',lw=2,c=c,label='Layer '+str(layer))
 a.set_xticks(x,['0','32','128','512','1,024','1,536','2,048'])
 a.set_title(name,color=ink,loc='left',weight='bold')
 a.axhline(0,c=ink,lw=.8)
 a.spines[:].set_visible(False)
 a.grid(axis='y',color='#dde4e6',lw=.7)
 a.tick_params(colors=ink,length=0,pad=5)
fig.legend(*ax.flat[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.067),frameon=False)
fig.text(.5,.04,'Training updates shown at equal spacing. Each thin line follows one head in one fit. Thick lines average 72 traces.',ha='center',color=ink)
fig.savefig('split.png',dpi=165)
