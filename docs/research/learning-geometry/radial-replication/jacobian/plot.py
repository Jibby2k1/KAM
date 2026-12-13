import csv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
def read(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
ink='#163247'
scores=read('scores')
geometry=read('geometry')
panels=[]
for a in ('dot','radial'):
 for mode in 'SC':
  m=np.array([float(r['cal']) for r in scores if r['arch']==a and r['inference']==mode]).reshape(2,2)
  panels.append((m-m[0,0])*1000)
limit=max(np.abs(panels).max(),.01)
fig,axes=plt.subplots(2,2,figsize=(10.4,7.6))
fig.subplots_adjust(left=.14,right=.94,bottom=.15,top=.775,wspace=.38,hspace=.42)
fig.text(.045,.919,'Which part of training changes prediction?',weight='bold',fontsize=20,color=ink)
fig.text(.045,.856,'Extra loss in millinats per token relative to fully signed training under the same inference rule.',color=ink,fontsize=11)
cmap=LinearSegmentedColormap.from_list('delta',['#06796a','#f5f4ed','#ad411a'])
for a,m,title in zip(axes.flat,panels,['Dot · Signed inference','Dot · Clamped inference','Radial · Signed inference','Radial · Clamped inference']):
 a.imshow(m,aspect='auto',cmap=cmap,vmin=-limit,vmax=limit)
 for (i,j),x in np.ndenumerate(m):
  a.text(j,i,f'{x:+.2f}' if i+j else '0.00',ha='center',va='center',color='white' if abs(x)>.63*limit else ink,weight='bold',size=16)
 a.set_yticks([0,1],['Signed','Clamped'])
 a.set_xticks([0,1],['Signed','Clamped'])
 a.set_ylabel('Forward',color=ink)
 a.set_title(title,color=ink,loc='left',weight='bold')
 a.tick_params(length=0,pad=5,colors=ink)
 a.spines[:].set_visible(False)
fig.text(.54,.078,'Backward rule during training',ha='center',color=ink,weight='bold')
fig.text(.54,.03,'Green means lower loss. Orange means higher loss. Each cell averages 24 fits.',ha='center',color=ink)
fig.savefig('split.png',dpi=170)
fig,ax=plt.subplots(1,2,figsize=(12,5.6),sharey=True)
fig.subplots_adjust(left=.08,right=.96,top=.73,bottom=.26,wspace=.10)
fig.text(.05,.898,'How far do the learned representations move apart?',fontsize=18,color=ink,weight='bold')
fig.text(.05,.815,'Distance from signed training on a fixed development probe  ·  Higher values mean less similar geometry',color=ink,fontsize=11)
for l,a in enumerate(ax,1):
 for r,c,label in [('SC','#235d91','Change backward'),('CS','#aa4b19','Change forward'),('CC','#087363','Change both')]:
  steps=[0,32,128,512,1024,1536,2048]
  y=[1-np.mean([float(row['cka_ss']) for row in geometry if int(row['layer'])==l and row['rule']==r and int(row['step'])==j]) for j in steps]
  a.plot(range(7),y,color=c,marker='o',label=label)
 a.set_title('Layer '+str(l),loc='left',weight='bold',color=ink)
 a.set_xticks(range(7),['0','32','128','512','1,024','1,536','2,048'])
 a.grid(axis='y',color='#dce3e7')
 a.spines[:].set_visible(False)
 a.tick_params(length=0,pad=5,colors=ink)
ax[0].set_ylabel('1 − linear CKA',color=ink)
fig.legend(*ax[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,.09))
fig.text(.5,.055,'Average of both scoring rules and 24 paired fits. Checkpoints are evenly spaced. The probe uses 32 token positions.',ha='center',color=ink)
fig.savefig('timing.png',dpi=170)
