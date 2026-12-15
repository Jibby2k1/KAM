import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
rows=list(csv.DictReader(open('gates.csv')))
fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
fig.subplots_adjust(left=.16,right=.98,top=.74,bottom=.20,wspace=.16)
ink='#192f48'
fig.text(.045,.9,'Why did removing the bends help?',weight='bold',fontsize=18,color=ink)
fig.text(.045,.82,'Loss saved relative to deleting the bends   /   millinats per token   /   positive is better',color=ink,fontsize=11)
for ax,keys,title in zip(axes,[['alignment'],['full','half','reverse']],['Initial slope per unit of restoration','Measured change in prediction loss']):
 ax.axvline(0,c=ink,lw=1)
 ax.set_title(title,loc='left',fontsize=11,weight='bold',color=ink)
 ax.set_xlim(-3.5,2.6)
 ax.xaxis.set_major_locator(MultipleLocator(1))
 ax.set_ylim(3.55,-.55)
 ax.axhspan(1.5,3.55,color='#f2f6fa')
 ax.set_yticks(range(4),['PMC   fixed','PMC   movable','Kubernetes   fixed','Kubernetes   movable'])
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,labelsize=10,colors=ink)
 for j,k in enumerate(keys):
  a=np.array([[float(r[c])*1000 for c in ['gain','low','high']] for r in rows if r['contrast']==k])
  x,l,h=a.T
  ax.errorbar(x,np.arange(4)+(j-(len(keys)-1)/2)*.235,xerr=[x-l,h-x],fmt=dict(full='o',half='s',reverse='D',alignment='o')[k],ms=5,c=dict(full='#ac422a',half='#b67501',reverse='#007b73',alignment=ink)[k],label=k.capitalize(),lw=1.6,capsize=2)
axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.09),ncol=3,frameon=False)
fig.text(.045,.048,'16 starts · adjusted 95% bootstrap intervals',fontsize=9,color=ink)
fig.savefig('lift.png',dpi=155)
