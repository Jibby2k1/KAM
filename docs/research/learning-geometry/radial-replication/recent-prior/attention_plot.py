"""Descriptive development diagnostics. Head sorting is local to each checkpoint."""
import csv
import matplotlib.pyplot as plt
import numpy as np
from replay import probes,steps
m=probes()
colors=['#0a7876','#c25223']
fig,axes=plt.subplots(2,3,figsize=(12.6,7),sharex=True,sharey=True)
fig.subplots_adjust(top=.78,left=.1,right=.98,bottom=.2,hspace=.26,wspace=.16)
fig.text(.045,.93,'Which heads stay close to the current token?',fontsize=21,weight='bold',color='#152c44')
fig.text(.045,.866,'Development probes    /    Last three positions    /    Solid lines show mean attention before the gate',fontsize=11)
x=np.arange(7)
with open('attention.csv','w',newline='') as f:
 writer=csv.writer(f)
 writer.writerow(['prior','arch','rule','step','layer','stage','mean_min','mean','mean_max','within_run_range'])
 for (midx,c),(a,arch),(k,rule),(l,layer),(p,stage) in __import__('itertools').product(enumerate(['recent','spread']),enumerate(['dot','radial']),enumerate(['plain','signed','clamped']),enumerate(['first','second']),enumerate(['before','effective'])):
  z=m[:,:,midx,a,k,:,l,:,p]
  lo=z.min(-1).mean((0,1))
  hi=z.max(-1).mean((0,1))
  y=z.mean((0,1,3))
  for t,b,d,e in zip(steps,lo,y,hi):
   writer.writerow([c,arch,rule,t,layer,stage,b,d,e,e-b])
  if a or p:continue
  ax=axes[l,k]
  ax.plot(x,y,marker='o',ms=4,color=colors[midx])
  ax.fill_between(x,lo,hi,color=colors[midx],alpha=.16)
  if not l:ax.set_title(rule.title()+' training',weight='bold')
  if not k:ax.set_ylabel(layer.title()+' layer',weight='bold')
  ax.set_ylim(0,1)
  ax.set_xticks(x,[str(t) for t in steps],rotation=32)
  ax.grid(axis='y',alpha=.15)
  ax.spines[['top','right']].set_visible(False)
fig.text(.05,.085,'●  Recent prior',color=colors[0],weight='bold')
fig.text(.225,.085,'●  Spread prior',color=colors[1],weight='bold')
fig.text(.43,.085,'Dot scores   •   24 runs   •   8 windows   •   Horizontal axis shows training updates',size=9)
fig.text(.05,.035,'Bands show the mean lowest and highest of three heads within runs. They describe head variation. They are not confidence intervals.',size=10)
fig.savefig('attention.png',dpi=170)
