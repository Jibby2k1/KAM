import numpy as np,csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
rows=list(csv.DictReader(open('scores.csv')))
def v(a,k,x):
 return 1e6*float(next(r[x] for r in rows if r['arch']==a and r['lag']=='384' and r['metric']==k))
fig=plt.figure(figsize=(12,6.5))
color=['#176961','#bd5b2d']
ink='#142f43'
fig.text(.045,.91,'What changed when the first batches moved?',size=22,weight='bold',color=ink)
fig.text(.045,.837,'Sort the three heads by their effect on prediction. Subtract their average. Two coordinates now describe the whole pattern.',size=11.5,color=ink)
ax=fig.add_axes([.045,.25,.42,.48])
ax.set_aspect('equal');ax.axis('off')
ax.set_xlim(-.15,1.35);ax.set_ylim(-.12,1.04)
t=np.linspace(0,np.pi/3,90)
for r in [.25,.5,.75,1]:
 ax.plot(r*np.cos(t),r*np.sin(t),color='#d4dedc',lw=1)
for z in [0,np.pi/3]:
 ax.plot([0,1.05*np.cos(z)],[0,1.05*np.sin(z)],color='#748b97',lw=1)
for z,r,c,tag in [(.16,.98,'#154461','A'),(.76,.55,'#154461','B')]:
 ax.plot([0,r*np.cos(z)],[0,r*np.sin(z)],color=c,lw=2)
 ax.scatter(r*np.cos(z),r*np.sin(z),s=48,c=c,zorder=4)
 ax.text(r*np.cos(z)+.04,r*np.sin(z)+.015,tag,color=c,weight='bold')
ax.plot([.55*np.cos(.16),.98*np.cos(.16)],[.55*np.sin(.16),.98*np.sin(.16)],lw=5,color=color[0])
t=np.linspace(.16,.76,40)
ax.plot(.55*np.cos(t),.55*np.sin(t),lw=4,color=color[1])
ax.text(.02,.96,'Two heads tied at the bottom',color=ink,size=11)
ax.text(.28,-.08,'Two heads tied at the top',color=ink,size=10)
ax.text(-.12,.02,'0',color=ink)
ax.text(.65,.41,'Shape',size=12,color=color[1],weight='bold')
ax.text(.76,.22,'Spread',size=12,color=color[0],weight='bold')
fig.text(.055,.188,'Illustration of two possible head profiles',color=ink,size=11,weight='bold')
ax=fig.add_axes([.52,.35,.43,.32])
for j,a in enumerate(['radial','dot']):
 d=np.array([v(a,k,'gap') for k in ['spread','shape']])
 left=0
 for z,c in zip(d,color):
  ax.barh(j,z,left=left,height=.48,color=c)
  ax.text(left+z/2,j,f'{z/sum(d):.1%}',color='white',ha='center',va='center',size=13,weight='bold')
  left+=z
ax.set_yticks([0,1],['Radial','Dot']);ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=7)
ax.set_xlabel('Extra squared change (millinats per token)²',labelpad=9)
ax.set_title('Earlier shuffle minus later shuffle',fontsize=14,pad=14,color=ink,weight='bold')
fig.text(.52,.188,'Measured after 384 identical follow-up updates',color=ink,size=11,weight='bold')
fig.text(.045,.102,'Spread measures how far apart the heads are. Shape measures how the middle head sits between the extremes.',size=11,color=ink)
fig.text(.045,.047,'Each bar partitions the average difference in squared sensitivity across 12 starts and 1,024 PNNL reports. This is an exploratory analysis.',size=10,color=ink)
fig.savefig('geometry.png',dpi=175)
