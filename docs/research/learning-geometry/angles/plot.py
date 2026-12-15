import csv,numpy as np
from matplotlib import pyplot as p
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
p.rcParams.update({'font.size':11,'text.color':'#142b40','axes.labelcolor':'#142b40','axes.edgecolor':'#bdcdd6','xtick.color':'#40586c','ytick.color':'#40586c'})
fig=p.figure(figsize=(12,6.6),facecolor='#faf9f5')
fig.text(.05,.91,'What can a learned direction see?',size=23,weight='bold')
fig.text(.05,.845,'Four inputs reveal an interaction. The same test also detects a change of coordinates during training.',size=12)
x=np.linspace(-1.18,1.18,161)
a,b=np.meshgrid(x,x)
cm=LinearSegmentedColormap.from_list('t',['#102841','#1b8f96','#ffe299'])
for i,(title,z) in enumerate([('One axis',np.abs(a)),('Two axes together',np.abs(a+b)/2)]):
 ax=fig.add_axes([.05+.226*i,.39,.192,.33])
 ax.imshow(z,extent=(-1.18,1.18,-1.18,1.18),origin='lower',vmin=0,vmax=1,cmap=cm)
 ax.set_title(title,weight='bold',pad=10)
 for u in [-1,1]:
  for v in [-1,1]:
   ax.scatter(u,v,s=270,color='white')
   ax.text(u,v,str(int(abs(u) if not i else abs(u+v)/2)),ha='center',va='center',weight='bold')
 ax.set(xticks=[],yticks=[])
 fig.text(.146+.226*i,.335,['Best additive error  0','Best additive error  0.5'][i],ha='center',weight='bold')
 fig.text(.146+.226*i,.285,['|x|','|x + y| / 2'][i],ha='center',size=13)
r=list(csv.DictReader(open('contrast.csv')))
s=list(csv.DictReader(open('axes.csv')))
ax=fig.add_axes([.62,.375,.32,.346],facecolor='none')
for j,arm in enumerate(['ON','OC','PN','PC']):
 def avg(rows,k):return 1000*np.mean([float(t[k]) for t in rows if t['arm']==arm])
 end=avg([t for t in r if t['basis']=='initial' and t['model']=='trained'],'rms')
 lo=avg(s,'lower');hi=avg(s,'polar')
 ax.plot([lo,hi],[3-j]*2,color='#20878a',lw=9,solid_capstyle='round')
 ax.plot(end,3-j,'D',color='#b54121',ms=8)
 ax.text(end+.24,3-j,f'{end:.2f}',va='center',size=10)
ax.set(xlim=(0,7.6),ylim=(-.5,3.5),yticks=[3,2,1,0],yticklabels=['Random','Random + center','Diagonal','Diagonal + center'],xticks=[0,2,4,6])
ax.set_title('Trained heads at step 512',weight='bold',pad=10)
ax.set_xlabel('Four-corner RMS error  (× 10⁻³)',labelpad=7)
ax.spines[['top','right','left']].set_visible(False)
ax.tick_params(axis='y',length=0)
fig.text(.535,.226,'◆  In the initial axes',color='#b54121',weight='bold')
fig.text(.535,.178,'━  Bounds after the best rotation of each pair',color='#177577',weight='bold')
fig.text(.05,.078,'The test measures local query geometry, not language prediction. Each row averages 16 starts and two layers.',size=11)
fig.savefig('angles.png',dpi=155)
