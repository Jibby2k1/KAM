import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze import *
scores=list(csv.DictReader(open('scores.csv')))
labs=['Full update','Average over pairings','Global softening','Bias alone','Centered softening','Joint projection','Residual']
inks=['#173450','#078378','#b5502a','#6e64ac']
plt.rcParams.update({'font.size':10,'text.color':inks[0],'axes.labelcolor':inks[0],'xtick.color':inks[0],'ytick.color':inks[0],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axs=plt.subplots(1,2,figsize=(12.8,7),sharey=True)
fig.subplots_adjust(left=.18,right=.965,top=.717,bottom=.19,wspace=.15)
fig.text(.03,.92,'What remains after removing simple confidence changes?',fontsize=19,weight='bold')
fig.text(.03,.863,'Average reduction in next-token loss on other sources, in millinats per target. Farther right is better. Each panel has its own scale.',fontsize=11)
handles=[]
for i,t in enumerate(metrics):
 ax=axs[i]
 ax.axvline(0,color='#738696',lw=1)
 ax.set_title(['Same parameter length','Same probability change on calibration text'][i],loc='left',weight='bold',fontsize=12,pad=12)
 for k,name in enumerate(['F','U','T','B','C','P','R']):
  ax.axhline(k,color='#e1e6ec',lw=.8,zorder=-2)
  for j,m in enumerate(models):
   r=[float(v['gain']) for v in scores if v['model']==m and v['metric']==t and v['arm']==name and v['scope']=='cross']
   y=k+(j-.5)*.31
   col=inks[j+1]
   ax.plot(r,[y,y],color=col,lw=1.8)
   for a,x in enumerate(r):
    ax.scatter(x,y,color=col,marker=['o','s'][a],s=38,facecolors='white' if a else col,edgecolors=col,zorder=5,lw=1.6)
 ax.set_yticks(range(7),labs);ax.tick_params(length=0,pad=8)
 ax.margins(x=.11);ax.set_ylim(6.5,-.5)
 ax.set_xlabel('Millinats saved')
for i,m in enumerate(models):
 for j,s in enumerate(['A','B']):
  handles.append(Line2D([],[],ls='',marker=['o','s'][j],markerfacecolor='white' if j else inks[i+1],color=inks[i+1],label=m.capitalize()+'   /   slice '+s,ms=7))
fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.019,.837),frameon=False,ncol=4)
fig.text(.03,.083,'Each point averages nine starts and 20 ordered source pairs. Lines connect two separate sets of windows. They are not uncertainty intervals.',fontsize=10)
fig.text(.03,.042,'The projection and residual each receive a full step after the split. Their loss changes need not add to the original gain.',fontsize=10)
plt.savefig('metric.png',dpi=180)
plt.savefig('/private/tmp/metric-review.png',dpi=85)
