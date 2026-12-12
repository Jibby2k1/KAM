"""Reproduce the two figures from verified aggregate arrays."""
from analyze import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
ink='#132e43';blue='#14628a';red='#b24625';mint='#0d8175';violet='#7361a8';pale='#e5ecf1'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':pale,'font.size':11})
fig,axs=plt.subplots(2,2,figsize=(13.2,8.4),sharey=True,sharex=True)
fig.subplots_adjust(left=.105,right=.955,top=.775,bottom=.144,hspace=.23,wspace=.125)
fig.text(.047,.923,'Which part of the model learns when to mix?',size=22,weight='bold')
fig.text(.047,.866,'Above zero the model favors mixing immediately. Below zero it favors waiting one token.',size=13)
fig.text(.047,.819,'Solid lines keep each reader’s own embeddings. Dashed lines swap only the embedding table.',size=12)
for h,arm in enumerate(arms):
 for k,src in enumerate(panels):
  ax=axs[h,k]
  ax.axhline(0,color='#4c6070',lw=1)
  ax.axvline(128,color='#8293a5',ls=':',lw=1.2)
  ax.grid(axis='y',color=pale)
  ax.set_axisbelow(True)
  for z,col,own in [(cc,blue,True),(dc,blue,False),(dd,red,True),(cd,red,False)]:
   y=z[h,:,:,k].mean(-1).mean(0)
   ax.plot(steps,y,lw=2.45,marker='o' if own else 's',ms=5.3,mfc=col if own else 'white',color=col,linestyle='-' if own else (0,(4,2.3)))
  ax.set_xlim(-18,1052);ax.set_ylim(-.142,.56)
  ax.set_title(arm+'  /  '+src,loc='left',weight='bold',fontsize=13,pad=4)
  ax.set_xticks([0,128,256,512,768,1024])
  ax.set_yticks([-.1,0,.1,.2,.3,.4,.5])
  ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:'0' if x==0 else f'{x:+.1f}'))
  ax.tick_params(length=0)
  if k==0:ax.set_ylabel('Preference (nats/token)',labelpad=9)
  if h:ax.set_xlabel('Training updates')
axs[0,0].text(138,.478,'Step 128',color='#546a7c',fontsize=10)
handles=[Line2D([0],[0],color=c,marker='o',lw=2,label=lab) for c,lab in [(blue,'Reader trained to mix immediately'),(red,'Reader trained to wait')]]
fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.022),fontsize=12)
fig.savefig('learning-swaps.png',dpi=155);fig.savefig('preview.png',dpi=77)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13.4,5.65),sharey=True)
fig.subplots_adjust(left=.109,right=.97,top=.736,bottom=.26,wspace=.10)
fig.text(.046,.904,'How much does embedding geometry change?',size=21,weight='bold')
fig.text(.046,.82,'Compare pairs of token vectors directly, then shift the earlier vector by 38 coordinates before comparing.',size=12)
for h,ax in enumerate(axs):
 for i,col in enumerate([blue,red,mint]):
  for j in [0,1]:
   y=a['geometry'][h,:,:,i,j].mean(0)
   ax.plot(steps,y*1000,color=col,marker='o' if not j else 's',ms=4.5,mfc='white' if j else col,lw=2,linestyle=(0,(3,2)) if j else '-')
 ax.grid(axis='y',color=pale)
 ax.set_axisbelow(True)
 ax.set_title(arms[h],loc='left',weight='bold',fontsize=13)
 ax.set_xticks([0,128,256,512,768,1024]);ax.tick_params(length=0)
 ax.set_xlabel('Training updates',labelpad=5)
axs[0].set_ylabel('RMS cosine change × 1,000',labelpad=8)
handles=[Line2D([0],[0],color=c,lw=3,label=lab) for c,lab in [(blue,'Immediate vs initial'),(red,'Delayed vs initial'),(mint,'Immediate vs delayed')]]
handles.extend([Line2D([0],[0],color=ink,ls=style,marker=m,mfc=fill,label=lab) for style,m,fill,lab in [('-','o',ink,'Direct'),('--','s','white','Shifted')]])
fig.legend(handles=handles,ncol=5,loc='lower center',bbox_to_anchor=(.5,.07),frameon=False,columnspacing=1.2)
fig.text(.046,.032,'The two green curves nearly coincide. Means cover nine starts and the same 256 frequent training tokens.',fontsize=11)
fig.savefig('embedding-motion.png',dpi=155);fig.savefig('preview-geometry.png',dpi=77)
