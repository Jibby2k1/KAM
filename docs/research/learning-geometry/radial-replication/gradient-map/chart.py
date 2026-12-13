from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
ink='#1c3149';teal='#087971';gray='#77869b';rust='#b74d25';blue='#4058bd'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
labels=['Reuters','Reviews','XSum','arXiv','C4']
summary=list(csv.DictReader(open('summary.csv')))
effects=list(csv.DictReader(open('effects.csv')))
fig,axes=plt.subplots(2,2,figsize=(12,8.7),gridspec_kw=dict(width_ratios=[1.45,1]))
fig.subplots_adjust(top=.775,bottom=.145,left=.085,right=.974,wspace=.24,hspace=.48)
fig.text(.035,.93,'How does transfer change during training?',fontsize=20,weight='bold')
fig.text(.035,.887,'One equal-length step in the vocabulary layer. Positive values mean lower loss on separate windows. Units are millinats per target.',fontsize=10.5)
lines=[('same','Same source',teal),('other','Different source',blue),('sham_other','Different source, shuffled targets',rust)]
fig.legend(handles=[Line2D([],[],color=c,marker='o',label=l) for k,l,c in lines],loc='upper left',bbox_to_anchor=(.03,.865),frameon=False,ncol=3)
ms=[]
for m in models:
 r=[v for v in effects if v['model']==m and v['scaling']=='raw' and v['step']=='2048' and v['donor'] in sources]
 ms.append(np.array([float(v['saving']) for v in r]).reshape(5,5).T)
lim=np.max(np.abs(ms))
cmap=LinearSegmentedColormap.from_list('sign',[rust,'#f6f6f5',teal])
for i,m in enumerate(models):
 ax,bx=axes[i]
 ax.set_title(m.capitalize()+'   /   raw gradients',loc='left',weight='bold')
 ax.axhline(0,color=gray,lw=.9)
 sub=[v for v in summary if v['model']==m and v['scaling']=='raw']
 for key,label,c in lines:
  ax.plot(range(7),[float(v[key]) for v in sub],color=c,lw=2,marker='o',ms=4.5)
 ax.set_xticks(range(7),[str(k) for k in checks])
 ax.set_xlabel('Updates (checkpoints equally spaced)')
 ax.tick_params(length=0,pad=5)
 ax.grid(axis='y',color='#dee6ee',alpha=.6)
 bx.set_title('At 2,048 updates   /   evaluate on →',loc='left',weight='bold')
 bx.imshow(ms[i],vmin=-lim,vmax=lim,cmap=cmap,aspect='auto')
 bx.set_xticks(range(5),labels);bx.set_yticks(range(5),labels);bx.tick_params(length=0,pad=4,labelsize=9)
 bx.set_ylabel('Learn on')
 for j in range(5):
  for k in range(5):
   v=ms[i][j,k]
   bx.text(k,j,(f'{v:+.3f}' if abs(v)>=.0005 else '≈0'),color='white' if abs(v)>.64*lim else ink,ha='center',va='center',fontsize=9)
axes[1,0].set_ylim(axes[0,0].get_ylim()[0] if axes[0,0].get_ylim()[0]<axes[1,0].get_ylim()[0] else axes[1,0].get_ylim()[0],max(a.get_ylim()[1] for a in axes[:,0]))
axes[0,0].set_ylim(axes[1,0].get_ylim())
fig.text(.035,.05,'Means over nine paired starts. Each row uses a separate donor update. The 20 off-diagonal pairs share sources and are descriptive.',fontsize=10)
plt.savefig('map.png',dpi=175)
plt.savefig('/private/tmp/map-preview.png',dpi=85)
