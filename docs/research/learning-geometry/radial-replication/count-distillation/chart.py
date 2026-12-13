import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np,csv
read=lambda f:list(csv.DictReader(open(f+'.csv')))
tests=read('tests');history=read('history')
ink='#183850';bg='#fcfbf7';teal='#007969';red='#b64c24';blue='#535ea4';gold='#a87312'
fig,axes=plt.subplots(1,3,figsize=(14,5.5),gridspec_kw={'width_ratios':[1.35,1,1]})
fig.subplots_adjust(left=.07,right=.98,top=.69,bottom=.23,wspace=.39)
fig.set_facecolor(bg)
fig.text(.032,.89,'What survives after the teacher leaves?',color=ink,fontsize=21,weight='bold')
fig.text(.032,.802,'Nine paired starts per geometry. Savings in millinats per token. Positive values favor the aligned two-token teacher.',color=ink,fontsize=12)
for a in axes:
 a.set_facecolor(bg);a.spines[:].set_visible(False);a.tick_params(length=0,pad=6,colors=ink)
 a.grid(alpha=.15);a.set_axisbelow(True)
a=axes[0];a.set_title('Training loss relative to hard labels',color=ink,pad=11)
a.axhline(0,lw=1,color=ink,alpha=.5)
a.axvspan(0,1024,color=teal,alpha=.06)
a.axvline(1024,color=ink,lw=1,ls=':')
def train(k):
 return np.array([float(r['hard_train_nll']) for r in history if r['arm']==k]).reshape(2,32).mean(0)
for k,c,label in [('T',teal,'Aligned'),('C',blue,'One token'),('S',red,'Shuffled'),('H',gold,'Head only')]:
 a.plot(np.arange(64,2049,64),1000*(train('L')-train(k)),color=c,lw=1.65,label=label)
a.set_xticks([0,512,1024,1536,2048])
a.set_xlabel('Updates   /   Teacher removed at 1,024',color=ink,labelpad=9)
a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,fontsize=9)
for a,base,title in zip(axes[1:],['L','S'],['Held loss vs. hard labels','Held loss vs. shuffled']):
 a.axvline(0,color=ink,lw=1,alpha=.5);a.set_title(title,color=ink,pad=11)
 for j,(step,m,c,mark) in enumerate([('1024','dot',teal,'o'),('1024','radial',red,'o'),('2048','dot',teal,'^'),('2048','radial',red,'^')]):
  v=[r for r in tests if r['model']==m and r['step']==step and r['arm']=='T' and r['against']==base]
  l,x,h=np.array([[float(r[k])*1000 for k in ('lo','saving','hi')] for r in v]).T
  a.errorbar(x,np.arange(5)+.18*(j-1.5),xerr=[x-l,h-x],fmt=mark,color=c,mfc=c if j<2 else bg,ms=5,lw=1,label=m+' '+step)
 a.set_yticks(range(5),['Reuters','Reviews','XSum','arXiv','C4']);a.invert_yaxis()
fig.legend(*axes[1].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.68,.057),frameon=False,fontsize=10)
fig.text(.42,.037,'Intervals adjusted for 120 comparisons. The left panel averages both geometries.',size=9,color=ink)
fig.savefig('withdrawal.png',dpi=150)
