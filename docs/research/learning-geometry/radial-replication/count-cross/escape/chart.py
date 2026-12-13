import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
read=lambda f:list(csv.DictReader(open(f+'.csv')))
tests=read('tests');parts=read('parts')
ink='#17364d';teal='#007768';red='#bf522a';bg='#fbfaf6';blue='#477aa6'
fig,axes=plt.subplots(1,2,figsize=(12,5.15),sharey=True)
fig.subplots_adjust(left=.12,right=.96,top=.71,bottom=.23,wspace=.22)
fig.set_facecolor(bg)
fig.text(.04,.885,'When a familiar phrase ends differently',color=ink,size=21,weight='bold')
fig.text(.04,.797,'Effect of stronger smoothing on count predictions    /    Savings in millinats per target    /    Five previously scored panels',color=ink,size=11)
y=np.arange(5)
for a in axes:
 a.set_facecolor(bg);a.spines[:].set_visible(False);a.tick_params(length=0,pad=7,colors=ink)
 a.grid(axis='x',alpha=.18);a.set_axisbelow(True);a.axvline(0,color=ink,lw=1)
 a.set_yticks(y,['Reuters','Reviews','XSum','arXiv','C4'])
axes[0].invert_yaxis()
axes[0].set_title('Where did the saving come from?',color=ink,pad=11)
axes[1].set_title('Two-token contexts, split by continuation',color=ink,pad=11)
start=np.zeros(5)
for k,c,label in [('one',blue,'One token'),('two',teal,'Two tokens')]:
 v=np.array([float(r['saving'])*1000 for r in tests if r['test']==k])
 axes[0].barh(y,v,left=start,height=.54,color=c,label=label)
 start+=v
for k,c,label in [('seen',red,'Seen before'),('unseen',teal,'New after pair')]:
 v=[1000*float(r['contribution']) for r in parts if r['depth']=='2' and r['group']==k]
 axes[1].barh(y,v,height=.54,color=c,label=label)
for a in axes:a.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,frameon=False)
fig.savefig('backoff.png',dpi=155)
