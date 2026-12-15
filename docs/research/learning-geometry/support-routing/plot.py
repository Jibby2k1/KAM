import matplotlib.pyplot as plt,numpy as np,csv
fig,axs=plt.subplots(1,2,figsize=(11,4.9))
fig.subplots_adjust(left=.12,right=.97,top=.70,bottom=.2,wspace=.37)
ink='#1b3446';colors=['#196f79','#a44828']
fig.text(.04,.90,'When the count table has no matching pair',size=20,color=ink,weight='bold')
fig.text(.04,.82,'The router still gives counts about one fifth of the weight. Missing pairs become four times as common.',size=11,color=ink)
rows=list(csv.DictReader(open('parts.csv')))
for j,(tr,name) in enumerate([('wire','Reuters'),('bill','BillSum')]):
 ax=axs[j];ax.set_title(name+' mixture',loc='left',weight='bold',color=ink)
 for i,split in enumerate(['fit','out']):
  rr=[r for r in rows if r['step']=='512' and r['tr']==tr and r['split']==split]
  h=[float(r['net'])*1000 for r in rr]
  bars=ax.bar(np.arange(5)+.19*(2*i-1),h,width=.36,color=colors[i],label=['Held folds','The Carpentries'][i])
  ax.text(bars[0].get_x()+.18,h[0]-1,f"{float(rr[0]['frequency']):.0%}",color=colors[i],ha='center',va='top',weight='bold',fontsize=9)
 ax.set_xticks(range(5),['0','1–3','4–15','16–255','256+'])
 ax.set_xlabel('Prior pair occurrences in training slots')
 ax.set_ylim(-45,26);ax.axhline(0,color=ink,lw=.7);ax.spines[:].set_visible(False);ax.tick_params(length=0)
 if j==0:ax.set_ylabel('Savings vs equal blend (millinats / target)')
 if j==1:ax.legend(frameon=False,loc='lower right')
fig.text(.04,.045,'Bars sum to the total change in each sample. Percentages show the fraction of targets with no matching pair.',size=10,color=ink)
fig.savefig('support.png',dpi=165)
