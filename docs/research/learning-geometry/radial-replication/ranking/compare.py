import csv,numpy as np,matplotlib.pyplot as plt
rows=[list(csv.DictReader(open(k+'tests.csv'))) for k in ['','transfer/']]
labels=['Count teacher · dot','Count teacher · radial','Radial · ordinary','Radial · with teacher']
pairs=[('dot-C','dot-L'),('radial-C','radial-L'),('radial-L','dot-L'),('radial-C','dot-C')]
ink='#16334a'
fig,axes=plt.subplots(1,2,figsize=(11,4.9),sharey=True)
fig.subplots_adjust(left=.245,right=.97,top=.72,bottom=.19,wspace=.12)
fig.text(.035,.91,'Do the same improvements carry over to municipal speech?',fontsize=17,weight='bold',color=ink)
fig.text(.035,.82,'●  Five opened text sources',color='#21619a',fontsize=11,weight='bold')
fig.text(.34,.82,'◆  Three held-out local governments',color='#b14623',fontsize=11,weight='bold')
for i,(ax,key) in enumerate(zip(axes,['cal','logrank'])):
 for h,(a,b) in enumerate(pairs):
  for j,table in enumerate(rows):
   r,=[r for r in table if r['first']==a and r['second']==b and r['metric']==key and r.get('step','2048')=='2048']
   val,l,u=[-1000*float(r[k]) for k in ['estimate','hi','lo']]
   ax.errorbar(val,3-h+.11-.22*j,xerr=[[val-l],[u-val]],fmt='oD'[j],color=['#21619a','#b14623'][j],lw=2,capsize=3,ms=6)
 ax.set_yticks(range(4),labels[::-1]);ax.set_ylim(-.45,3.45)
 ax.axvline(0,color=ink,lw=1)
 ax.set_title(['Calibrated loss saved','Log rank reduction'][i],color=ink,loc='left',weight='bold',fontsize=11)
 ax.grid(axis='x',alpha=.2);ax.tick_params(length=0,pad=7,colors=ink)
 for s in ax.spines.values():s.set_visible(False)
fig.text(.035,.066,'Positive values favor the named change. Units are millinats per target at update 2,048. Bars show adjusted 95% intervals.',color=ink)
fig.savefig('transfer.png',dpi=155)
