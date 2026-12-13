import csv,numpy as np,matplotlib.pyplot as plt
data=list(csv.DictReader(open('decomposition.csv')))
def get(key,metric):
 return np.array([-1000*float(d[metric]) for d in data if d['city']=='Equal city' and d['contrast']==key])
fig,ax=plt.subplots(1,2,figsize=(12,5.6),sharey=True)
fig.subplots_adjust(left=.08,right=.975,bottom=.24,top=.74,wspace=.12)
ink='#123449'
fig.text(.06,.91,'Where does the radial decoder save loss?',fontsize=21,weight='bold',color=ink)
fig.text(.06,.845,'Dot minus radial, in millinats per target    •    Above zero favors radial    •    Nine paired starts',fontsize=12,color=ink)
for a,key,title in zip(ax,['radial-dot_L','radial-dot_C_descriptive'],['Ordinary training','Count guidance through step 1,024']):
 a.set_title(title,loc='left',weight='bold',color=ink)
 a.axhline(0,c=ink,lw=1)
 a.axvline(4,ls=':',c='#6d8495')
 for k,label,c,m in zip(['cal','logrank','competition','tail'],['Total loss','Rank floor','Leading competitors','Lower-ranked mass'],[ink,'#007568','#af4720','#7a51a5'],'os^D'):
  a.plot(get(key,k),marker=m,c=c,lw=3 if k=='cal' else 1.8,label=label)
 a.set_xticks(range(7),[0,32,128,512,1024,1536,2048])
 a.grid(axis='y',alpha=.18)
 a.spines[:].set_visible(False)
 a.tick_params(colors=ink,length=0,pad=6)
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.088),ncol=4,frameon=False,fontsize=11)
fig.text(.5,.04,'Training updates (uneven spacing)    •    533 MeetingBank meetings    •    Seattle and Long Beach weighted equally',ha='center',color=ink)
fig.savefig('split.png',dpi=160)
