import numpy as np, matplotlib.pyplot as plt
y=np.load('means.npy')[:,:,1,1:]*100
fig,axes=plt.subplots(1,2,figsize=(11.3,5.6))
fig.subplots_adjust(left=.07,right=.97,bottom=.25,top=.7,wspace=.23)
ink='#142e42'
fig.text(.045,.88,'Does the error follow the last letter?',fontsize=22,weight='bold',color=ink)
fig.text(.045,.79,'We swap two letters in every name and the question. The control leaves the ending untouched.',fontsize=12,color=ink)
for j,(a,title) in enumerate(zip(axes,['Create a shared ending','Remove a shared ending'])):
 for i,c in enumerate(['#176284','#b95022']):
  xx=np.arange(2)+(.16 if i else -.16)
  a.bar(xx,y[j,i],width=.30,color=c,label=['Dot','Radial'][i])
  for x,v in zip(xx,y[j,i]):a.text(x,v+2,f'{v:.1f}%',ha='center',color=ink,weight='bold')
 a.set_xticks([0,1],['Control swap','Ending swap']);a.set_ylim(0,115)
 a.spines[['top','right','left']].set_visible(False)
 a.set_axisbelow(True);a.grid(axis='y',alpha=.2);a.set_title(title,color=ink,weight='bold',fontsize=13)
axes[0].set_ylabel('Queries correct on all 16 assignments (%)')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.07),frameon=False)
fig.text(.045,.033,'Grouped training  /  Nine starts per decoder  /  Same record order, bits, names up to permutation and requested record',color=ink,fontsize=10)
fig.savefig('ending.png',dpi=160);fig.savefig('thumb.png',dpi=75)
