import numpy as np,matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#96adbb','text.color':'#123249','axes.labelcolor':'#18354b','xtick.color':'#41596d','ytick.color':'#41596d'})
fig,axes=plt.subplots(1,3,figsize=(13,5.6),sharey=True)
fig.subplots_adjust(left=.08,right=.97,top=.71,bottom=.26,wspace=.12)
fig.text(.045,.90,'How much does the decoder add beyond counting?',fontsize=21,weight='bold')
fig.text(.045,.825,'Both models get the same calibration files. Points above zero mean the extra signal helped on separate files.',fontsize=12)
d=np.genfromtxt('means.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for i,(p,title) in enumerate(zip(['sklearn','torch','manual'],['scikit-learn','PyTorch','Unix manuals'])):
 a=axes[i];m=d[d['project']==p]
 vals=lambda key:m[m['arm']==key]['NLL']
 a.axhline(0,lw=1.1,c='#56697c')
 for key,lab,color,marker in [('CL','Decoder log odds','#10776c','o'),('CR','Decoder percentile','#3068bd','s'),('sham','Swapped identities','#c56437','^')]:
  y=1000*(vals('C')-vals(key))
  a.plot(range(4),y,'-',marker=marker,lw=2.5,ms=6,label=lab,c=color)
 a.set_title(title,fontsize=13,weight='bold',pad=11)
 a.set(xticks=range(4),xticklabels=['0','4','16','32'],xlim=(-.19,3.2),ylim=(-12,19))
 a.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Millinats saved per test token')
axes[1].set_xlabel('Calibration files from the new project')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.058),ncol=3,frameon=False)
fig.text(.055,.032,'117,900 predictions  /  3 frozen decoders  /  2 source fits per decoder. Lines connect nested budgets. The 4- and 16-file points are descriptive.',fontsize=10,color='#41596d')
fig.savefig('ranking.png',dpi=175)
