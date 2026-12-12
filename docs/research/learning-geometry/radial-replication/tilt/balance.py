import numpy as np
import matplotlib.pyplot as plt
delta=np.array([np.log(5911.5/76.5),np.log(6078.5/11913.5),0.])
p=np.array([.0001,.02,.9799])
alpha=np.linspace(0,1.4,351)
z=np.log(np.exp(alpha[:,None]*delta)@p)
kl=(z-alpha*(p@delta))*1000
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.8))
fig.subplots_adjust(left=.095,right=.96,top=.705,bottom=.23,wspace=.32)
ink='#142e45'
fig.text(.035,.88,'When does a frequency correction help?',fontsize=20,color=ink,weight='bold')
fig.text(.035,.79,'Illustration with three possible outcomes. The starting model assigns 0.01% to double quotes and 2% to single quotes.',fontsize=10.5,color=ink)
for ax,q,title in [(a,np.array([.01,.02,.97]),'Target uses more double quotes'),(b,p,'Model already matches target')]:
 opportunity=alpha*((q-p)@delta)*1000
 gain=opportunity-kl
 h=np.exp(alpha[:,None]*delta)*p;h/=h.sum(1,keepdims=True)
 np.testing.assert_allclose(gain,1000*(np.log(h/p)@q),atol=1e-10)
 for v,c,label,ls in [(opportunity,'#197aa0','Opportunity','--'),(kl,'#bb522b','KL cost',':'),(gain,'#105449','Net gain','-')]:
  ax.plot(alpha,v,color=c,label=label,ls=ls,lw=2.5)
 ax.set_title(title,loc='left',weight='bold',color=ink,pad=10)
 ax.set_xlabel('Strength of correction')
 ax.axhline(0,color=ink,linewidth=.6)
 ax.grid(alpha=.15);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5)
a.set_ylabel('Millinats per target')
fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,frameon=False)
fig.savefig('balance.png',dpi=160)
