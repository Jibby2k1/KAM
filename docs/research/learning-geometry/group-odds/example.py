import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from csv import writer
p=np.ones(4)/4
t=np.linspace(0,1.5,301)
fig,axs=plt.subplots(1,2,figsize=(11,5.9))
fig.subplots_adjust(top=.73,bottom=.22,left=.078,right=.97,wspace=.22)
fig.text(.065,.91,'The odds can move even when the initial slope is zero',weight='bold',fontsize=17,color='#132943')
rows=[]
for name,col,d in [('Uniform new boost','#225ca6',[1,1,0,0]),('One token boosted','#c34c16',[2,0,0,0]),('Opposed new shifts','#008070',[1,-1,0,0])]:
 d=np.asarray(d)
 a=np.exp(t[:,None]*d)*p
 a/=a.sum(1,keepdims=True)
 e=a[:,:2].sum(1)
 y=a[:,:2]/e[:,None]
 z=a[:,2:]/(1-e[:,None])
 slope=d[:2].mean()-d[2:].mean()
 kl=lambda q:(np.log(.5/q)).mean(1)
 energy=d.var()
 np.testing.assert_allclose(energy,.25*slope**2+.5*(d[:2].var()+d[2:].var()))
 np.testing.assert_allclose(np.log(e/(1-e)),t*slope+kl(y)-kl(z),atol=1e-14)
 rows.append([name,*d,slope,energy,e[200],y[200,0],a[200,1],kl(y)[200],kl(z)[200]])
 axs[0].plot(t,e,label=name,color=col,lw=2.6)
 axs[1].plot(t,y[:,0],color=col,lw=2.6)
for a,title in zip(axs,['Probability of any new token','First token’s share among new tokens']):
 a.set_title(title,loc='left',fontsize=12,weight='bold')
 a.spines[:].set_visible(False)
 a.grid(axis='y',color='#e0e6ed')
 a.set_ylim(.46,1.015)
 a.set_xlim(0,1.5)
 a.yaxis.set_major_formatter(PercentFormatter(1,0))
 a.set_xticks([0,.5,1,1.5])
 a.tick_params(length=0,pad=7)
 a.set_xlabel('Edit size  t',labelpad=8)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.055,.876),ncol=3,frameon=False)
fig.text(.065,.048,'Four equally likely tokens, two new and two familiar. The orange and green edits have identical effects within each group.',fontsize=10,color='#435468')
fig.savefig('example.png',dpi=170)
with open('example.csv','w',newline='') as f:
 w=writer(f);w.writerow('edit A B C D slope energy new_mass A_share B_probability new_KL familiar_KL'.split());w.writerows(rows)
