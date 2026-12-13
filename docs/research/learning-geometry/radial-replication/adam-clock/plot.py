import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
t=np.arange(1,160)
upper=(1-.9**(t+512))/(1-.9**t)
lower=upper*np.sqrt((1-.95**t)/(1-.95**(t+512)))
assert 2.236067<lower[0] and np.all(lower[127:]>.99929) and np.all(upper[127:]<1.000002)
fig,axes=plt.subplots(1,2,figsize=(10,4.1))
for ax in axes:
 ax.axhline(1,color='#333740',lw=1,ls=':')
 ax.fill_between(t,lower,upper,color='#d1e1ef')
 ax.plot(t,upper,color='#8e421a',label='Upper bound')
 ax.plot(t,lower,color='#006859',label='Lower bound')
 ax.spines[['top','right']].set_visible(False)
 ax.set_xlabel('Updates since counter reset')
axes[0].set(xlim=(1,25),ylabel='Adaptive step length ratio',title='The first update can be much larger')
axes[0].legend(frameon=False)
axes[1].set(xlim=(10,132),ylim=(.68,1.16),title='The same counter reset can later shrink a step')
axes[1].annotate('Equal length',xy=(89,1),xytext=(68,1.07),arrowprops=dict(arrowstyle='->'))
fig.suptitle('Adam with identical stored moments, comparing step t with t + 512',fontweight='bold')
fig.tight_layout()
fig.savefig('clock.png',dpi=145)
fig.savefig('preview.png',dpi=70)
from decimal import Decimal as D,getcontext
getcontext().prec=60
for n in [1,13,32,64,128]:
 a,b=D('0.9'),D('0.95')
 u=(1-a**(n+512))/(1-a**n)
 l=u*((1-b**n)/(1-b**(n+512))).sqrt()
 if n==1:assert 2<l<u<10
 print(n,l,u)
