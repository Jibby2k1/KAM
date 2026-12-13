"""Binary analytic example only. No trained quantities."""
import numpy as np
import matplotlib.pyplot as plt
p=np.linspace(.0001,.9999,10001)
c=.5
k=np.sqrt(c*c+c)-c
x=np.log(p/(1-p))
s=p*(1-p)
g=-s/(p+c)
h=s*(p*p+2*p*c-c)/(p+c)**2
det=p*s/(p+c)
def slope(z):
 q=1/(1+np.exp(-z))
 return -q*(1-q)/(q+c)
np.testing.assert_allclose((slope(x+1e-5)-slope(x-1e-5))/2e-5,h,atol=1e-9)
np.testing.assert_allclose(h,det-c*p*(1-p)**2/(p+c)**2,atol=1e-14)
fig,ax=plt.subplots(1,3,figsize=(12,5))
fig.subplots_adjust(top=.71,bottom=.24,left=.065,right=.98,wspace=.29)
fig.text(.035,.89,'When the count predictor is confident, who learns?',size=19,weight='bold',color='#1b3042')
fig.text(.035,.81,'Binary example   /   Count probability fixed at 50%   /   Derivatives with respect to the neural logit',size=11)
blue='#0b7575';red='#b24729'
for a in ax:
 a.grid(alpha=.13);a.spines[['top','right']].set_visible(False)
 a.set_xlabel('Neural target probability')
 a.axvline(.1,ls=':',color='#708391')
 a.set_xlim(0,1)
for a,title in zip(ax,['Neural share of gradient','Gradient magnitude','Curvature']):
 a.set_title(title,weight='bold',loc='left')
ax[0].plot(p,p/(p+c),lw=2.5,color=blue)
ax[0].scatter(.1,1/6,c=blue);ax[0].text(.14,.12,'1/6',color=blue,weight='bold')
ax[1].plot(p,1-p,color=red,label='Ordinary')
ax[1].plot(p,-g,lw=2.5,color=blue,label='Mixture')
ax[1].legend(frameon=False)
ax[2].axhline(0,lw=.75,color='#707c88')
ax[2].axvspan(0,k,color=red,alpha=.08)
ax[2].plot(p,det,color=red,label='Weight held fixed')
ax[2].plot(p,h,lw=2.5,color=blue,label='True mixture')
ax[2].legend(frameon=False,loc='lower right',fontsize=9)
fig.text(.035,.05,'Dotted lines mark p = 0.10. Shading marks negative curvature of the true mixture loss. The gradients agree at the point of detachment.',size=10)
fig.savefig('curvature.png',dpi=160)
