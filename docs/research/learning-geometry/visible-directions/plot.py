import matplotlib.pyplot as plt,numpy as np
x=np.loadtxt('rank.csv',delimiter=',',skiprows=1,usecols=(0,1,2))
y=np.loadtxt('weighted.csv',delimiter=',',skiprows=1).reshape(16,10,4)
fig,ax=plt.subplots(1,2,figsize=(11,5))
fig.subplots_adjust(left=.07,right=.96,top=.70,bottom=.22,wspace=.18)
c=['#0c736a','#b34b24','#6755a2']
for a in ax:
 a.spines[:].set_visible(False)
 a.set(ylim=(0,34),xlim=(0,154),xticks=[1,33,64,96,150],yticks=range(0,33,8))
 a.tick_params(length=0,pad=6)
 a.grid(axis='y',color='#e1e7ed')
 a.axvline(33,c='#8399ad',ls=':')
for pos in [1,0]:
 z=x[x[:,1]==pos]
 ax[0].plot(z[:,0],z[:,2],'.-',lw=2.5,c=c[1-pos],ms=8)
t=y[0,:,1]
ax[1].fill_between(t,y[:,:,3].min(0),y[:,:,3].max(0),color=c[2],alpha=.14)
for k,col in [(2,c[0]),(3,c[2])]:
 ax[1].plot(t,y[:,:,k].mean(0),'.-',lw=2.3,c=col,ms=8)
ax[0].set_title('Distinguishable directions',loc='left',weight='bold',pad=11)
ax[1].set_title('Equally strong directions implied by spread',loc='left',weight='bold',pad=11)
fig.text(.04,.91,'All 32 directions are visible by token 33, but their influence is uneven',size=17,weight='bold',color='#172e46')
for p,s,k in [(.07,'●  With positions',0),(.265,'●  Without positions',1),(.55,'●  Uniform',0),(.72,'●  Actual attention',2)]:
 fig.text(p,.82,s,color=c[k],size=11.5)
fig.text(.065,.055,'Prefix length in tokens   •   First block before training   •   Shading spans the 16 start means for actual attention.',size=11)
fig.savefig('rank.png',dpi=170)
