import csv,numpy as np,matplotlib.pyplot as plt
rows=[]
fig,axes=plt.subplots(1,2,figsize=(11,4.8))
fig.subplots_adjust(left=.09,right=.97,bottom=.22,top=.74,wspace=.25)
fig.text(.03,.90,'The simpler correction compresses the odds',fontsize=19,color='#112e49',weight='bold')
fig.text(.03,.82,'Horizontal axis shows the rare-group log odds after the shared offset. Each line is one fitted decoder.',fontsize=10,color='#40586e')
x=np.linspace(-14,0,300)
for j,m in enumerate(('dot','radial')):
 ax=axes[j]
 ax.plot(x,x,ls='--',lw=1.5,c='#647385',label='Shared offset')
 for s in range(46101,46110):
  with np.load(f'receipts/{m}-{s}-C.npz') as d:
   mu,sd,old,w=d['weightsA'];r,a=d['biases'][1:3]
   slope=1+w/sd
   assert 0<slope<1
   pred=x-r+a+np.clip(w*(x-r-mu)/sd,-15,15)
   assert np.all(np.diff(pred)>0)
   rows.append([m,s,mu,sd,w,r,a,slope])
   ax.plot(x,pred,color=['#08766a','#a94815'][j],alpha=.65,lw=1)
 ax.set_title(m.capitalize(),weight='bold',fontsize=11)
 ax.set_xlim(-14,0);ax.set_ylim(-14,0)
 ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16)
 if j==0:ax.set_ylabel('Adjusted rare-group log odds')
fig.text(.03,.06,'Dashed line = unchanged odds     •     Fitted lines preserve the order of positions while reducing the gaps between them.',fontsize=10,color='#40586e')
fig.savefig('odds.png',dpi=150)
with open('slopes.csv','w',newline='') as f:
 writer=csv.writer(f,lineterminator='\n');writer.writerow('model seed center scale coefficient scalar_bias odds_bias slope'.split());writer.writerows(rows)
