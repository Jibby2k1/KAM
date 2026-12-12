from analyze import *
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(12,5.6),gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(left=.15,right=.97,top=.72,bottom=.25,wspace=.30)
ink='#143046'
fig.text(.04,.89,'Where does the advantage of timing come from?',color=ink,weight='bold',fontsize=19)
fig.text(.04,.81,'Switch from delayed to current mixing. Positive numbers mean the change helped predict the next token.',fontsize=11)
y=np.array([0,1,2.6,3.6])
colors=['#6d5aa7','#c46224','#067e83']
for i,label in enumerate(['Training','Earlier context','Current input']):
 vals=phi[...,i].mean((1,3)).T.ravel()
 axs[0].barh(y+(i-1)*.24,vals,.21,label=label,color=colors[i])
m=loss.mean((1,4)).transpose(1,0,2).reshape(4,10)
for i,(u,vv,title) in enumerate([(3,2,'Current-trained'),(9,8,'Delay-trained')]):
 axs[1].barh(y+(i-.5)*.31,m[:,u]-m[:,vv],.28,label=title,color=['#285b93','#ae4b53'][i])
for j,ax in enumerate(axs):
 ax.axvline(0,color=ink,lw=.9)
 ax.set_title(['Average over six switch orders','Switch only the current input'][j],fontweight='bold',color=ink,fontsize=12)
 ax.set_yticks(y,['XSum · Dot','XSum · Radial','arXiv · Dot','arXiv · Radial'] if j==0 else [])
 ax.invert_yaxis()
 ax.grid(axis='x',alpha=.16)
 ax.tick_params(axis='y',length=0)
 ax.spines[['left','right','top']].set_visible(False)
 ax.set_xlabel('Nats saved per token')
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,fontsize=9,frameon=False,handlelength=1.2,columnspacing=1)
fig.text(.04,.035,'Each mean covers nine matched starts. At right, earlier inputs follow the training rule. The two panels have separate scales.',color=ink,fontsize=10)
fig.savefig('switches.png',dpi=155)
fig.savefig('preview.png',dpi=79)
