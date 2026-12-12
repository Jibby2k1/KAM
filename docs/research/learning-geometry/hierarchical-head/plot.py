from summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(13.8,5.4),gridspec_kw={'width_ratios':[1,1,1.08]})
fig.subplots_adjust(left=.092,right=.98,wspace=.3,top=.735,bottom=.23)
fig.patch.set_facecolor('#f9f8f4')
fig.text(.038,.90,'What can a frozen model learn through its output alone?',fontsize=20,weight='bold',color='#172843')
fig.text(.038,.83,'Same hidden states    /    4,296 parameters per learned matrix    /    Dot and radial attention, nine starts each',fontsize=11,color='#415372')
for a in ax:
 a.spines[:].set_visible(False);a.set_facecolor('#f9f8f4');a.tick_params(length=0,pad=6)
colors=['#147d73','#aa522e','#3c5d9c']
lab=['First byte','Shuffled','Token']
allvals=[]
for i,(domain,z) in enumerate(zip(['Web','Scientific articles'],[m[:2].mean(0),m[2:].mean(0)])):
 a=ax[i];a.set_title(domain,loc='left',fontsize=14,weight='bold',pad=12)
 a.axvline(0,color='#53627a',lw=1);a.grid(axis='x',alpha=.22)
 a.set_yticks(range(3),lab if not i else []);a.set_ylim(2.6,-.6)
 for j,c in enumerate(colors):
  u=1000*(z[0,0,0]-z[0,[3+j*2,4+j*2],0]);allvals.extend(u)
  a.plot(u,[j-.10,j+.10],lw=1.6,color=c,alpha=.7)
  for k in range(2):a.scatter(u[k],j+(k-.5)*.20,s=63,marker=['o','D'][k],edgecolors=c,facecolors=[fig.get_facecolor(),c][k],lw=2,zorder=3)
 a.set_xlabel('Millinats saved per token',labelpad=8)
for a in ax[:2]:a.set_xlim(min(0,min(allvals))-1,max(0,max(allvals))+1)
a=ax[2]
a.set_title('Weight-space geometry',loc='left',weight='bold',fontsize=14,pad=12)
for j,c in enumerate(colors):
 for k in range(2):
  y=ratio[:,:,1:,1+j*2+k].mean((0,1))*100
  a.plot([64,192,384],y,color=c,marker=['o','D'][k],ms=5,ls=['--','-'][k],mfc=['#f9f8f4',c][k])
a.axhline(100*255/2045,color="#53627a",ls=":",lw=1.2);a.text(66,15,"Permutation mean",fontsize=9,color="#53627a")
a.set_yscale('log');a.set_xticks([64,192,384]);a.set_yticks([1,10,100],['1%','10%','100%']);a.grid(axis='y',alpha=.25)
a.set_xlabel('Head updates',labelpad=8)
fig.text(.093,.076,'○   Native loss only       ◆   With byte-frequency loss',fontsize=11,color='#253a57')
fig.text(.556,.076,'Weight energy explained by first-byte groups (log scale).',fontsize=10,color='#253a57')
fig.savefig('heads.png',dpi=150)
