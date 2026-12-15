import matplotlib.pyplot as plt,numpy as np,csv
r=list(csv.DictReader(open('metrics.csv')))
def get(a,g,t):
 return np.array([float(x['benefit'])*1000 for x in r if x['arm']==a and x['group']==g and x['role']==t])
fig,(x,y)=plt.subplots(1,2,figsize=(10.8,4.8))
for t,c in [('seen','#07665e'),('unseen','#c15c2c')]:
 x.plot([112,224,448],get('O','all',t),'o-',lw=2.5,color=c,label=t.capitalize())
 g=['ACL','Reuters','BillSum']
 bars=y.bar(np.arange(3)+(-.18 if t=='seen' else .18),[get('O',k,t)[-1] for k in g],width=.35,color=c)
 y.bar_label(bars,fmt='%.2f',padding=4,fontsize=10)
x.set_xticks([112,224,448]);x.set_xlabel('Training update')
x.set_ylabel('Loss saved by the branch (millinats per token)')
x.set_title('Learning over four passes',loc='left')
y.set_title('At the final update',loc='left');y.set_xticks(range(3),g)
x.legend(frameon=False,loc='upper left')
for ax in [x,y]:
 ax.set_ylim(0,6.2);ax.spines[:].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
fig.suptitle('Unseen passages still benefit when the source stays familiar',fontsize=16,fontweight='bold')
fig.text(.5,.035,'Same passages, opposite training assignments  ·  16 starts  ·  orthogonal paired query  ·  higher is better',ha='center')
fig.subplots_adjust(top=.78,bottom=.21,wspace=.22,left=.08,right=.98)
fig.savefig('exposure.png',dpi=150)
