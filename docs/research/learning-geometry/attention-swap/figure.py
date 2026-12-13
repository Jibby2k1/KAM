import csv,matplotlib.pyplot as plt,numpy as np
t={(r['panel'],r['arch'],int(r['step'])):r for r in csv.DictReader(open('tests.csv')) if r['swap']=='both' and r['metric']=='nll'}
g={(r['panel'],r['arch'],int(r['step']),int(r['layer'])):r for r in csv.DictReader(open('attention.csv')) if r['arm']=='both' and r['head']=='mean'}
x=np.array([33,64,96,128])
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
for j,p in enumerate(['manuals','projects']):
 a,b=axes[:,j]
 a.set_title(['Software manuals','Research projects'][j],loc='left',weight='bold')
 a.axhline(0,c='#525969',lw=1,ls=':')
 for k,(arch,c,label) in enumerate([('dot','#076981','Dot → radial'),('radial','#b74a23','Radial → dot')]):
  y,lo,hi=np.array([[float(t[p,arch,i][f])*1000 for i in x] for f in ('estimate','lo','hi')])
  a.errorbar(x+(k-.5)*3,y,yerr=[y-lo,hi-y],color=c,label=label,marker='os'[k],capsize=3,lw=2,elinewidth=1)
  for l in [1,2]:
   b.plot(x,[100*float(g[p,arch,i,l]['effective_switch']) for i in x],color=c,marker='os'[k],ls=['-','--'][l-1],lw=2)
 for ax in (a,b):
  ax.spines[['top','right']].set_visible(False)
  ax.grid(axis='y',alpha=.18)
  ax.set_xticks(x)
 b.set_ylim(0,32)
 b.set_xlabel('Training update')
axes[0,0].legend(frameon=False)
axes[0,0].set_ylabel('Extra loss after swap\n(millinats per target)')
axes[1,0].set_ylabel('Changed top attention position (%)')
fig.suptitle('Both decoders learn to rely on their scoring rule',weight='bold',fontsize=16)
fig.text(.5,.026,'Top bars show adjusted intervals. Below, solid lines trace layer 1 and dashed lines trace layer 2.',ha='center')
fig.tight_layout(rect=(0,.055,1,.98))
fig.savefig('attention-swap.png',dpi=170)
