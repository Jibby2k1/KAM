import csv,matplotlib.pyplot as plt,numpy as np
r=list(csv.DictReader(open('order.csv')))
fig,axes=plt.subplots(2,2,figsize=(11.6,7.6),sharex=True,sharey=True)
colors=['#0d746b','#ba4721']
fig.subplots_adjust(top=.78,bottom=.15,left=.08,right=.97,wspace=.14,hspace=.32)
for ax,p,title in zip(axes.flat,['wire','bill','abstract','kube'],['Reuters','BillSum','Europe PMC','Kubernetes']):
 ax.axhline(0,color='#8d9cab')
 for k,c in zip(['F','S'],colors):
  for a in ['ON','OC','PN','PC']:
   rows=[v for v in r if v['panel']==p and v['arm']==a]
   y=1000*np.array([float(z[k]) for z in rows])
   ax.plot([32,128,256,512],y,lw=1.8,ls='-' if a[1]=='N' else '--',marker='.' if a[0]=='O' else 'x',color=c,markersize=7)
 ax.set_xticks([32,128,256,512])
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
 ax.set_title(title,loc='left',weight='bold',fontsize=13)
fig.text(.04,.925,'How much does each block gain from keeping its curves?',size=18,color='#193246',weight='bold')
fig.text(.04,.858,'First block',color=colors[0],size=13,weight='bold')
fig.text(.2,.858,'Second block',color=colors[1],size=13,weight='bold')
fig.text(.4,.857,'Solid = original    Dashed = centered     •  Random     ×  Diagonal',size=11.5)
fig.text(.04,.058,'Updates   ·   Millinats saved per token over fitted affine queries   ·   Average over both restoration orders and 16 starts',size=10.8)
fig.savefig('parts.png',dpi=170)
