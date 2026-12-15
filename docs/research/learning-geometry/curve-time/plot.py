import matplotlib.pyplot as plt,numpy as np,csv
r=list(csv.DictReader(open('gates.csv')))
fig,axs=plt.subplots(2,2,figsize=(11.5,7.2),sharex=True,sharey=True)
fig.subplots_adjust(top=.78,left=.09,right=.97,bottom=.15,wspace=.14,hspace=.29)
arms=['ON','OC','PN','PC']
cols=['#14736d','#a8431d','#14736d','#a8431d']
for ax,p,name in zip(axs.flat,['wire','bill','abstract','kube'],['Reuters','BillSum','Europe PMC','Kubernetes']):
 ax.axhline(0,c='#67788c',lw=1)
 for j,(arm,c) in enumerate(zip(arms,cols)):
  rows=[z for z in r if z['panel']==p and z['arm']==arm and z['test'].isdigit()]
  assert len(rows)==4
  x=np.array([int(z['test']) for z in rows])+(j-1.5)*9
  y,lo,hi=np.array([[float(z[t])*1000 for z in rows] for t in ['gain','low','high']])
  ax.plot(x,y,color=c,lw=1.4,ls='--' if j>=2 else '-')
  ax.vlines(x,lo,hi,color=c,lw=1.4,alpha=.72)
  for k,z in enumerate(rows):
   ax.scatter(x[k],y[k],s=33,edgecolors=c,facecolors='white' if z['sign']=='0' else c,marker='D' if j>=2 else 'o',zorder=4)
 ax.set_xticks([32,128,256,512]);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7)
 ax.set_title(name,loc='left',weight='bold',size=13)
fig.text(.04,.925,'When did keeping the learned bends improve prediction?',size=18,weight='bold',color='#162f49')
fig.text(.04,.858,'Original training',color=cols[0],size=12)
fig.text(.24,.858,'Centered training',color=cols[1],size=12)
fig.text(.47,.858,'●  Random perpendicular     ◆  Diagonal',size=12)
fig.text(.04,.055,'Updates  ·  Millinats saved per token over an affine fit  ·  Open symbols are unresolved  ·  Points offset for clarity',size=10.8)
fig.savefig('time.png',dpi=165)
