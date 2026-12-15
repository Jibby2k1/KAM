import matplotlib.pyplot as plt,numpy as np,csv
ink,teal,rust='#1c374c','#067d71','#b34a25'
fig,axes=plt.subplots(1,3,figsize=(12,5.2),gridspec_kw={'width_ratios':[1,1,1.35]})
fig.subplots_adjust(left=.042,right=.977,wspace=.37,top=.73,bottom=.25)
fig.text(.045,.906,'Different angles, identical attention scores',weight='bold',size=19,color=ink)
fig.text(.045,.812,'Change the query coordinates and compensate in the keys. Holding the offsets fixed can make the change much harder to compute.',size=10.8)
u=np.array([.8,1.]);k=np.array([1.,.5])
for i,ax in enumerate(axes[:2]):
 A=np.array([[1.,i*.8],[0.,1.]])
 for x in np.arange(-4,5)*.5:
  for y in (np.array([[x,x],[-3,3]]),np.array([[-3,3],[x,x]])):ax.plot(*(A@y),color='#dbe5e8',lw=.7,zorder=0)
 a=A@u;b=np.linalg.solve(A.T,k)
 ax.set_xlim(-.35,2.06);ax.set_ylim(-.8,1.61);ax.set_aspect('equal')
 for z,c,s in [(a,teal,'Query'),(b,rust,'Key')]:
  ax.annotate('',xy=z,xytext=(0,0),arrowprops=dict(arrowstyle='->',lw=2.5,color=c))
  ax.text(z[0]-.18,z[1]+(.13 if s=='Query' else -.25),s,color=c,weight='bold')
 ax.axis('off');ax.set_title(['Original coordinates','After a shear'][i],weight='bold',size=12,color=ink)
 ax.text(.5,-.09,f'Score   {a@b:.2f}',transform=ax.transAxes,ha='center',weight='bold',color=ink)
ax=axes[2]
r=list(csv.DictReader(open('conditioning.csv')))
for m,c,s in [('basis',teal,'Directions fixed'),('fixed',rust,'Offsets fixed too')]:
 d=np.array([float(z[m]) for z in r])
 assert len(d)==3072
 ax.plot(d,100*(1-np.arange(len(d))/len(d)),color=c,lw=2.2,label=s)
ax.set_xscale('log');ax.set_yscale('log');ax.set_ylabel('Planes at or above (%)');ax.set_xlabel('Condition number');ax.legend(frameon=False,fontsize=9)
ax.spines[['top','right']].set_visible(False);ax.set_title('3,072 uncentered planes',weight='bold',size=12,color=ink)
fig.text(.045,.061,'Left and center illustrate the algebra. Right uses trained projections at update 512 rewritten in the frame of update 128.',size=10)
fig.savefig('frame.png',dpi=170)
