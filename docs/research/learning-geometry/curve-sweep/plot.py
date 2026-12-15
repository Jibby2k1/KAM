import numpy as np,matplotlib.pyplot as plt,csv
z=next(csv.DictReader(open('example.csv')))
a,b=[np.array([float(z[k]) for k in s]) for s in ('xyb','XYB')]
def root(u):return np.arctan2(u[1],u[0])+np.arccos(-u[2])
t0,t1=sorted(map(root,[a,b]))
fig,axs=plt.subplots(1,3,figsize=(12,4.9),gridspec_kw={'width_ratios':[1,1.18,1]})
fig.subplots_adjust(top=.73,bottom=.23,left=.04,right=.97,wspace=.38)
teal='#087971';rust='#c45322';ink='#18384a'
fig.text(.04,.9,'How far did the boundary move?',color=ink,weight='bold',size=19)
fig.text(.04,.815,'One learned bend, seen from two distances. The shaded region is where the old and new rules disagree on the sign.',size=11)
ax=axs[0];ax.axis('off');ax.set_aspect('equal')
t=np.linspace(0,2*np.pi,900)
ax.plot(np.cos(t),np.sin(t),color=ink)
for g,c,style in [(a,teal,'-'),(b,rust,'--')]:
 x=np.linspace(-1,1,500)
 y=(-g[2]-g[0]*x)/g[1]
 ax.plot(x,y,style,c=c,lw=2)
ax.scatter([np.cos(t0)],[np.sin(t0)],s=400,facecolors='none',edgecolors=ink)
ax.set_title('Unit circle',weight='bold',color=ink)
ax=axs[1]
t=np.linspace(t0-.037,t1+.037,600)
x=np.stack([np.cos(t),np.sin(t),np.ones_like(t)])
u,v=a@x,b@x
theta=np.rad2deg(t)
ax.axvspan(*np.rad2deg([t0,t1]),color='#fbe4c0')
ax.plot(theta,abs(u),c=teal,label='128')
ax.plot(theta,abs(v),'--',c=rust,label='512',lw=2)
ax.legend(frameon=False,ncol=2,loc='upper center');ax.set_ylim(0,.078)
ax.set_title('One crossing, magnified',weight='bold',color=ink)
ax.set_xlabel('Probe angle (degrees)');ax.set_ylabel('Feature value')
d=list(csv.DictReader(open('summary.csv')))
ax=axs[2]
for j,r in enumerate(['0.5','1','2']):
 y=[float(m['exact'])*100 for m in d if m['radius']==r and m['points']=='1024']
 ax.scatter(np.arange(8)*.035+j-.12,y,s=25,color=teal)
ax.set_ylim(0,1.35);ax.set_xlim(-.4,2.4);ax.set_xticks([0,1,2],['0.5','1','2'])
ax.set_xlabel('Probe radius');ax.set_ylabel('Circle changing sides (%)')
ax.set_title('All eight block means',weight='bold',color=ink)
for ax in axs[1:]:ax.spines[['right','top']].set_visible(False)
fig.text(.04,.036,'Left and center use the median crossing fraction example. Right shows both blocks across four variants, each averaged over 16 starts.',size=10)
fig.savefig('sweep.png',dpi=165)
