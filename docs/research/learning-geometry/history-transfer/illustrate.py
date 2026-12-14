import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np,torch as t
from finite import projection
t.set_num_threads(1)
x=t.tensor([1.6,.5,-1.],dtype=t.float64)
z=t.tensor([-.9,.8,.1],dtype=t.float64)
u=t.linspace(0,1.6,161,dtype=t.float64)[:,None];w=x+u*z
beta,total,rem,scale,err,boundary=projection(x.expand_as(w),w).numpy().T
assert not boundary.any() and abs(err).max()<1e-9
p=x.softmax(-1);xc=x-(x*p).sum();zc=z-(p*z).sum()
local=float((xc*zc*p).sum()/(p*xc**2).sum())
v=np.array([[.5,np.sqrt(.75)],[1,0],[0,0]])
def xy(a):return (a.softmax(-1).numpy()@v).T
navy='#172940';teal='#007b74';rust='#c4522c';grey='#617385'
plt.rcParams.update({'font.size':11,'text.color':navy,'axes.labelcolor':navy,'axes.titleweight':'bold','axes.titlecolor':navy,'axes.spines.top':False,'axes.spines.right':False})
fig,(ax,b)=plt.subplots(1,2,figsize=(11,5.4),gridspec_kw={'width_ratios':[1.05,1]})
fig.subplots_adjust(left=.04,bottom=.22,right=.96,top=.78,wspace=.24)
fig.text(.04,.92,'How far can confidence alone move a prediction?',fontsize=19,weight='bold')
fig.text(.04,.85,'Three-token illustration  /  constructed example, no model scores',color=grey)
ax.set_aspect('equal');ax.axis('off')
ax.plot(*v[[0,1,2,0]].T,color='#c3d0d6')
for label,(a,c) in zip('ABC',v):ax.text(a,c+(.04 if c else -.06),label,ha='center',weight='bold')
ax.plot(*xy(t.linspace(0,5,200)[:,None]*x),color=teal,lw=3)
ax.plot(*xy(w),color=rust,lw=3)
pt=xy(w[100]);q=xy(x*beta[100])
ax.plot(*np.stack([pt,q]).T,'--',color=grey)
for a,label,offset,color in [(xy(x),'Start',(-45,0),navy),(pt,'Changed',(8,-3),rust),(q,'Best scale',(-80,0),teal)]:
 ax.scatter(*a,s=55,color=color,zorder=5);ax.annotate(label,a,xytext=offset,textcoords='offset points',color=color,weight='bold')
b.plot(u,beta,color=teal,lw=3,label='Exact KL fit')
b.plot(u,1+local*u,'--',color=navy,lw=2,label='Local Fisher estimate')
b.set(xlabel='Size of logit change',ylabel='Inverse temperature',xlim=(0,1.6))
b.grid(axis='y',alpha=.2);b.legend(frameon=False)
fig.text(.04,.045,'The teal curve preserves token order. The orange path changes it. The dashed line on the right uses only the initial geometry.',fontsize=10)
fig.savefig('illustration.png',dpi=180)
print('unit change',beta[100],1+local,total[100],rem[100],scale[100])
