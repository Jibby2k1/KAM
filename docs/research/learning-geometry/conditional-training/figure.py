"""Two absent tokens and total group mass 1/2. No learned observations."""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
mpl.rcParams['svg.hashsalt']='km-absent-geometry-1'
mpl.rcParams['svg.fonttype']='none'
p=np.array([.75,.25]); d=np.array([.25,-.25]); u=d-(p@d)/(p@p)*p
assert abs(p@u)<1e-14
t=np.linspace(-2,2,401)
x=np.log(.5*p)
v=t[:,None]*d
fix=v-(np.logaddexp.reduce(x+v,axis=1)-np.logaddexp.reduce(x))[:,None]
paths=[v,t[:,None]*u,fix]
mass=lambda a:(lambda r:r/(r+.5))(np.exp(x+a).sum(1))
np.testing.assert_allclose(mass(fix),.5,rtol=0,atol=5e-16)
np.testing.assert_allclose(fix[:,0]-fix[:,1],v[:,0]-v[:,1],atol=1e-15)
assert np.all(np.delete(mass(paths[1]),200)>.5)
ink='#142e49'
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.5))
fig.subplots_adjust(top=.73,bottom=.25,left=.09,right=.95,wspace=.28)
fig.text(.055,.89,'Keeping the chance of a new token fixed',weight='bold',size=20,color=ink)
fig.text(.055,.804,'Two possible new tokens with conditional probabilities 75% and 25%. Their combined probability starts at 50%.',color=ink,size=11)
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.tick_params(length=0,color=ink,labelcolor=ink,pad=7)
 ax.grid(color='#dce5ed');ax.set_axisbelow(True)
for i,(path,c,label) in enumerate(zip(paths,['#b94d20','#476ab2','#008271'],['Zero sum','Euclidean projection','Exact log normalization'])):
 a.plot(*path.T,color=c,lw=2.5,label=label)
 a.scatter(*path[-1],s=35,color=c,zorder=4)
 b.plot(t,100*mass(path),lw=2.5,color=c)
a.scatter(0,0,s=30,color=ink,zorder=5);b.scatter(0,50,s=30,color=ink,zorder=5)
a.set(xlabel='Change to first logit',ylabel='Change to second logit')
b.set(xlabel='Step multiplier',ylabel='Combined probability (%)')
a.set_title('Logit edits',weight='bold',loc='left',color=ink)
b.set_title('Probability of a new token',weight='bold',loc='left',color=ink)
fig.legend(*a.get_legend_handles_labels(),ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,.073))
fig.text(.095,.034,'Synthetic example. Markers at left show the final step. The projected line touches the constant-mass curve at the origin.',color=ink,size=10)
for f in ['png','svg']:fig.savefig('geometry.'+f,dpi=180,metadata={'Date':None} if f=='svg' else {})
