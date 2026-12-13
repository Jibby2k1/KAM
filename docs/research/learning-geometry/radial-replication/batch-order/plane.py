"""Isometric head contrasts. Schedules retain their physical head labels."""
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
r=list(csv.DictReader(open('heads.csv')))
m=list(csv.DictReader(open('starts.csv')))
assert len(r)==576
H=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
np.testing.assert_allclose(H.T@H,np.eye(3)-1/3,atol=1e-14)
def plane(a,k):
 t=np.full((12,2,2,3),np.nan)
 for z in r:
  if z['layer']=='2' and z['arch']==a:
   i=tuple(int(z[l]) for l in ['start','prefix','suffix','head'])
   assert np.isnan(t[i])
   t[i]=float(z[k])
 assert np.isfinite(t).all()
 return t@H.T
fig,axs=plt.subplots(4,12,figsize=(14,7))
fig.subplots_adjust(left=.13,right=.985,top=.78,bottom=.20,wspace=.03,hspace=.08)
dark='#132C40';teal='#037265';rust='#c45421'
fig.text(.028,.93,'How much does the order of intact batches change a head’s role?',fontsize=20,weight='bold',color=dark)
fig.text(.028,.865,'Each column starts from the same weights within a scorer. Each dot is one training schedule after a shared second pass.',fontsize=12,color=dark)
for i,(a,key,metric) in enumerate([('dot','remote_2048','remote'),('radial','remote_2048','remote'),('dot','cal','cal'),('radial','cal','cal')]):
 t=plane(a,key)
 positions=t-t.mean(axis=(1,2),keepdims=True)
 s=max(np.max(abs(plane(b,key)-plane(b,key).mean(axis=(1,2),keepdims=True))) for b in ['dot','radial'])*1.1
 if metric=='remote':
  h=plane(a,'remote_128')
  np.testing.assert_array_equal(h[:,:,0],h[:,:,1])
 for j,ax in enumerate(axs[i]):
  ax.set(xlim=(-s,s),ylim=(-s,s),xticks=[],yticks=[])
  ax.set_aspect('equal');ax.set_facecolor('#f3f6f8')
  ax.spines[:].set_visible(False)
  if i==0:ax.set_title(str(j+1),size=10,color=dark)
  if j==0:ax.set_ylabel(('Attention' if i<2 else 'Loss cost')+'\n'+a,rotation=0,ha='right',va='center',labelpad=12,weight='bold',color=dark)
  values=[z for z in m if z['arch']==a and z['metric']==metric and int(z['start'])==j and z['layer']=='2']
  assert len(values)==1
  for axis,field,col in [(0,'early_plugin',teal),(1,'late_plugin',rust)]:
   edges=positions[j].swapaxes(axis,0)
   energy=np.sum((edges[1]-edges[0])**2)/6
   assert abs(energy-float(values[0][field]))<1e-13
   for k in range(2):
    ax.plot(*edges[:,k].T,c=col,lw=2,zorder=3+axis*4)
  ax.scatter(*positions[j].reshape(4,2).T,c=dark,s=4,zorder=5)
 e,l=[np.mean([float(z[k]) for z in m if z['arch']==a and z['metric']==metric and z['layer']=='2']) for k in ['early','late']]
 print(a,metric,e,l,e-l)
fig.legend([Line2D([0],[0],color=c,lw=3) for c in (teal,rust)],['Change only the first 128 batches','Change only the next 896 batches'],loc='lower left',bbox_to_anchor=(.02,.103),ncol=2,frameon=False,fontsize=12)
fig.text(.028,.078,'Distance measures a change in relative roles across three layer-two heads. The axes keep all centered information. Each metric has its own scale.',color=dark,size=10)
fig.text(.028,.038,'Attention uses eight development windows. Loss cost measures the effect of restricting each head to recent tokens on 1,024 reports. Short orange edges can overlap.',color=dark,size=10)
fig.savefig('plane.png',dpi=160)
