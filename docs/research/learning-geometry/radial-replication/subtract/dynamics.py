import csv
from replay import *
def write(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
out=[];curve=[]
for i in range(24):
 for j,path in enumerate(names(i)):
  with read(Path('receipts')/path) as z:
   key=dict(seed=49811+i%6,order=i//6,arch=path.split('-')[0])
   for k,step in enumerate(steps):
    d=z[f'score{step}']
    curve.append(dict(**key,step=step,cal=d[:,1].mean(),logrank=d[:,3].mean(),dev=z[f'dev{step}'][2]))
    if j<2:continue
    counts=z[f'geometry{step}'].reshape(6,5)
    for h in range(6):
     a=z['scales'][:,h].astype(float)
     g=z['grads'][steps[k-1]:step,h].astype(float) if k else None
     share,mass,move,separation,w=counts[h]
     signed=j in (2,3)
     assert 0<=share<=1 and 0<=mass<=share and move>=0
     out.append(dict(**key,step=step,layer=h//3+1,head=h%3+1,parameter=a[k],coefficient=np.tanh(a[k]) if j<6 else '',base_self=w,negative_share=share if signed else '',negative_mass=mass if signed else '',clamp_distance=move if signed else '',self_to_local=separation,aligned=int((a[k]-a[k-1])*g.sum()<0) if k else '',coherence=abs(g.sum())/max(np.abs(g).sum(),1e-30) if k else ''))
write('geometry',out);write('curve',curve)
for a in ('sdot','sradial'):
 for l in (1,2):
  for step in (128,512,2048):
   r=[u for u in out if u['layer']==l and u['arch']==a and u['step']==step]
   print(a,l,step,'c,w,share,mass,move',*[round(float(np.mean([u[key] for u in r])),6) for key in ('coefficient','base_self','negative_share','negative_mass','clamp_distance')])
