import csv
from replay import *
from infer_gate import MODELS
def save(n,rows):
 with open(n+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
def pool(x):
 return np.stack([x[:1024].mean(0),.5*(x[1024:1281].mean(0)+x[1281:].mean(0))])
moves=[];timeline=[];effects=[]
for i in range(24):
 *models,c=names(i)
 with read(Path('receipts')/c) as z:
  swapped=z['scores']
  for k,f in enumerate(models[2:]):
   with read(Path('receipts')/f) as data:
    key=dict(seed=49201+i%6,order=i//6,arch=MODELS[k+4])
    values=np.tanh(data['scales'].astype(float))
    gradients=data['grads'].astype(float)
    for t,j in enumerate(steps):
     n=steps[t-1] if t else 0
     for h in range(6):
      g=gradients[n:j,h]
      moves.append(dict(**key,step=j,layer=h//3+1,head=h%3+1,coefficient=values[t,h],mean_abs_grad=np.abs(g).mean() if t else '',coherence=abs(g.sum())/max(1e-30,np.abs(g).sum()) if t else '',aligned=int((values[t,h]-values[t-1,h])*g.sum()<0) if t else ''))
     a=pool(data['score'+str(j)][:,[1,3]])
     for p,panel in enumerate(['grants','meetings']):
      timeline.append(dict(**key,panel=panel,step=j,cal=a[p,0],logrank=a[p,1]))
    change=pool(z['zero'+str(k)])-a
    swap=pool((swapped[k,1:,:,:,:2].mean(0)-swapped[k,0,:,:,:2]).mean(1))
    for p,panel in enumerate(['grants','meetings']):
     effects.append(dict(**key,panel=panel,zero_loss=change[p,0],zero_rank=change[p,1],swap_loss=swap[p,0],swap_rank=swap[p,1]))
save('gradients',moves);save('trajectory',timeline);save('interventions',effects)
for k in MODELS[4:]:
 for p in ['grants','meetings']:
  s=[row for row in effects if row['arch']==k and row['panel']==p]
  print(k,p,'zero, swap mnat', [round(1000*np.mean([r[x] for r in s]),4) for x in ('zero_loss','swap_loss')])
 for l in [1,2]:
  s=[row for row in moves if row['arch']==k and row['layer']==l and row['step']==2048]
  print(k,l,'final mean, min, max, last interval coherence, abs grad',*(round(x,7) for x in [np.mean([r['coefficient'] for r in s]),min(r['coefficient'] for r in s),max(r['coefficient'] for r in s),np.mean([r['coherence'] for r in s]),np.mean([r['mean_abs_grad'] for r in s])]))
