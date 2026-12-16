from engine import *
import csv
P=np.load('p.npy')
names=['separate','shared','carry','never','true_prior']
R=[];diff=[]
for j in range(6):
 a=[.25,2.][j%2];mode=j//2
 x,k=paths(460+j,2048,a,mode)
 z=compute(x);d=[]
 for seed,p in enumerate(P):
  v=[]
  for name,b in zip(names,np.vstack([p,[1,0,0],[.7,.24,.06]])):
   mat=score(z,b)
   ch=np.arange(64)[None,:]>=k[:,None]
   post=((mat*ch).sum(1)/ch.sum(1)).mean() if mode else ''
   R.append([a,mode,341+seed,name,mat.mean(),np.exp(mat.mean()),post])
   v.append(mat.mean(1))
  d.append(np.array(v))
 diff.append(d)
 print(j,np.array(d).mean((0,2)))
with open('synthetic.csv','w') as f:
 w=csv.writer(f);w.writerow('alpha mode seed model nll ppl post'.split());w.writerows(R)
D=np.array(diff)
g=D[:,:,1]-D[:,:,0]
rng=np.random.default_rng(552)
boot=np.stack([np.concatenate([r[rng.integers(len(r),size=(100,len(r)))].mean(1) for _ in range(100)]) for r in g.mean(1)])
for weights in [[.35,.35,.12,.12,.03,.03],[1,0,0,0,0,0],[0,1,0,0,0,0],[.35,.35,.03,.03,.12,.12]]:
 w=np.array(weights)
 print(weights,'loss',w@D.mean((1,3)),'shared-minus-separate',w@g.mean(2),'interval',np.quantile(w@boot,[.025/3,1-.025/3]))
