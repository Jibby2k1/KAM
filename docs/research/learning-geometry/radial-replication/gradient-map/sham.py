from analyze import *
rng=np.random.default_rng(49114)
draw=lambda n:rng.multinomial(n,[1/n]*n,180000)/n
sw=draw(9);bw=[draw(8) for i in sources]
rows=[];delete=[]
for m in models:
 vals=[]
 for seed in range(46101,46110):
  with np.load(f'receipts/{m}-{seed}-C.npz') as f:
   u=f['map2048'][:,0,:10,:,0]*1000
   vals.append(u[:,:5]-u[:,5:])
 delta=np.stack(vals)
 def effects(ix):
  a=np.stack([delta[:,j,j] for j in ix],1)
  b=np.stack([delta[:,j,[k for k in ix if k!=j]].mean(1) for j in ix],1)
  return a,b,a-b
 keys=['same','cross','gap']
 for key,x in zip(keys,effects(range(5))):
  result=sum(np.einsum('ij,ij->i',sw,bw[j]@x[:,j].T) for j in range(5))/5
  lo,hi=np.quantile(result,[.025/6,1-.025/6])
  rows.append(dict(model=m,contrast=key,estimate=x.mean(),lo=lo,hi=hi,wins=sum(x.mean((1,2))>0)))
 for i,k in enumerate(sources):
  delete.append(dict(model=m,omit=k,**dict(zip(keys,[x.mean() for x in effects([j for j in range(5) if i!=j])]))))
save('sham',rows);save('deletion',delete)
