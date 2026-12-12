from reader import *
ref=np.load('reference.npz')
v=np.stack([ref[n] for n in names])
mask=v[:,:,0]>0
den=mask.sum(1)
assert np.all(den>0)
rng=np.random.default_rng(87113)
freq=[]
for _ in names:
 c=[]
 for j in range(24):
  ix=rng.integers(768,size=(500,768))+np.arange(500)[:,None]*768
  c.append(np.bincount(ix.ravel(),minlength=500*768).reshape(500,768).astype(np.int16))
 freq.append(np.vstack(c))
def stat(delta,units,primary=True):
 # seeds x panels x rows
 num=delta.mean(0).reshape(4,768,4).sum(2)
 u=units.reshape(4,768,4).sum(2)
 per=delta.sum(2)/units.sum(1)
 point=per.mean()
 boot=sum((f@d)/(f@b.astype(float)) for f,d,b in zip(freq,num,u))/4
 alpha=.025/6 if primary else .025
 return dict(mean=point,seeds=per.mean(1).tolist(),panels=per.mean(0).tolist(),interval=np.quantile(boot,[alpha,1-alpha]).tolist())
def leakfree(p):
 assert np.all((p>0)&(p<=1))
 return -np.log2(p)
def absolute(cost,u):
 return float((cost.sum(-1)/u.sum(-1)).mean())
def stats(p):
 raw=leakfree(p)
 mix=leakfree(.7*p+.3*v[:,:,1]);sham=leakfree(.7*p+.3*v[:,:,2])
 return dict(all=raw.mean(),repeat=absolute(raw*mask,mask),mix=absolute(mix*mask,mask),overRaw=stat((raw-mix)*mask,mask,False),overSham=stat((sham-mix)*mask,mask,False))
out={}
for k in 'WSF':
 res=out[k]={}
 fs=[np.load('receipts/'+k+str(j)+'.npz') for j in range(8711,8714)]
 sizes=np.stack([np.load(k+n+'.npz')['size'][:,1] for n in names])
 prob={};cost={}
 for arm in ['dot','radial','silu']:
  traj=[]
  for age in [0,128,512]:
   a=np.stack([f[arm+str(age)] for f in fs])
   p=a[:,:,:,0]
   traj.append(absolute(leakfree(p)*mask,mask))
  prob[arm]=p
  cost[arm]=a[:,:,:,1]/np.log(2)
  assert np.all(cost[arm]>0)
  res[arm]=dict(**stats(p),trajectory=traj,bpb=absolute(cost[arm],sizes))
  if arm!='dot':
   res[arm]['repeatGain']=stat(np.log2(p/prob['dot'])*mask,mask,arm=='radial')
   res[arm]['nativeGain']=stat(cost['dot']-cost[arm],sizes,arm=='radial')
 res['count']=stats(ref[k][None])
 print(k,[(q,round(res[q]['repeat'],4),round(res[q]['mix'],4)) for q in prob.keys()|{'count'}],res['radial']['repeatGain'],res['radial']['nativeGain'],flush=True)
for seed in range(8711,8714):
 logs=[json.load(open('receipts/'+k+str(seed)+'.json')) for k in 'WSF']
 assert len({v[0] for l in logs for v in l['hashes'].values()})==1
Path('summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
