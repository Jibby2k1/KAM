from motion import *
def joint(x,ids):
 d=(x[:,1:]-x[:,:-1])%16
 cells=x[:,:-1]*16+d
 return np.mean([np.bincount(cells[ids==i].flatten(),minlength=256).reshape(16,16)/cells[ids==i].size for i in np.unique(ids)],0)
def info(p):
 prod=p.sum(0)[None,:]*p.sum(1)[:,None]
 idx=p>0
 v=np.sum(p[idx]*np.log(p[idx]/prod[idx]))
 r=p/p.sum(1,keepdims=True)
 col=np.broadcast_to(p.sum(0),p.shape)
 diff=(p[idx]*(np.log(r[idx])-np.log(col[idx]))).sum()
 assert abs(v-diff)<1e-12
 return v
E=np.load('motionfit.npz')['edges']
for name in ['train','test']:
 raw,ids=load(name);x=encode(raw,E)
 p=joint(x,ids);print(name,'empirical nats',info(p))
 if name=='train':
  q=p/p.sum(1,keepdims=True);m=p.sum(0)
 else:
  assert q.min()>0
  print('train fitted penalty',np.sum(p*np.log(q/m)))
  print('test leave one subject', [round(info(joint(x[ids!=i],ids[ids!=i])),4) for i in np.unique(ids)])
