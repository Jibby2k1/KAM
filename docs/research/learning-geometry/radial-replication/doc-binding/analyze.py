import numpy as np
r=np.load('aggregate.npz')
f=r['fits'];n=r['n']
x=f[:,:,:,:,-1,:][...,[2,3]]
g=r['groups'][:,:,-1,:][...,[2,3]]
s=x.mean((0,2));m=s.mean(0)
np.testing.assert_allclose(m,g.sum(0)/n.sum(),atol=1e-10)
rng=np.random.default_rng(51832)
i=rng.integers(len(n),size=(20000,len(n)))
docs=g[i].sum(1)/n[i].sum(1)[:,None,None]
starts=s[rng.integers(9,size=(20000,9))].mean(1)
lo=np.array([np.quantile(a,.05/8,axis=0) for a in [docs,starts]])
wins=(s>0).sum(0)
print('relevant, sham, excess, complete, respond, accuracy, loss')
print(f.mean((0,1,2)).round(7))
print('final by block/order',r['positions'][:,-1].round(5))
print('wins',wins,'bounds',lo)
print('pass',(m>[.01,.05])&(wins>=8)&(lo>0).all(0)&(x.mean((1,2))>0).all(0)&(x.mean((0,1))>0).all(0))
