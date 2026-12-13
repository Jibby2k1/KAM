"""Training-only entropy of the teacher and actual mixed target, in nats."""
import csv
from types import SimpleNamespace
import numpy as np
import torch
from teacher import V, marginal, distribution, build
from perm import ROOT,get_inputs,sha
torch.set_num_threads(1)
assert __debug__
manifest={k:h for h,k in (line.split() for line in (ROOT/'RUN.sha256').read_text().splitlines())}
x,f=get_inputs()
w=np.concatenate([np.load(ROOT.parent/'xradial-scale-v1'/(s+'fit.npy')) for s in ['news','med']]).astype(np.int64)
for name in ('perm.npy','fold.npy','teacher.py','prior.py'):
    assert sha(ROOT/name)==manifest[name]
p=np.load(ROOT/'perm.npy')
np.testing.assert_array_equal(w[:,:-1],x)
np.testing.assert_array_equal(f,np.load(ROOT/'fold.npy'))
assert p.shape==x.shape and p.min()>=0 and p.max()<V
g=marginal(w,f)
result={}
def entropy_part(a):return -a*np.log(a)
for fold in range(4):
    base=build(w[f!=fold],2)['base']
    bank=SimpleNamespace(freq=torch.tensor(g[fold:fold+1]),data={'base':torch.tensor(base[None])})
    idx=torch.arange(V)[None]
    b=torch.zeros(1,dtype=torch.long)
    saved=None
    for arm in 'UGCP':
        table=distribution(bank,idx,b,idx,arm)[0].double().numpy()
        table/=table.sum(1,keepdims=True)
        assert table.min()>0
        if arm=='C':saved=table
        if arm=='P':np.testing.assert_array_equal(saved,table)
        h=entropy_part(table).sum(1)
        for i,s in enumerate(['news','med']):
            d=(f==fold)&(np.arange(len(f))//16384==i)
            r=(p if arm=='P' else x)[d].ravel()
            if arm=='P':np.testing.assert_array_equal(np.bincount(r),np.bincount(x[d].ravel()))
            y=w[d,1:].ravel()
            a=table[r,y]
            pure=h[r]
            mix=.1*pure-.1*np.log(.1)-entropy_part(.1*a)+entropy_part(.9+.1*a)
            direct=.1*table[r[:48]]
            direct[np.arange(48),y[:48]]+=.9
            np.testing.assert_allclose(mix[:48],entropy_part(direct).sum(1),atol=1e-12,rtol=0)
            row=np.array([len(y),pure.sum(),a.sum(),-np.log(a).sum(),mix.sum(),(.9+.1*a).sum()])
            for key in ((s,fold,arm),(s,'all',arm),('both','all',arm)):
                result[key]=result.get(key,0)+row
fields='source fold arm targets entropy_nats true_mass nll_nats mixed_entropy_nats mixed_true_mass'.split()
with (ROOT/'teacher_stats.csv').open('w',newline='') as fp:
    writer=csv.writer(fp,lineterminator='\n')
    writer.writerow(fields)
    for (s,j,a),v in result.items():
        if a=='P':np.testing.assert_allclose(v[1]/v[0],result[s,j,'C'][1]/v[0],atol=1e-13,rtol=0)
        if s=='both':assert v[0]==4915200
        writer.writerow([s,j,a,int(v[0])]+[f'{z/v[0]:.12f}' for z in v[1:]])
