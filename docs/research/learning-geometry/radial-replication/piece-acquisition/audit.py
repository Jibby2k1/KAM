import numpy as np, csv, hashlib,json
from pathlib import Path
from math import isclose
def read(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
def chk(a,b):assert isclose(float(a),float(b),abs_tol=2e-12,rel_tol=1e-12),(a,b)
def checkall():
 records=read('scores');limits=read('intervals')
 assert len(records)==16 and len(limits)==8
 old=Path('../xpiecelearn-v1')
 exp=json.loads((old/'expected.json').read_text())
 groups={}
 for k,model in enumerate(['dot','radial']):
  for seed in range(31501,31510):
   name=f'pair{2*k}_{seed}'
   f=Path('receipts')/(name+'.npz')
   assert hashlib.sha256(f.read_bytes()).hexdigest()==Path(str(f)+'.sha256').read_text().split()[0]
   with np.load(f) as z,np.load(old/'receipts'/f.name) as prior:
    assert len(z.files)==24
    hashes=[]
    for rule in (2,3):
     for a in ('F','M0','M1','A'):
      trace=z[f'hash{a}{rule}']
      assert trace[0]==exp[name][rule][0] and len(trace)==9
      hashes.append(trace[5])
      if a=='F':assert list(trace)==exp[name][rule]
      for j,p in enumerate(['XSum','arXiv']):
       s=z[f's{a}{rule}{j}']
       assert s.shape==(2,2,64,2) and np.isfinite(s).all()
       assert (s[...,1]%1==0).all() and (s[...,1]<=1200).all() and (s>=0).all()
       if a=='F':np.testing.assert_array_equal(s[...,0],prior[f'e6_{j}'][rule-2,rule-2].sum(-1))
       groups.setdefault((model,p,a,rule),[]).append(s)
    assert len(set(hashes))==8
 print('144 distinct-within-pair trained states, 36 reference traces and 18432 exact block sums')
 G={}
 for r in records:
  key=(r['model'],r['panel'],r['arm'])
  for i,c in enumerate('CD'):
   v=np.stack(groups[key+(2+i,)])
   native=v[:,i,i].sum(axis=(0,1))/(9*76800)
   chk(native[0],r[c+'_NLL']);chk(native[1],r[c+'_accuracy']);chk(np.exp(native[0]),r[c+'_PPL'])
   P=(v[:,:,1,:,0].sum(1)-v[:,:,0,:,0].sum(1))/2400
   chk(P.mean(),r['preference_'+c])
   G[key]=G.get(key,0)+(-1)**i*P
  chk(G[key].mean(),r['gap'])
  chk(float(r['D_NLL'])-float(r['C_NLL']),r['D_minus_C'])
 print('All 16 ordinary score rows verified')
 rng=np.random.default_rng(918221)
 diffs=[]
 for r in limits:
  pair=(r['model'],r['panel'])
  diffs.append(G[pair+(r['contrast'][0],)]-(G[pair+('M0',)]+G[pair+('M1',)])/2)
 boot=[]
 for _ in range(100):
  w=rng.multinomial(9,[1/9]*9,size=1000)
  v=rng.multinomial(64,[1/64]*64,size=1000)
  joint=(w[:,:,None]*v[:,None,:]).reshape(1000,-1)
  boot.append(joint@np.reshape(diffs,(8,-1)).T/576)
 b=np.sort(np.vstack(boot),axis=0)
 for i,(r,d) in enumerate(zip(limits,diffs)):
  chk(r['mean'],d.mean());chk(r['favorable'],sum(d.sum(1)>0))
  for key,q in [('lo',.003125),('hi',.996875)]:
   j=int(99999*q);f=99999*q-j
   chk(r[key],(1-f)*b[j,i]+f*b[j+1,i])
 print('Independent bootstrap reduction and eight intervals passed')
if __name__=='__main__':checkall()
