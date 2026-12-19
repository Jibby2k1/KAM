from common import *
from six import six
def nll(z,p):return np.maximum(z,0)-z*p+np.log1p(np.exp(-abs(z)))
def scores():
 verify('RELEASE.sha')
 rows=[]
 for j in blocks:
  train=panel(j,0)
  theta=np.load(f'fits/{j}.npz')['theta']
  coef=np.load(f'cal/{j}.npz')['coeff']
  for phase,r in [('reversed',.125),('familiar',.875)]:
   X,Y,P,J,T=panel(j,2,r)
   p=P[:,None,None,:];y=Y[:,None,None,:]
   rare=X[:,2]!=X[:,0]*X[:,1]
   assert rare.any()
   for i,step in enumerate(steps):
    def get(x):
     z=six(forecast)(theta[i:i+1],train,x)[0]
     return z,z*coef[i,...,0,None]+coef[i,...,1,None]
    raw,z=get(X)
    cost=nll(z,p)
    vals=dict(nll=cost,raw=nll(raw,p),sample=nll(z,y),rare=cost[...,rare],
     mse=(prob(z)-p)**2,acc=.5+np.sign(z)*(p-.5),key=.5+.5*np.sign(z)*np.sign(p-.5))
    for name,index in [('flipA',0),('flipN',-1)]:
     edit=X.copy();edit[:,index]*=-1
     vals[name]=nll(get(edit)[1],p)
    for w,world in enumerate(worlds):
     for a,arm in enumerate(allnames):
      v={k:float(x[w,:,a].mean()) for k,x in vals.items()}
      if world=='null':v['key']=''
      rows.append(dict(block=j,step=step,shift=phase,world=world,arm=arm,nrare=rare.sum(),**v))
 write('observed.csv',rows)
 seal('SCORED.sha',['RELEASE.sha','observed.csv'])
def reduce():
 verify('SCORED.sha')
 with open('observed.csv') as f:rows=list(csv.DictReader(f))
 grouped={}
 for r in rows:
  k=tuple(r[field] for field in ['step','shift','world','arm'])
  grouped.setdefault(k,[]).append(r)
 assert all([int(x['block']) for x in v]==list(blocks) for v in grouped.values())
 def vec(key,field):return np.array([float(r[field]) for r in grouped[key]])
 summary=[]
 for key in grouped:
  d=dict(zip(['step','shift','world','arm'],key))
  for f in list(rows[0])[5:]:
   d[f]=vec(key,f).mean() if grouped[key][0][f] else ''
  d['ppl']=np.exp(d['nll'])
  summary.append(d)
 write('summary.csv',summary)
 rng=np.random.default_rng(769911)
 W=rng.multinomial(24,np.ones(24)/24,size=60000)/24
 tests=[]
 def test(w,s,view,arm,kind,field='nll'):
  def val(a):return vec((str(s),view,w,a),field)
  v=val(arm)-val('BW')
  if kind=='safety':v=-v
  lo,hi=np.quantile(W@v,[.025/26,1-.025/26])
  bar=.01 if kind=='early' else .005
  ok=hi<bar if kind=='safety' else max(abs(lo),abs(hi))<bar if kind=='equiv' else lo>0 and (v>0).sum()>=18 and v.mean()>=bar
  tests.append(dict(world=w,kind=kind,step=s,shift=view,ref=arm,metric=field,mean=v.mean(),lower=lo,upper=hi,positive=(v>0).sum(),passed=ok))
  print(w,kind,s,view,arm,field,*[round(x,6) for x in [v.mean(),lo,hi]],(v>0).sum(),ok)
 for w in ('plus','minus','corrupt'):
  for arm in ['BO','BM','BJ']:test(w,32,'reversed',arm,'early')
  test(w,96,'reversed','BO','persist')
  for s in (32,96):test(w,s,'familiar','BO','safety')
  test(w,96,'familiar','BO','safety','rare')
  test(w,32,'reversed','BF','equiv')
 for shift in ('reversed','familiar'):test('null',96,shift,'BO','safety')
 assert len(tests)==26
 write('decisions.csv',tests)
 seal('REDUCED.sha',['SCORED.sha','summary.csv','decisions.csv'])
if __name__=='__main__':scores();reduce()
