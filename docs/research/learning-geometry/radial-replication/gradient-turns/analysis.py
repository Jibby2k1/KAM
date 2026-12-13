from pathlib import Path
import csv,hashlib,numpy as np
from tap import fields
old=Path('../xpiececostvector-v1')
steps=[0,32,128,512,1024,1536,2048]
def load(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def save(name,rows):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summary(v):
 a=dict(zip(fields,v))
 n=a['n']
 assert abs(a['mass']/n-1)<1e-6
 assert abs((a['cos']+a['sign']+a['residual'])/n-1)<1e-10
 return dict(turn=a['turn']/n,energy=a['turned_y2']/a['y2'],projected=1-a['xy']/np.sqrt(a['xx']*a['yy']),dominance=(a['sign']-a['residual'])/n,loss=1-a['cos']/n,sign=a['sign']/n,residual=a['residual']/n,opposite=a['opposite']/n,obtuse=a['obtuse']/n,mass_turn=a['mass_turn']/a['mass'],zero=a['y_zero'],zero32=a['y_zero32'],zero_mass=a['zero_mass']/a['mass'],zero32_mass=a['zero32_mass']/a['mass'],zero_incoming=a['zero_incoming'],n=n)
def main():
 bounds={(r['arm'],int(r['seed'])):float(r['lower']) for r in csv.DictReader((old/'angle_bound.csv').open())}
 rows=[];heads=[]
 for a in 'IR':
  for s in range(46101,46110):
   n=f'radial-{s}-{a}.npz'
   with load(Path('receipts')/n) as d,load(old/'receipts'/n) as ref:
    assert set(d.files)==set(ref.files)|{'tap'}
    for key in ref.files:np.testing.assert_array_equal(d[key],ref[key])
    z=d['tap']
    assert z.shape==(2048,3,len(fields)) and np.isfinite(z).all()
    np.testing.assert_allclose(z[:,:,0],4800)
    for i,j in [(11,5),(12,6)]:
     np.testing.assert_array_equal(z[:,:,i].sum(1),np.rint(d['geometry'][:,j]*14400))
    for lo,hi in zip(steps,steps[1:]):
     v=z[lo:hi].sum(0)
     meta=dict(arm=a,seed=s,start=lo,end=hi)
     rows.append(dict(**meta,**summary(v.sum(0))))
     for h,u in enumerate(v):heads.append(dict(**meta,head=h,**summary(u)))
    assert rows[-1]['turn']>=bounds[a,s]
 save('by_start',rows);save('by_head',heads)
 print('18 archived runs reproduced, all bounds checked')
 def select(a,k,step=2048):return np.array([r[k] for r in rows if r['arm']==a and r['end']==step])
 for k in list(rows[0])[4:]:
  print(k,*[round(select(a,k).mean(),9) for a in 'IR'])
 for a in 'IR':
  print(a,'total counts',*[sum(r[k] for r in rows if r['arm']==a) for k in ('zero','zero32','zero_incoming','n')])
 ix=np.random.default_rng(49201).integers(0,9,(200000,9))
 tests=[]
 for k in ('turn','energy','projected','dominance','loss'):
  v=select('R',k)-select('I',k)
  l,u=np.quantile(v[ix].mean(1),[.005,.995])
  decision='win' if l>0 and sum(v>0)>=8 else 'loss' if u<0 and sum(v<0)>=8 else 'unresolved'
  tests.append(dict(metric=k,estimate=v.mean(),lo=l,hi=u,wins=sum(v>0),decision=decision))
  print(k,v.mean(),l,u,sum(v>0),decision)
 save('tests',tests)
if __name__=='__main__':main()
