from pathlib import Path
import numpy as np, sys, json, csv,hashlib,math
from collections import defaultdict
models=['dot','radial']; panels=['XSum','arXiv']
def export(path,rows):
 with open(path,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
def weights(n=9):
 rng=np.random.default_rng(47003)
 return rng.multinomial(n,[1/n]*n,60000)/n,[rng.multinomial(64,[1/64]*64,60000)/64 for _ in panels]
def load(phase):
 n=3 if phase=='pilot' else 9
 scores={};training={};init=defaultdict(set);heads=defaultdict(set)
 for model in models:
  for a in ('BFS' if phase=='base' else 'BFSTRE'):
   rs=[]
   for i in range(n):
    name=Path('receipts')/f'{model}-{46101+i}-{a}.npz'
    assert hashlib.sha256(name.read_bytes()).hexdigest()==Path(str(name)+'.sha256').read_text().split()[0]
    with np.load(name) as z:
     init[model,i].add(str(z['init']));heads[model,i].add(str(z['head']))
     assert z['trace'].shape==(7,) and z['rows'].shape==(2048,7)
     assert np.isfinite(z['rows']).all() and np.max(abs(z['rows'][:,3]))<=1.0001
     assert np.allclose(z['rows'][:,-1],.1,atol=1e-6,rtol=0)
     rs.append(z['rows'].astype(float))
     for j,src in enumerate(panels):
      for step in (1024,2048):
       v=z[f'p{step}_{j}']
       assert v.shape==(64,4) and np.isfinite(v).all() and v.min()>=0
       for col in (1,3):
        assert v[:,col].max()<=4800 and (v[:,col]%1==0).all()
       scores.setdefault((model,src,step,a),[]).append(v/4800)
   training[model,a]=np.stack(rs)
 assert all(len(v)==1 for v in [*init.values(),*heads.values()])
 for i in range(n):assert init['dot',i]==init['radial',i] and heads['dot',i]==heads['radial',i]
 return {k:np.stack(v) for k,v in scores.items()},training
def main(phase):
 scores,training=load(phase)
 rows=[];tests=[];trajectory=[]
 for (model,src,step,a),v in scores.items():
  loss,acc,bce,probe=v.mean((0,1))
  rows.append(dict(model=model,source=src,step=step,arm=a,nll=loss,ppl=math.exp(loss),accuracy=acc,assigned_BCE=bce,assigned_accuracy=probe))
 for (model,a),v in training.items():
  for j in range(32):
   z=v[:,j*64:(j+1)*64]
   l,b,acc,c,g,u,r=z.mean((0,1))
   trajectory.append(dict(model=model,arm=a,step=(j+1)*64,loss=l,bce=b,assigned_accuracy=acc,cosine=c,negative_fraction=(z[:,:,3]<0).mean(),lm_grad=g,label_grad=u,ratio=r))
 export(phase+'-scores.csv',rows);export(phase+'-trajectory.csv',trajectory)
 pairs=[('F',x) for x in 'BS'] if phase=='base' else [('T',x) for x in 'BRE']
 if phase!='pilot':sw,bw=weights()
 for model in models:
  for j,src in enumerate(panels):
   for arm,control in pairs:
    k=(model,src,2048)
    d=(scores[k+(control,)]-scores[k+(arm,)])[:,:,0]
    gain=d.mean();wins=int((d.mean(1)>0).sum())
    row=dict(model=model,source=src,candidate=arm,control=control,saving=gain,wins=wins,n=len(d))
    if phase!='pilot':
     bs=((sw@d)*bw[j]).sum(1)
     lo,hi=np.quantile(bs,[.00125,.99875])
     row.update(lo=lo,hi=hi,passed=bool(wins>=8 and lo>0))
    tests.append(row)
    print(row)
 export(phase+'-tests.csv',tests)
 if phase=='base':
  decision='aux' if all(t['saving']>0 and t['wins']>=6 for t in tests if t['source']=='arXiv') else 'pilot'
  print('Decision',decision)
  Path('decision.txt').write_text(decision+'\n')
if __name__=='__main__':main(sys.argv[1])
