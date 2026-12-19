from common import *
def rows(f):
 with open(f) as src:return list(csv.DictReader(src))
def tests(data):
 def loss(w,name,step=32,field='nll'):
  return float(data[w,name,str(step)][field])
 out=[]
 for w in ('plus','minus','corrupt'):
  for name in ('SM','CW','RW','JW','SO','SR'):
   out.append((w,name+'32',loss(w,name)-loss(w,'PW')))
  for name in ('SO','BO'):
   out.append((w,name+'96',loss(w,name,96)-loss(w,'PW',96)))
  out.append((w,'rare_cost',loss(w,'PW',96,'rare')-loss(w,'SO',96,'rare')))
 out.append(('null','null_cost',loss('null','PW',96)-loss('null','SO',96)))
 return out
if __name__=='__main__':
 for f in ['SCORED.sha','EVAL.sha']:verify(f)
 allrows=[];effects=[];b=[]
 for j in blocks:
  data=rows(f'held/{j}.csv')
  get=lambda shift:{(r['world'],r['arm'],r['step']):r for r in data if r['shift']==shift}
  rev=get('reversed');fam=get('familiar')
  for key in rev:rev[key]=dict(rev[key],rare=fam[key]['rare'])
  out=tests(rev)
  effects.append([z[-1] for z in out])
  b.extend(dict(block=j,world=w,reference=c,value=v) for w,c,v in out)
  allrows+=data
 M=np.array(effects)
 assert M.shape==(24,28) and np.isfinite(M).all()
 boot=np.random.default_rng(759911).multinomial(24,np.ones(24)/24,size=60000)@M/24
 lo,hi=np.quantile(boot,[.025/28,1-.025/28],axis=0)
 d=[]
 for i,(w,c,_) in enumerate(out):
  v=M[:,i];val=v.mean();positive=(v>0).sum()
  margin=.01 if c.endswith('32') else .005
  ok=hi[i]<margin if 'cost' in c else val>=margin and lo[i]>0 and positive>=18
  d.append(dict(world=w,reference=c,mean=val,lower=lo[i],upper=hi[i],positive=positive,passed=ok))
  print(w,c,round(val,5),round(lo[i],5),round(hi[i],5),positive,ok)
 summary=[]
 for key,items in itertools.groupby(sorted(allrows,key=lambda r:tuple(r[k] for k in ('shift','world','arm','step'))),key=lambda r:tuple(r[k] for k in ('shift','world','arm','step'))):
  subset=list(items);assert len(subset)==24
  s=dict(zip(('shift','world','arm','step'),key))
  for c in list(subset[0])[5:]:s[c]=np.mean([float(r[c]) for r in subset]) if subset[0][c] else ''
  s['ppl']=np.exp(s['nll'])
  summary.append(s)
 write('summary.csv',summary);write('decisions.csv',d);write('paired.csv',b)
 print(sum(s['passed'] for s in d),'/ 28 passed')
 seal('REDUCED.sha',['SCORED.sha','summary.csv','decisions.csv','paired.csv'])
