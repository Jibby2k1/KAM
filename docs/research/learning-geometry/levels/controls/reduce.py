from score import *
check('SCORED.sha');check('CODE.sha')
SR=rows('seeds.csv')
names=[*arms,*refs]
def index(k):return names.index(k)
summary=[]
for v,regime,shift,arm in itertools.product(versions,regimes,conditions,names):
 sub=[s for s in SR if (s['version'],s['regime'],s['shift'],s['arm'])==(v,regime,shift,arm)]
 assert len(sub)==6
 D={k:np.mean([float(s[k]) for s in sub]) for k in list(sub[0])[5:]}
 summary.append(dict(version=v,regime=regime,shift=shift,arm=arm,**D,ppl=math.exp(D['nll'])))
table('summary.csv',summary)
X=[];info=[]
with np.load('units/values.npz') as store:
 for v,regime,shift in itertools.product(versions,regimes,['neutral','reversed']):
  get=lambda k:store[f'{v}_{regime}_{shift}_{k}']
  L,H=get('nll'),get('key')
  def add(trial,ref,measure,arr):
   assert arr.shape==(6,192)
   X.append(arr);info.append(dict(version=v,regime=regime,shift=shift,arm=trial,control=ref,measure=measure))
  for trial,ref in pairs:
   i=index(trial);j=index(ref)
   add(trial,ref,'nll',L[:,j]-L[:,i])
   add(trial,ref,'key',H[:,i]-H[:,j])
  for trial in ['SO']:
   i=index(trial)
   add(trial,'uniform','nll',math.log(2)-L[:,i]);add(trial,'wrong','nll',get('wrong')[:,i]-L[:,i])
   add(trial,'eraseA','key',H[:,i]-get('noA_key')[:,i])
X=np.stack(X,-1);assert X.shape==(6,192,120)
Z=X.mean(0);point=Z.mean(0);start=X.mean(1)
rng=np.random.default_rng(69014)
boot=np.concatenate([rng.multinomial(192,np.ones(192)/192,size=250)@Z/192 for j in range(240)])
lo,hi=np.quantile(boot,[.025/120,1-.025/120],axis=0)
for i,d in enumerate(info):
 v=start[:,i];pos=(v>0).sum();margin=.01 if d['measure']=='nll' else .05
 d.update(saving=point[i],lower=lo[i],upper=hi[i],positive=pos,passed=bool(point[i]>=margin and lo[i]>0 and pos>=5),**{f's{seed}':val for seed,val in zip(seeds,v)})
table('contrast.csv',info)
decisions=[]
for v,regime,shift in itertools.product(versions,regimes,['neutral','reversed']):
 group=[d for d in info if (d['version'],d['regime'],d['shift'])==(v,regime,shift)]
 assert len(group)==15
 count=sum(d['passed'] for d in group)
 decisions.append(dict(version=v,regime=regime,arm='SO',shift=shift,passed=count,total=15,success=count==15))
 print(v,regime,shift,count,'/15')
table('decisions.csv',decisions)
seal('REDUCED.sha',['SCORED.sha','summary.csv','decisions.csv','contrast.csv'])
