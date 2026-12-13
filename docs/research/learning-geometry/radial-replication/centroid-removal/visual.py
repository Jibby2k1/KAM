from analyze_util import *
import json
labels=['Reuters','Reviews','XSum','arXiv','C4']
rows=[];curves=[]
for m in models:
 for i,s in enumerate(sources):
  path=[];weights=[]
  for seed in range(46101,46110):
   name=f'{m}-{seed}-C.npz'
   with np.load(root/name) as f,np.load('fits/'+name) as z:
    d=f[f'prefix{i}'];g=d[:,195]-d[:,1]
    factor=np.arange(21)/20
    h=z[str(i)+'H'];delta=z[str(i)+'delta'];r=z[str(i)+'remaining']
    v=h[:,None]+delta[:,None]*(factor-1)
    path.append((gain(v,g[:,None])-gain(h,g)[:,None]).sum(0)*1000/(np.log(2)*d[:,196].sum()))
    weights.append(expit(v).mean(0))
    if i not in [2,3]:continue
    keys=[j for j in range(5) if j!=i]
    tr=[f[f'prefix{j}'][:3*len(f[f'prefix{j}'])//4] for j in keys]
    x,_=get(np.vstack(tr));x=((x-x.mean(0))/x.std(0).clip(.01)).clip(-6,6)
    a=x[:,2:]-x[:,2:].mean(0)
    p=z[str(i)+'P'];w=z[str(i)+'w'][3:]
    idx=np.repeat(keys,list(map(len,tr)))
    for j in range(5):
     if j==i:one,two=delta,r
     else:
      u=a[idx==j];one=u@p@w;two=u@w-one
      assert abs(two.mean())<1e-8
     rows.append(dict(model=m,held=s,seed=seed,source=sources[j],removed=one.mean(),retained=two.mean(),s1=one.std(),s2=two.std()))
  for f,val,tr in zip(factor,np.mean(path,0),np.mean(weights,0)):
   curves.append(dict(model=m,source=s,fraction=f,saving=val,trust=tr))
save('coordinates',rows);save('curves',curves)
Path('curve.json').write_text(json.dumps([[round(r['saving'],6),round(100*r['trust'],3)] for r in curves],separators=(',',':')))
