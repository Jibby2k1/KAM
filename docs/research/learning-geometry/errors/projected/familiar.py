from reduce import *
for f in ('EVAL.sha','CLARIFIED.sha','REDUCED.sha'):verify(f)
effects=[];b=[]
for j in blocks:
 data=rows(f'held/{j}.csv')
 out=tests({(r['world'],r['arm'],r['step']):r for r in data if r['shift']=='familiar'})
 effects.append([q[-1] for q in out])
 b.extend(dict(block=j,world=w,reference=c,value=v) for w,c,v in out)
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
write('familiar.csv',d);write('fam_blocks.csv',b)
print(sum(s['passed'] for s in d),'/ 28 passed')
seal('SENSITIVITY.sha',['familiar.py','CLARIFIED.sha','familiar.csv','fam_blocks.csv'])
