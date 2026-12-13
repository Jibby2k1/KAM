from verify import *
def run():
 masks=verify()
 rng=np.random.default_rng(48301)
 sw=rng.multinomial(9,np.ones(9)/9,20000)
 bw=rng.multinomial(32,np.ones(32)/32,20000)
 results=[];seeds=list(range(46101,46110))
 def scores(y,m):
  if not m.any(1).all():return np.full(9,np.nan)
  return (y*m).sum(1)/m.sum(1)
 def boot(y,m):
  def count(a):return a.reshape(9,32,4).sum(2)@bw.T
  den=count(m)
  ok=(den>0).all(0)
  if ok.mean()<.99:return np.nan,np.nan
  return np.quantile(((count(y*m)[:,ok]/den[:,ok])*sw[ok].T).sum(0)/9,[.025,.975])
 for model,p in itertools.product(['dot','radial'],range(2)):
  for arm in 'BFT':
   ds=[]
   for s in seeds:
    with np.load(f'receipts/{model}-{s}-{arm}.npz') as z:ds.append(dict(zip(z['fields'],z['site'+str(p)].T)))
   d={k:np.stack([x[k] for x in ds]) for k in ds[0]}
   for label in ['primary','local','strict','common']:
    k='strict' if label=='strict' else 'pair'
    m=np.stack([masks[model,arm,s,p,k] for s in seeds])
    if label=='common':m=np.stack([np.logical_and.reduce([masks[model,a,s,p,k] for a in 'BFT']) for s in seeds])
    if label=='local':m=(d[k+'_lo']<=d[k+'_f'])&(d[k+'_hi']>=d[k+'_f'])
    sham=(d[k+'_loss1']+d[k+'_loss2'])*500
    diff=d['remove']*1000-sham
    v=scores(diff,m)
    lo,hi=boot(diff,m)
    cover=m.sum(1).min()
    wins=int((v>0).sum())
    r=dict(model=model,source=['XSum','arXiv'][p],arm=arm,rule=label,n=m.sum(),min_n=cover,coverage=m.mean(),coverage_active=m[d['marker']==1].mean(),coverage_inactive=m[d['marker']==0].mean(),raw=1000*d['remove'].mean(),removal=scores(1000*d['remove'],m).mean(),sham=scores(sham,m).mean(),effect=v.mean(),lo=lo,hi=hi,wins=wins,pass_cell=bool(cover>=64 and lo>0 and wins>=8))
    results.append(r)
    if label=='primary':print(model,p,arm,round(r['coverage'],3),cover,round(v.mean(),2),np.round([lo,hi],2),wins,r['pass_cell'])
 print('Shared T result',all(r['pass_cell'] for r in results if r['arm']=='T' and r['rule']=='primary'))
 with open('metrics.csv','w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':run()
