from verify import *
def run():
 assert Path('metrics.csv').is_file() and Path('eligibility.csv').is_file()
 masks=verify()
 rng=np.random.default_rng(48301)
 sw=rng.multinomial(9,np.ones(9)/9,20000)
 bw=rng.multinomial(32,np.ones(32)/32,20000)
 def ci(x,m):
  def count(z):return z.reshape(9,32,4).sum(2)@bw.T
  den=count(m);ok=(den>0).all(0)
  if ok.mean()<.99:return [np.nan,np.nan]
  return np.quantile(((count(x*m)[:,ok]/den[:,ok])*sw[ok].T).sum(0)/9,[.025,.975])
 refs={(r['model'],r['source'],r['arm'],r['rule']):r for r in csv.DictReader(open('metrics.csv'))}
 rows=[]
 for model,p,arm in itertools.product(['dot','radial'],range(2),'BFT'):
  ds=[]
  for seed in range(46101,46110):
   with np.load(f'receipts/{model}-{seed}-{arm}.npz') as z:ds.append(dict(zip(z['fields'],z['site'+str(p)].T)))
  d={k:np.stack([x[k] for x in ds]) for k in ds[0]}
  for rule in ['primary','strict','local','common']:
   k='strict' if rule=='strict' else 'pair'
   m=np.stack([np.logical_and.reduce([masks[model,a,seed,p,k] for a in ('BFT' if rule=='common' else arm)]) for seed in range(46101,46110)])
   if rule=='local':m=(d[k+'_lo']<=d[k+'_f'])&(d[k+'_hi']>=d[k+'_f'])
   D=1000*(d['remove']-(d[k+'_loss1']+d[k+'_loss2'])/2)
   K=1000*(d['erase_kl']-(d[k+'_kl1']+d[k+'_kl2'])/2)
   C=D-K
   def mean(x):return ((x*m).sum(1)/m.sum(1)).mean() if m.any(1).all() else np.nan
   src=['XSum','arXiv'][p];ref=refs[model,src,arm,rule]
   np.testing.assert_allclose(mean(D),float(ref['effect']),atol=1e-10)
   np.testing.assert_allclose(mean(K)+mean(C),mean(D),atol=1e-10)
   lo,hi=ci(C,m)
   rows.append(dict(model=model,source=src,arm=arm,rule=rule,n=m.sum(),min_n=m.sum(1).min(),effect=mean(D),kl_gap=mean(K),abs_kl_gap=mean(abs(K)),centered=mean(C),lo=lo,hi=hi))
 with open('center.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
