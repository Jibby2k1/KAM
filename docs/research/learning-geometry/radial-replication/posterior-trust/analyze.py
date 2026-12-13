import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources='wire reviews xsum arxiv c4 books manuals reports external'.split()
rng=np.random.default_rng(48653)
sample=lambda n:rng.multinomial(n,[1/n]*n,180000)/n
sw=sample(9)
bs=[sample(n) for n in (32,32,48,48,48,32,32,32,16)]
tests=[];summ=[];paths=[]
for model in ('dot','radial'):
 fits=[]
 for seed in range(46101,46110):
  with np.load(f'receipts/{model}-{seed}-C.npz') as d:fits.append([(d[f'seq{i}'],d[f'dup{i}']) for i in range(9)])
 passed=[]
 for i,s in enumerate(sources):
  data=np.stack([v[i][0] for v in fits])
  prefix,duplicate=fits[0][i][1]
  ids=dict(model=model,source=s)
  denom=data[0,:,1].reshape(-1,32).sum(1)*np.log(2)/1000
  n,b,r=data[0,:,:3].sum(0)
  loss=data[:,:,4:9]
  np.testing.assert_allclose(loss-data[:,:,9:14],np.repeat(data[:,:,3:4],5,axis=2),atol=1e-8)
  ga=loss[:,:,0]-loss[:,:,1]
  gp=loss[:,:,0]-loss[:,:,3]
  np.testing.assert_allclose(gp,np.logaddexp(0,ga)-np.log(2),atol=1e-8)
  np.testing.assert_allclose(data[:,:,25:].sum(-1),gp,atol=1e-8)
  rate=lambda v:v.sum(1).mean()/denom.sum()
  block=rate(np.logaddexp(0,ga.reshape(9,-1,32).sum(2))-np.log(2))
  seen=data[0,:,2]>0
  row=dict(**ids,units=len(seen),prefix_dups=prefix,duplicates=duplicate,targets=int(n),rare=int(r),affected=int(seen.sum()),bytes=int(b),**dict(zip('ACFPD',np.exp(loss.sum(1).mean(0)/n))),Cgain=rate(ga),Fgain=rate(loss[:,:,0]-loss[:,:,2]),Pgain=rate(gp),block=block,oracle=rate(ga.clip(min=0)),**dict(zip(['before','on','after'],[rate(data[:,:,j]) for j in range(25,28)])),absent=rate(gp[:,~seen]),event_P=data[:,:,12].sum(1).mean()/n,conditional=data[:,:,3].sum(1).mean()/n)
  summ.append(row)
  for kind,mask in [('all',np.ones(len(seen),bool)),('present',seen),('absent',~seen)]:
   if not mask.any():continue
   x=data[:,mask,14:24]
   paths.append(dict(**ids,subset=kind,n=int(mask.sum()),**{k:float(np.nanmean(x[:,:,j])) if np.isfinite(x[:,:,j]).any() else '' for j,k in enumerate('Q1 Q2 Q3 Q4 m2 m1 at p1 p2 p3'.split())}))
  for j,a in enumerate('ACFPD'):
   if a=='P':continue
   diff=(loss[:,:,j]-loss[:,:,3]).reshape(9,-1,32).sum(2)
   draws=np.einsum('ij,ij->i',sw,bs[i]@diff.T)/(bs[i]@denom)
   lo,hi=np.quantile(draws,[.025/72,1-.025/72])
   starts=diff.sum(1)/denom.sum()
   wins=int(sum(starts>0));losses=int(sum(starts<0))
   tests.append(dict(**ids,contrast='P'+a,estimate=starts.mean(),lo=lo,hi=hi,wins=wins,losses=losses))
   if i in (0,1) and a=='A':passed.append(lo>-.25 and sum(starts>-.25)>=8)
   if 2<=i<=7 and a in 'FA':passed.append(lo>0 and wins>=8)
 assert len(passed)==14
 print(model,sum(passed),'of 14 criteria met')
save('tests',tests);save('summary',summ);save('paths',paths)
for k in 'ACFD':
 sub=[t for t in tests if t['contrast']=='P'+k]
 print('P vs',k,'wins',sum(r['lo']>0 and r['wins']>=8 for r in sub),'losses',sum(r['hi']<0 and r['losses']>=8 for r in sub))
