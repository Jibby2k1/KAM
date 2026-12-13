"""Post hoc breakdown. The net term includes the divergence cost."""
import numpy as np,csv
out=[]
for m in ('dot','radial'):
 for i,p in enumerate(['wire','reviews','xsum','arxiv','c4','books','manuals','reports','external']):
  sums=[]
  for seed in range(46101,46110):
   with np.load(f'receipts/{m}-{seed}-C.npz') as d:sums.append(d[f'ctx{i}'].sum(0))
  rows=np.stack(sums)
  for a in 'APHDX':
   base=rows[:,1];u=rows[:,'BRAPHDX'.index(a)]
   mean=(u[:,11]-base[:,11])/base[:,0]
   rate=mean*(base[:,4]-base[:,8])
   total=base[:,2]-u[:,2]
   np.testing.assert_allclose(total,base[:,6]-u[:,6],atol=1e-6)
   cost=base[:,1]*np.log(2)
   out.append([m,p,a,np.mean(mean),np.mean((base[:,4]-base[:,8])/base[:,0]),np.mean(total/cost),np.mean(rate/cost),np.mean((total-rate)/cost),int((total>rate).sum())])
with open('attribution.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['model','source','arm','mean_change','mean_residual','saving_bpb','rate_bpb','centered_minus_kl_bpb','positive_net_starts']);w.writerows(out)
