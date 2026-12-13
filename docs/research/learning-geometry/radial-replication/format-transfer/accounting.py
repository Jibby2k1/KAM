import csv,numpy as np
out=[]
for m in ['dot','radial']:
 for i,src in enumerate(('books','manuals','reports')):
  vals=[]
  for seed in range(46101,46110):
   with np.load(f'receipts/{m}-{seed}-C.npz') as f:
    x=f['result'][i,:,1].sum(1)
    b=f['offsets'][0,0]
    n=x[0,0,1]*np.log(2)
    reward=x[:,0,4]*b/n
    gain=(x[:,0,2]-x[:,1,2])/n
    cost=reward-gain
    assert (cost>=0).all()
    np.testing.assert_allclose(gain,(x[:,0,8]-x[:,1,8])/n,atol=1e-10)
    vals.append(np.stack([reward,cost,gain]))
  z=np.mean(vals,axis=0)
  for view,v in zip(['native','normalized','interaction'],[z[:,0],z[:,1],z[:,0]-z[:,1]]):
   out.append([m,src,view,*v])
with open('accounting.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['model','source','view','rare_count_term','normalization_cost','net_savings']);w.writerows(out)
