import numpy as np,csv
with np.load('raw.npz') as f:data=dict(f)
pairs=[];effects=[]
with open('scores.csv','w') as f,open('motion.csv','w') as h:
 w=csv.writer(f);z=csv.writer(h)
 w.writerow('frame optimizer mean rotated success rotated_success abs_change flips loss rotated_loss min_margin'.split())
 z.writerow('frame optimizer step median_l2 p99_l2 max_l2'.split())
 for num,method in enumerate(['Adam','paired']):
  for k in 'IOXP':
   tag=k+str(num);a,b,flip,m,n,l,r=np.moveaxis(data[tag],-1,0)
   w.writerow([k,method,a.mean(),b.mean(),(a>=.95).mean(),(b>=.95).mean(),abs(a-b).mean(),flip.mean(),l.mean(),r.mean(),min(m.min(),n.min())])
   p,q=data[tag+'path']
   for t,v in zip([0,1,10,30,100,300],np.linalg.norm(p-q,axis=-1)):z.writerow([k,method,t,np.median(v),np.quantile(v,.99),v.max()])
  for u,v,j in [('O','I',0),('O','I',1),('P','X',0)]:
   pairs.append([method,u+'-'+v,j])
   effects.append(data[u+str(num)][...,j]-data[v+str(num)][...,j])
x=np.stack(effects,-1)
rng=np.random.default_rng(81880)
a=rng.multinomial(12,[1/12]*12,50000);b=rng.multinomial(32,[1/32]*32,50000)
means=np.einsum('bi,bj,ijk->bk',a,b,x,optimize=True)/384
lo,hi=np.quantile(means,[.025/6,1-.025/6],axis=0)
with open('effects.csv','w') as f:
 w=csv.writer(f);w.writerow('optimizer contrast rotated gain lower upper positive_samples pass'.split())
 for i,row in enumerate(pairs):
  d=x[...,i];pos=sum(d.mean(1)>0)
  w.writerow([*row,d.mean(),lo[i],hi[i],pos,int(d.mean()>=.05 and lo[i]>0 and pos>=10)])
