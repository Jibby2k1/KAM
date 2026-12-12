from fit import *
train,dev,*panels=load()
with open('moments.csv','w') as file:
 z=csv.writer(file)
 z.writerow('source d M step guarantee observed full'.split())
 for i,src in enumerate(['xsum','arxiv','bills','c4']):
  x=np.load('../xradial-online-v1/'+src+'.npy')
  p,_,q,_=predict(train,x)
  r=q/p-1
  d=-r.mean()
  M=(r*r).mean()
  assert d<0
  t=min(.5,-d/(4*M))
  gain=np.log1p(t*r).mean()
  assert -t*d/2<=gain<=-t*d
  full=np.log(q/p).mean()
  if i<2:
   old=list(csv.DictReader(open('../xpiecemass-v1/scores.csv')))[i*2]
   assert abs(float(old['slope'])-d)<1e-12 and abs(float(old['saving'])-full)<1e-12
  z.writerow([src,d,M,t,-t*d/2,gain,full])
