from tracks import x,np
import csv
steps=[0,32,128,512,1024,1536,2048]
names=['dot','radial']
def heads(y):return y-y.mean(axis=-1,keepdims=True)
def orders(y):return y-y.mean(axis=1,keepdims=True)
def cos(a,b):
 n=np.linalg.norm(a)*np.linalg.norm(b)
 if n>0:return (a*b).sum()/n
rows=[]
for source,p in [('PNNL','../xpieceheadtime-v1/heads.csv'),('CORDIS','../xpieceheadtransfer-v1/timing_heads.csv')]:
 costs=np.full(x.shape+(2,),np.nan)
 for r in csv.DictReader(open(p)):
  key=(names.index(r['arch']),int(r['start']),int(r['order']),steps.index(int(r['step'])),int(r['layer'])-1,int(r['head']))
  assert np.isnan(costs[key]).all() and abs(x[key]+float(r['mass'])-1)<1e-7
  costs[key]=[float(r['cal']),float(r['logrank'])]
 assert np.isfinite(costs).all()
 for arch,l,t,m in np.ndindex(2,2,7,2):
  a=heads(x[arch,:,:,t,l]);b=heads(costs[arch,:,:,-1,l,:,m])
  for s in range(-1,6):
   ix=slice(None) if s<0 else slice(s,s+1)
   row=dict(source=source,scorer=names[arch],layer=l+1,step=steps[t],metric=['loss','logrank'][m],seed='all' if s<0 else s+50111,raw=cos(a[ix],b[ix]),conditional=cos(orders(a[ix]),orders(b[ix])))
   rows.append(row)
   if l==1 and t in (1,2,6) and s<0 and m==0: print(source,names[arch],steps[t],round(row['raw'],3),round(row['conditional'],3))
with open('link.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
y=orders(heads(x[:,:,:,-1,1].transpose(1,2,0,3)))
d=(y*y).sum((1,3))/4
print('order dispersion by start',d)
print('radial minus dot leave-one-start-out',np.diff((d.sum(0)-d)/5,axis=1).flatten())
