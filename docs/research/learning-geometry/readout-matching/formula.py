from check import *
def prepare(data,other=None):
 c,mu=data
 v,w=parts(c)
 if other is not None:w=parts(other[0])[1]
 n=np.linalg.norm(v,axis=-1)
 u=v/n[...,None]
 const=w@(2*n[...,None]/np.pi-mu)
 return u,w*n[...,None,:],const
def inner(left,right):
 u,w,x=left
 v,a,y=right
 z=np.clip(abs(u@v.swapaxes(-1,-2)),0,1)
 K=(np.sqrt(1-z*z)+z*np.arcsin(z))/np.pi-4/np.pi**2
 col=w.swapaxes(-1,-2)@a
 return np.stack([(x*y).sum((1,2,3)),(K*col).sum((1,2,3))])
def compare(x,y):
 A=inner(x,x)
 B=inner(y,y)
 return inner(x,y)/np.sqrt(A*B),np.sqrt(B/A)
if __name__=='__main__':
 d=load()
 rows=list(csv.DictReader(open('cosines.csv')))
 err=[]
 with open('continuous.csv','w') as out:
  wr=csv.DictWriter(out,fieldnames=rows[0].keys());wr.writeheader()
  for a,b,mode in dict.fromkeys((r['recipient'],r['donor'],r['probe']) for r in rows):
   z=np.array([[compare(prepare(d[a,i]),prepare(d[b,j]) if mode=='native' else prepare(d[a,i],d[b,j])) for j in range(16)] for i in range(16)])
   for r in rows:
    if (r['recipient'],r['donor'],r['probe'])!=(a,b,mode):continue
    part=int(r['part']=='varying');l=int(r['layer'])-1
    q=z[:,:,0,part,l]
    values=[q.diagonal().mean(),q[~np.eye(16,dtype=bool)].mean(),q.diagonal().min(),z[:,:,1,part,l].diagonal().mean()]
    fields=['same','other','same_min','rms_ratio']
    err.append(abs(np.array(values)-[float(r[k]) for k in fields]))
    wr.writerow({**r,**dict(zip(fields,values))})
 print('max deviations',np.max(err,axis=0))
 assert len(err)==96 and np.max(err)<0.001
