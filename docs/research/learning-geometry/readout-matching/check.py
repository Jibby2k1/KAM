import numpy as np,hashlib,json,csv
from pathlib import Path
def registry():return json.loads(Path('../../experiment-archive/receipts/kam-xrotation-v1.json').read_text())
theta=np.arange(256)*np.pi/128
circle=np.array([np.cos(theta),np.sin(theta)])
def parts(c):
 return c[...,:4].reshape(2,48,2,2),c[...,6:].reshape(2,48,2,2)
def evaluate(c,mu,other=None):
 v,w=parts(c)
 if other is not None:w=parts(other)[1]
 assert not c[...,4:6].any()
 y=w@(abs(v@circle)-mu)
 r=np.linalg.norm(v,axis=-1)
 z=(w*r[:,:,None,:])@(abs((v/r[...,None])@circle)-mu/r[...,None])
 np.testing.assert_allclose(y,z,rtol=0,atol=1e-13)
 m=y.mean(-1,keepdims=True)
 return [m.reshape(2,-1),(y-m).reshape(2,-1)]
def load():
 data={}
 for j in range(32):
  k=f'receipts/state-{j}.npz'
  path=Path('../rotation')/k
  assert hashlib.sha256(path.read_bytes()).hexdigest()==registry()['files'][k]
  with np.load(path) as f:
   for mode in 'NC':
    for code in ['111','000']:
     c=f[mode+code+'curve'].astype(float)
     mu=f[mode+code+'origin'].astype(float).transpose(0,2,3,1).reshape(2,48,2,1)
     if mode=='N':mu*=0
     data['OP'[j%2]+mode+code,j//2]=c,mu
 return data
def study():
 d=load()
 with open('cosines.csv','w') as out:
  wr=csv.writer(out)
  wr.writerow('recipient donor probe part layer same other same_min rms_ratio'.split())
  for a in ['ON111','OC111','PN111','PC111']:
   for b in [('P' if a[0]=='O' else 'O')+a[1:],a[0]+('N' if a[1]=='C' else 'C')+'111',a[:2]+'000']:
    for probe in ['native','readout']:
     acc=np.empty((16,16,2,2));ratios=[]
     raw=[evaluate(*d[b,j]) for j in range(16)]
     for i in range(16):
      start=evaluate(*d[a,i])
      for j in range(16):
       end=raw[j] if probe=='native' else evaluate(*d[a,i],d[b,j][0])
       ratio=[]
       for l,(x,y) in enumerate(zip(start,end)):
        dot=(x*y).sum(1);nx=np.linalg.norm(x,axis=1);ny=np.linalg.norm(y,axis=1)
        acc[i,j,l]=dot/(nx*ny);ratio.append(ny/nx)
       if i==j:ratios.append(ratio)
     for l,part in enumerate(['constant','varying']):
      for z in range(2):
       q=acc[:,:,l,z]
       wr.writerow([a,b,probe,part,z+1,q.diagonal().mean(),q[~np.eye(16,dtype=bool)].mean(),q.diagonal().min(),np.mean(ratios,0)[l,z]])
if __name__=='__main__':study()
