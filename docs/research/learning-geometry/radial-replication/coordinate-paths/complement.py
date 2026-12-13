from routes import *
from train import *
from measure import local
def normalization(module,x):
 # derivative with rows as output coordinates
 c=x-x.mean()
 r=(c.square().mean()+module.eps).rsqrt()
 y=c*r
 return (module.weight*r)[:,None]*(t.eye(x.numel(),dtype=x.dtype,device=x.device)-(1+y[:,None]*y[None,:])/x.numel())
def jac(model,h):
 # last site of prefix only
 x=h[-1];d=x.numel()
 b=model.body[1];I=t.eye(d,dtype=x.dtype,device=x.device)
 Q,K,V=b.qkv(b.norm(h)).reshape(len(h),3,3,d//3).permute(1,2,0,3).unbind(0)
 q=Q[:,-1]
 dq,dk,dv=(b.qkv.weight@normalization(b.norm,x)).reshape(3,3,d//3,d).unbind(0)
 z=(K@q.unsqueeze(-1)).squeeze(-1)
 dz=K@dq
 factor=q
 if b.arm=='radial':
  z=z-K.square().sum(-1)*.5
  factor=q-K[:,-1]
 dz[:,-1,:]+=(factor.unsqueeze(1)@dk).squeeze(1)
 p=(z/math.sqrt(d//3)).softmax(-1)
 dp=p[...,None]*(dz-(p.unsqueeze(1)@dz))/math.sqrt(d//3)
 attended=(p.unsqueeze(1)@V).reshape(-1)
 da=(V.transpose(-1,-2)@dp+p[:,-1,None,None]*dv).reshape(d,d)
 r=x+b.out(attended);dr=I+b.out.weight@da
 w=b.ff[1](b.ff[0](r))
 slope=.5*(1+t.erf(w/math.sqrt(2)))+w*t.exp(-w*w/2)/math.sqrt(2*math.pi)
 du=I+b.ff[3].weight@(slope[:,None]*b.ff[1].weight)@normalization(b.ff[0],r)
 J=model.vocab.weight@normalization(model.body[2],r+b.ff(r))@du
 return J,J@dr
import csv
@t.no_grad()
def control(path):
 model,seed,a=path.name.split('.')[0].split('-')
 state,mu,L,u,hs=t.load(path,map_location='cpu',weights_only=True)
 m=make(192,model,int(seed),'cpu')
 if a=='F':m.flag=t.nn.Parameter(t.zeros(192))
 m.load_state_dict(state);m=m.double().requires_grad_(False)
 ref=np.load(path.name+'.npy')
 rows=[]
 for j,panel in enumerate(hs):
  basis=[]
  for i,h in enumerate(panel.double()):
   p=local(m,h)(h[-1]).softmax(0)
   skip,full=jac(m,h)
   def centered(jac):
    J=jac@L
    return (J-p@J)*p.sqrt()[:,None]
   s,g=map(centered,(skip,full))
   f=(g@u).square().sum()
   sk=(s@u)@(g@u)
   np.testing.assert_allclose([f.item(),sk.item()],[ref[j,i].sum(),ref[j,i,0].sum()],atol=1e-9)
   basis.append([float(f),float(sk),float((g.square().sum()-f)/191),float(((s*g).sum()-sk)/191)])
  f,sk,fc,sc=np.mean(basis,0)
  rows.append(dict(model=model,arm=a,panel=['XSum','arXiv'][j],reader=f,perpendicular=fc,ratio=f/fc,skip=sk/f,skip_perp=sc/fc))
 return rows
if __name__=='__main__':
 t.set_num_threads(1)
 paths=sorted(root.glob('*.npz.pt'));assert len(paths)==6
 rows=sum([control(p) for p in paths],[])
 with open('control.csv','w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 for r in rows:print(r['model'],r['arm'],r['panel'],*[round(r[k],4) for k in ['ratio','skip','skip_perp']])
