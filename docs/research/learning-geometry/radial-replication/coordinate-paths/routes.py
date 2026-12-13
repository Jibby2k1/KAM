import sys
from pathlib import Path
root=Path('sign')
sys.path.insert(0,str(root.resolve()))
from jac import *
def analyze(m,h,dx):
 b=m.body[1];x=h[-1]
 Q,K,V=b.qkv(b.norm(h)).reshape(len(h),3,3,64).permute(1,2,0,3).unbind(0)
 q=Q[:,-1]
 dq,dk,dv=(b.qkv.weight@(normalization(b.norm,x)@dx)).reshape(3,3,64).unbind(0)
 radial=b.arm=='radial'
 def probs(q,K,normkeys):
  z=(K@q.unsqueeze(-1)).squeeze(-1)
  if radial:z=z-.5*normkeys.square().sum(-1)
  return (z/8).softmax(-1)
 P=probs(q,K,K)
 avg=(P[:,None,:]@V).squeeze(1)
 y=x+b.out(avg.flatten())
 query=(K@dq.unsqueeze(-1)).squeeze(-1)/8
 qa=(((P*query)[:,None,:])@(V-avg[:,None,:])).squeeze(1)
 common=P[:,-1,None]*(V[:,-1]-avg)/8
 key=common*(q*dk).sum(1,keepdim=True)
 norm=-common*(K[:,-1]*dk).sum(1,keepdim=True) if radial else key*0
 val=P[:,-1,None]*dv
 H=t.cat([dx[None],t.stack([qa,key,norm,val]).flatten(1)@b.out.weight.T])
 def end(v):return m.vocab(m.body[2](v+b.ff(v)))
 w=b.ff[1](b.ff[0](y))
 slope=.5*(1+t.erf(w/math.sqrt(2)))+w*t.exp(-w*w/2)/math.sqrt(2*math.pi)
 ff=((H@normalization(b.ff[0],y).T)@b.ff[1].weight.T*slope)@b.ff[3].weight.T
 D=(H+ff)@normalization(m.body[2],y+b.ff(y)).T@m.vocab.weight.T
 def fd(e):
  qq,kk,vv=b.qkv(b.norm(x+e*dx)).view(3,3,64).unbind(0)
  moved=t.cat([K[:,:-1],kk[:,None,:]],1)
  choices=t.stack([probs(qq,K,K),probs(q,moved,K),probs(q,K,moved)])
  a=(choices[:,:,None,:]@V).squeeze(2)
  movedval=avg+P[:,-1,None]*(vv-V[:,-1])
  new=t.cat([(y+e*dx)[None],x+b.out(t.cat([a,movedval[None]]).flatten(1))])
  return end(new)
 e=1.e-5
 error=float(((fd(e)-fd(-e))/(2*e)-D).abs().max())
 assert error<1.e-6,error
 p=end(y).softmax(0);C=D-(D@p)[:,None]
 return ((C*p)@C.T).numpy(),error
@t.no_grad()
def main(path):
 model,seed,a=path.name.split('.')[0].split('-')
 state,mu,L,u,hs=t.load(path,map_location='cpu',weights_only=True)
 m=make(192,model,int(seed),'cpu')
 if a=='F':m.flag=t.nn.Parameter(t.zeros(192))
 m.load_state_dict(state);m=m.double().requires_grad_(False)
 rows=[];errors=[]
 for panel in hs:
  for h in panel.double():
   g,err=analyze(m,h,L@u)
   errors.append(err);rows.append(g)
 data=np.array(rows).reshape(2,64,5,5)
 ref=np.load('../xpiecespectrum-v1/'+path.name[:-3]+'.npy')[:,:,3]
 np.testing.assert_allclose(data.sum((2,3)),ref,atol=1e-10,rtol=1e-8)
 np.save(path.name+'.npy',data)
 print(path.name,max(errors),flush=True)
if __name__=='__main__':
 t.set_num_threads(1)
 for p in sorted(root.glob('*.npz.pt')):main(p)
