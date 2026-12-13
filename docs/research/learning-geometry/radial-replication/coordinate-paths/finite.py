from routes import *
import csv
@t.no_grad()
def inspect(path):
 model,seed,a=path.name.split('.')[0].split('-')
 state,mu,L,u,hs=t.load(path,map_location='cpu',weights_only=True)
 m=make(192,model,int(seed),'cpu')
 if a=='F':m.flag=t.nn.Parameter(t.zeros(192))
 m.load_state_dict(state);m=m.double().requires_grad_(False)
 ref=np.load('../xpiecespectrum-v1/'+path.name[:-3]+'.npy')[:,:,1]
 records=[]
 for j,h in enumerate(hs):
  h=h.double();x=h[:,-1];b=m.body[1]
  c=t.linalg.solve_triangular(L,(x-mu).T,upper=False).T@u
  alt=x-c[:,None]*(L@u)
  def attention(v):
   tmp=h.clone();tmp[:,-1]=v
   Q,K,V=b.qkv(b.norm(tmp)).reshape(len(h),96,3,3,64).permute(2,0,3,1,4).unbind(0)
   z=Q[:,:,-1:]@K.transpose(-1,-2)
   if model=='radial':z=z-.5*K.square().sum(-1).unsqueeze(-2)
   return b.out(((z/8).softmax(-1)@V).reshape(len(h),192))
  raw,changed=attention(x),attention(alt)
  def end(r):return m.vocab(m.body[2](r+b.ff(r))).log_softmax(-1)
  orig=end(x+raw)
  native=m.vocab(m.body[2](b(h)[:,-1])).log_softmax(-1)
  t.testing.assert_close(orig,native,atol=1e-9,rtol=1e-9)
  def kl(r):return (orig.exp()*(orig-end(r))).sum(1).numpy()
  s,k,f=kl(alt+raw),kl(x+changed),kl(alt+changed)
  np.testing.assert_allclose(f,ref[j],atol=1e-9,rtol=1e-8)
  vals=np.array([s,k,f]).mean(1)
  S,K,J=vals
  records.append(dict(model=model,arm=a,panel=['XSum','arXiv'][j],n=len(h),skip=S,attention=K,joint=J,interaction=J-S-K,skip_share=(S+J-K)/(2*J),skip_ratio=S/J,attention_ratio=K/J))
 return records
if __name__=='__main__':
 t.set_num_threads(1)
 paths=sorted(root.glob('*.npz.pt'))
 assert len(paths)==6
 rows=sum([inspect(p) for p in paths],[])
 with open('finite.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for k in ['skip_share','skip_ratio','attention_ratio']:
  x=[r[k] for r in rows];print(k,min(x),max(x))
