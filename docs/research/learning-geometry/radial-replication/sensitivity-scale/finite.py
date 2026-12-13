from compute import *
@t.no_grad()
def measure(path):
 model,seed,a=path.name.split('.')[0].split('-')
 state,mu,L,u,hs=t.load(path,map_location='cpu',weights_only=True)
 m=make(192,model,int(seed),'cpu')
 if a=='F':m.flag=t.nn.Parameter(t.zeros(192))
 m.load_state_dict(state);m=m.double().requires_grad_(False)
 ref=np.load('../xpiecespectrum-v1/'+path.name[:-3]+'.npy')[:,:,1]
 w=t.linalg.solve_triangular(L.T,u[:,None],upper=True).flatten();w=w/w.norm()
 rows=[]
 for i,h in enumerate(hs):
  h=h.double();p=['XSum','arXiv'][i];b=m.body[1];x=h[:,-1]
  _,K,V=b.qkv(b.norm(h[:,:-1])).view(len(h),95,3,3,64).permute(2,0,3,1,4)
  def logits(v):
   q,k,value=b.qkv(b.norm(v)).view(len(v),3,3,1,64).transpose(0,1)
   keys=t.cat([K,k],2)
   z=q@keys.transpose(-1,-2)
   if model=='radial':z=z-.5*keys.square().sum(-1).unsqueeze(2)
   r=v+b.out(((z/8).softmax(-1)@t.cat([V,value],2)).reshape(len(v),192))
   return m.vocab(m.body[2](r+b.ff(r))).log_softmax(-1)
  lp=logits(x)
  t.testing.assert_close(lp,m.vocab(m.body[2](b(h)[:,-1])).log_softmax(-1),atol=1e-9,rtol=1e-9)
  def kl(dx):return (lp.exp()*(lp-logits(x+dx))).sum(1)
  for kind,v in [('raw',w),('white',L@u)]:
   unit=v/v.norm()
   erase=-((x-mu)@w)[:,None]*unit/(unit@w)
   assert ((x-mu+erase)@w).abs().max()<1e-9
   for distance in [.1,.5,1.,2.,'erase']:
    if distance=='erase':
     value=kl(erase)
     if kind=='white':np.testing.assert_allclose(value.numpy(),ref[i],atol=1e-9)
     length=erase.norm(dim=1).square().mean().sqrt().item()
    else:
     length=distance
     value=(kl(unit*distance)+kl(-unit*distance))/2
    rows.append(dict(model=model,source=p,arm=a,axis=kind,distance=distance,rms_length=length,mean_kl=value.mean().item(),median_kl=value.median().item()))
 return rows
t.set_num_threads(1)
paths=sorted(root.glob('*.npz.pt'));assert len(paths)==6
rows=sum([measure(p) for p in paths],[])
with open('finite.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for axis in ('raw','white'):
 for dist in [.1,.5,1.,2.,'erase']:
  sub=[r for r in rows if r['axis']==axis and r['distance']==dist]
  get=lambda a:np.array([[r['mean_kl'],r['rms_length']] for r in sub if r['arm']==a])
  ratios=get('T')/get('B')
  print(axis,dist,ratios.min(0),ratios.max(0))
