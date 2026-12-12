from prefix import *
def measure(logits,labels,H):
 a,b=logits.double().log_softmax(-1).unbind()
 u,v=labels.unbind()
 def get(x,i):return x.gather(1,i[:,None]).squeeze(1)
 t0,t1=-get(a,u),-get(b,v)
 m=(a+b)/2
 D=-m.logsumexp(1)
 l=m+D[:,None]
 shared=-.5*(get(l,u)+get(l,v))
 align=(get(a,u)-get(b,u)+get(b,v)-get(a,v))/4
 assert (abs((t0+t1)/2-shared-D+align)<1e-10).all()
 first=H.argmax(1)
 assert t.equal(first[u],first[v])
 i=first[u]
 A=(a.exp()@H).log();B=(b.exp()@H).log()
 C=(A+B)/2;J=-C.logsumexp(1)
 sa=-get(A,i);sb=-get(B,i)
 geom=-get(C,i)-J
 arith=-get(t.logaddexp(A,B),i)+math.log(2)
 token=-get((l.exp()@H).log(),i)
 assert (abs((sa+sb)/2-geom-J)<1e-10).all()
 assert (D>=J-1e-10).all() and (J>=-1e-10).all()
 return t.stack([sa,sb,geom,arith,token,(t0+t1)/2,shared,D,align,J],1)
@t.no_grad()
def derivative(net,arm,frames,out):
 vocab=json.loads(Path('../xbyte-neural-v1/stream.json').read_text())['model']['vocab']
 head=np.full(2046,-1)
 for w,i in vocab.items():
  if i>=2:head[i-2]=ord(w[0])-256
 H=F.one_hot(t.tensor(head,device='cuda'),256).double()
 for n,(x,mask) in zip(panels[1:],frames[1:]):
  allrows=[]
  for j in range(0,len(mask),16):
   ids=x[:,j:j+16];ok=mask[j:j+16]
   pred=net(ids[:,:,:-1].flatten(0,1).clamp_min(0))[0].reshape(2,len(ok),-1,2046)[:,ok]
   lab=ids[:,:,1:][:,ok]
   z=measure(pred,lab,H)
   assert t.isfinite(z).all()
   flag=(lab[0]!=lab[1])[:,None].double()
   allrows.append(t.stack([z,z*flag],1).cpu().numpy())
  data=np.concatenate(allrows)
  counts=mask.cpu().numpy().reshape(768,-1).sum(1)
  assert counts.min()>0
  out[arm+n]=np.add.reduceat(data,np.r_[0,counts.cumsum()[:-1]],axis=0)
def runlayer(k,seed):
 pass
 frames=[frame(n,'cuda') for n in panels]

 perm=np.random.default_rng(8711).permutation(16384)
 a=np.load('../xbyte-neural-v1/Sfit.npz')['x'].copy()
 b=np.load('../xbyte-shift-v1/Mfit.npz')['x']
 idx=np.random.default_rng(71429).permutation(16384)[:8192]
 a[idx]=b[idx]
 x=t.tensor(a[perm],device='cuda',dtype=t.long)
 out={};models={}

 for arm in ['dot','radial']:
  m=make(arm,seed,'cuda')
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  for j in range(513):
   if j in [0,128,512]:
    h=digest(m.parameters())
    if j==0:
     if arm=='dot':init=h
     else:assert init==h
    if j==512:
     derivative(m,arm,frames,out)
     out[arm]=np.array(h)
    assert h==digest(m.parameters())
    print(k,seed,arm,j,h,flush=True)
   if j==512:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   opt.param_groups[0]['lr']=lr
   a=x[j*32:j*32+32]
   y=m(a[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1)
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()


 for n in panels[1:]:
  a=np.stack([out.pop(arm+n) for arm in ['dot','radial']])
  assert np.isfinite(a).all()
  out[n]=a
 np.savez_compressed('pool'+str(seed)+'.npz',**out)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 if len(sys.argv)==1:raise ValueError()
 else:runlayer(sys.argv[1],int(sys.argv[2]))
