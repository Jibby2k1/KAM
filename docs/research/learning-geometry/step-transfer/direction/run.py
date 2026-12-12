from study import *
@t.no_grad()
def stats(z,v,w):
 y=w[:,1:].flatten()
 mask=y>=0
 z=z.flatten(0,1).double()
 v=v.flatten(0,1).double()
 d=v-z
 q=z.softmax(1)
 e=(q*d).sum(1)
 a=d.gather(1,y.clamp_min(0)[:,None]).flatten()-e
 k=(q*(z.log_softmax(1)-v.log_softmax(1))).sum(1)
 h=(q*(d-e[:,None]).square()).sum(1)*.5
 l=lambda x:F.cross_entropy(x,y,ignore_index=-1)
 avg=lambda x:(x*mask).sum()/mask.sum()
 return t.stack([avg(a),avg(k),avg(h),l(z)-l(v),l(z),mask.sum()])
def run(seed,arm):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 v=json.loads(Path('../xbyte-neural-v1/stream.json').read_text())['model']['vocab']
 h=tensor([ord(w[0])-256 for w,i in sorted(v.items(),key=lambda z:z[1]) if i>=2])
 H=F.one_hot(h,256).double()
 a,x,u,lab,y=data('fit')
 perm=tensor(np.random.default_rng(8711).permutation(16384))
 ix=t.zeros_like(perm);ix[tensor(np.random.default_rng(71429).permutation(16384)[:8192])]=1
 m=make(arm,seed,dev)
 opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 ev=lambda w:m(w[:,:-1].clamp_min(0))[0]
 c4=data("c4")[0][:,768:]
 ids=np.random.default_rng(72915).permutation(576)[:384].reshape(48,8)
 ci=tensor((ids[:,:,None]*4+np.arange(4)).reshape(48,32))
 ck=tensor(np.repeat(np.arange(8)%2,4))
 vec=t.nn.utils.parameters_to_vector
 hist={}; norms=[]
 rows=[];pars=list(m.parameters())
 for j in range(513):
  if j in [0,128,512]:print(0,j,digest(pars),flush=True)
  if j==512:break
  lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
  opt.param_groups[0]['lr']=lr
  b=perm[j*32:j*32+32];k=ix[b];w=a[k,b]
  z=ev(w)
  native=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten(),ignore_index=-1)
  q=m(x[k,b])[0][t.arange(32,device=dev),u[b]-1]
  loss=native+.025*aux(q,h,lab[k,b],y[b])[0]
  opt.zero_grad(set_to_none=True);loss.backward()
  gn=t.nn.utils.clip_grad_norm_(pars,1.)
  with t.no_grad():
   if j<96 or j%8:
    opt.step()
    continue
   prior=vec([opt.state[p]['exp_avg'] for p in pars])
   hist[j]=prior
   if j<128:
    opt.step()
    continue
   old=vec(pars);g=vec([p.grad for p in pars])
   b2=perm[j*32+32:j*32+64];n=a[ix[b2],b2]
   c=c4[ck,ci[(j-128)//8]]
   before=[z,ev(n),ev(c)]
   opt.step()
   new=vec(pars)
   mom=vec([opt.state[p]['exp_avg'] for p in pars])
   den=vec([opt.state[p]['exp_avg_sq'] for p in pars]).sqrt()/math.sqrt(1-.95**(j+1))+1e-8
   base=old*(1-lr*.01)
   rate=-lr/(1-.9**(j+1))
   d=rate*mom/den
   size=lambda v:v.double().norm()
   length=size(d)
   norm=lambda v:v*(length/size(v))
   raw=rate*.1*g/den
   carried=rate*.9*prior/den
   t.testing.assert_close(base+raw+carried,new,rtol=2e-6,atol=2e-7)
   chunks=[p.numel() for p in pars]
   layer=t.cat([v*(size(target)/size(v).clamp_min(1.e-30)) for target,v in zip(d.split(chunks),(-g/den).split(chunks))])
   variants=[new,base+norm(-g),base+norm(-mom),base+norm(-g/den),base+norm(-prior/den),base+norm(-hist[j-32]/den),base+layer,base+raw,base+carried,base]
   def apply(v):
    for p,r in zip(pars,v.split(chunks)):p.copy_(r.view_as(p))
   values=[];ns=[]
   for v in variants:
    apply(v)
    values.append(t.stack([stats(start,ev(batch),batch) for start,batch in zip(before,[w,n,c])]))
    ns.append(t.stack([size(v-base)/length,size(v-old),t.nn.functional.cosine_similarity(v-base,d,dim=0)]))
   apply(new)
   norms.append(t.stack(ns));rows.append(t.stack(values))
 out=t.stack(rows).cpu().numpy()
 assert np.isfinite(out).all()
 np.savez_compressed(f'{arm}{seed}.npz',rows=out,perm=perm.cpu().numpy(),ids=ids,norms=t.stack(norms).cpu().numpy())
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
