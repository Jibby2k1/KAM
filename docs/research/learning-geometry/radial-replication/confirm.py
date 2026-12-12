from train import *
def toggle(m,mask):
 for i,h in enumerate(m.body[:2]):
  h.arm='radial'
  h.forward=(alt if mask&(1<<i) else Block.forward).__get__(h,Block)
@t.no_grad()
def evaluate(m,x):
 losses=[]
 for w in x.split(32):
  z=m(w[:,:-1])[0]
  losses.append(F.cross_entropy(z.double().flatten(0,1),w[:,1:].flatten(),reduction='none').reshape(len(w),-1).mean(1))
 return t.cat(losses).cpu().numpy()
def main(seed,pair):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 source=['news','med'][pair]
 fit,held,other=[t.tensor(np.load(n+'.npy'),device='cuda',dtype=t.long) for n in [source+'fit',source+'held',['med','news'][pair]+'held']]
 assert fit.shape==(16384,151) and held.shape==other.shape==(4096,151)
 perm=t.tensor(np.random.default_rng(801262).permutation(16384),device='cuda')
 out={}
 for arm,mask in [('dot',0),('radial',3)]:
  m=make(arm,seed,'cuda')
  assert sum(p.numel() for p in m.parameters())==635742
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  for j in range(513):
   if j in (0,128,256,512):
    print(arm,j,digest(m.parameters()),flush=True)
    if j:out[arm+str(j)]=evaluate(m,held)
   if j==512:break
   opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   w=fit[perm[32*j:32*(j+1)]]
   z=m(w[:,:-1])[0]
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  out[arm+'other']=evaluate(m,other)
  for k in [1,2,3]:
   toggle(m,mask^k)
   out[arm+'edit'+str(k)]=evaluate(m,held)
  toggle(m,mask)
  np.testing.assert_array_equal(out[arm+'512'],evaluate(m,held))
 assert all(np.isfinite(u).all() for u in out.values())
 np.savez_compressed(f'pair{pair}_{seed}.npz',**out)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
