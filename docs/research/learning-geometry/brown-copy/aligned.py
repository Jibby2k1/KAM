from freeze import *
def runcommon(k,seed):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 head=t.tensor(first(k),device='cuda')
 label=k+str(seed)
 w=np.load('weights'+label+'.npz')
 ref=np.load('transfer'+label+'.npz')
 order=np.random.default_rng(seed).permutation(16384)
 x=t.tensor(tape(k,'fit')['x'][order],device='cuda',dtype=t.long)
 v=t.tensor(np.load(base+k+'fitvote.npz')['v'][order],device='cuda')
 out={}
 for q in ('dot','radial'):
  model=replay(k,seed,q,'raw',(x,v),head)
  feats,p,vote,g,cost,rr=extract(k,'brown',model,head)
  np.testing.assert_array_equal(cost.cpu().numpy(),ref[q+'raw'])
  for name in ['scalar','explicit','union','state','sham']:
   a=t.tensor(w[q+name+'weights'],device='cuda')
   z=feats[name]@a[:-1]+a[-1]
   delta=saving(p,vote,z).cpu().numpy()
   np.testing.assert_array_equal(cost.cpu().numpy()-np.bincount(rr.cpu().numpy(),delta,minlength=len(cost)),ref[q+name])
   out[q+name]=delta
  out[q+'p']=p.cpu().numpy()
 np.savez_compressed('common'+label+'.npz',**out)
 print('exact',label)
runcommon(sys.argv[1],int(sys.argv[2]))
