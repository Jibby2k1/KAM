from inventory import *
import numpy as np
def hashes(x):
 return np.lib.stride_tricks.sliding_window_view(x.astype(np.uint64),32,axis=-1)@(np.uint64(2053)**np.arange(32,dtype=np.uint64))
paths=['../xradial-scale-v1/'+s+p for s in ['news','med'] for p in ['fit','held']]+['../xradial-online-v1/'+s for s in ['xsum','bills','arxiv','c4']]+['../xradial-domain-v1/'+s for s in ['arxiv','c4']]+['dev','../xradial-numpy-v1/code']
paths+=['../xradial-tilt-v1/'+p for p in ['scipy','sympy','pandas']]+['../xradial-residual-v1/'+p for p in ['sklearn','matplotlib','torch']]
bank=np.unique(np.concatenate([hashes(np.load(p+'.npy')).ravel() for p in paths]))
def make(fn,ks,which,order,flip,foil,q):
 actual=[int(k[1])^flip for k in ks]
 lines=['%s = %d;'%(k[0],a) for k,a in zip(ks,actual)][::1-2*order]
 other=['aux_left = %d;'%foil,'aux_right = %d;'%(1-foil)]
 s='Function '+fn+'\n'+'\n'.join(other+lines if which else lines+other)+'\nRead the settings given above. The value of '+ks[q][0]+' is '
 z=enc(s)
 assert enc(s+str(actual[q]))==z+[48+actual[q]]
 return z
used=set();kept=[];allx=[];lens=[];seen=set();reject=collections.Counter()
for path,line,fn,named,repeated in json.loads(Path('inventory.private').read_text()):
 for ks in itertools.combinations(named,2):
  if ks[0][1]==ks[1][1] or any(k[0] in ['aux_left','aux_right'] for k in ks):continue
  key=(path,tuple(sorted(k[0] for k in ks)))
  if key in used:continue
  zz=[make(fn,ks,*v) for v in itertools.product(range(2),repeat=5)]
  if max(map(len,zz))>150:reject['long']+=1;continue
  x=np.array([z+[0]*(150-len(z)) for z in zz]).reshape((2,)*5+(150,))
  for dim in [2,3]:
   diff=np.diff(x,axis=dim)!=0
   assert (diff.sum(-1)==2).all() and np.all(np.isin(x.take(0,axis=dim)[np.squeeze(diff,axis=dim)],[48,49]))
   for ix,z in enumerate(zz):
    assert len(z)-1-np.flatnonzero(x.reshape(32,-1)[ix]!=x.reshape(32,-1)[ix^(1<<(4-dim))])[-1]>=16
  h=np.unique(np.concatenate([hashes(np.array(z)) for z in zz]))
  if (bank[bank.searchsorted(h).clip(max=len(bank)-1)]==h).any():reject['overlap']+=1;continue
  if any(tuple(z) in seen for z in zz):reject['duplicate']+=1;continue
  used.add(key);seen.update(tuple(z) for z in zz)
  kept.append((path,line,fn,ks,all(k in repeated for k in ks)))
  allx.append(x.reshape(32,150));lens.append(list(map(len,zz)))
  break
g=np.unique([r[0] for r in kept],return_inverse=True)[1]
print('Functions, modules, both repeated, exclusions',len(kept),len(set(g)),sum(r[-1] for r in kept),reject)
print(collections.Counter(r[0].split('/')[0] for r in kept))
print('Lengths',np.min(lens),np.max(lens))
Path('pairs.private').write_text(json.dumps(kept))
np.savez('panel.npz',x=np.array(allx),length=np.array(lens))
np.savez('labels.npz',g=g,first=np.array([int(r[3][0][1]) for r in kept]))
