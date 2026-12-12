import sysconfig,sys,hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
tok=Tokenizer.from_file('../xbyte-neural-v1/stream.json')
vocab={i-2:bytes(ord(c)-256 for c in k) for k,i in tok.get_vocab().items() if i>=2}
def hashes(x):
 return np.lib.stride_tricks.sliding_window_view(x.astype(np.uint64),32,axis=-1)@(np.uint64(2053)**np.arange(32,dtype=np.uint64))
paths=['../xradial-scale-v1/'+s+p for s in ['news','med'] for p in ['fit','held']]+['../xradial-online-v1/'+s for s in ['xsum','bills','arxiv','c4']]+['../xradial-domain-v1/'+s for s in ['arxiv','c4']]
paths.append('../xradial-penalty-v1/code');bank=np.unique(np.concatenate([hashes(np.load(p+'.npy')).ravel() for p in paths]))
root=Path(np.__file__).parent
seen=set();rows=[];names=[]
cat=np.load('category.npy')
for p in sorted(root.rglob('*.py')):
 r=p.relative_to(root)
 if set(r.parts)&{'site-packages','test','tests','venv','ensurepip','dist-packages'} or p.is_symlink():continue
 buf=p.read_bytes()[:4096]
 ids=tok.encode(''.join(chr(c+256) for c in buf),add_special_tokens=False).ids
 if len(ids)<151:continue
 x=np.array(ids[:151],dtype=np.int32)-2
 assert buf.startswith(b''.join(vocab[i] for i in x))
 w=cat[x]<2
 if (w[1:]&w[:-1]).sum()<8:continue
 h=hashes(x)
 if seen.intersection(h) or (bank[bank.searchsorted(h).clip(max=len(bank)-1)]==h).any():continue
 seen.update(h);rows.append(x);names.append(str(r))
g=np.unique([n.split('/')[0] for n in names],return_inverse=True)[1]
print(sys.version,len(rows),len(set(g)),np.bincount(g).max())
np.save('code.npy',np.stack(rows));np.save('cluster.npy',g)
Path('modules.private').write_text('\n'.join(names))
w=cat[np.stack(rows)]<2
print(np.bincount((2*w[:,:-1]+w[:,1:]).ravel()))
