import ast,hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
tok=Tokenizer.from_file('../xbyte-neural-v1/stream.json')
vocab={i-2:bytes(ord(c)-256 for c in k) for k,i in tok.get_vocab().items() if i>=2}
def hashes(x):
 return np.lib.stride_tricks.sliding_window_view(x.astype(np.uint64),32,axis=-1)@(np.uint64(2053)**np.arange(32,dtype=np.uint64))
paths=['../xradial-scale-v1/'+s+p for s in ['news','med'] for p in ['fit','held']]+['../xradial-online-v1/'+s for s in ['xsum','bills','arxiv','c4']]+['../xradial-domain-v1/'+s for s in ['arxiv','c4']]+['dev','../xradial-numpy-v1/code']
paths+=['../xradial-tilt-v1/'+p for p in ['scipy','sympy','pandas']]
bank=np.unique(np.concatenate([hashes(np.load(p+'.npy')).ravel() for p in paths]))
root=Path.home()/'micromamba/envs/neurobench-caiman-1.13.1/lib/python3.11/site-packages'
def candidates(path,package):
 if package!='torch':
  yield path.read_bytes()[:4096];return
 tree=ast.parse(path.read_bytes())
 for node in sorted((n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))),key=lambda n:n.lineno):
  s=ast.get_docstring(node,clean=False)
  if s:yield s.encode()[:4096]
seen=set()
np.save('length.npy',np.array([len(vocab[i]) for i in range(len(vocab))]))
for pkg in ['sklearn','matplotlib','torch']:
 rows=[];names=[];base=root/pkg
 print(list(root.glob(pkg+'-*.dist-info')))
 for p in sorted(base.rglob('*.py')):
  if len(rows)==512:break
  r=p.relative_to(base)
  if any(z.startswith('.') or z in {'tests','test','benchmarks','bench','_vendor','vendor','vendored'} for z in r.parts) or p.is_symlink() or p.name.startswith('test_'):continue
  for buf in candidates(p,pkg):
   ids=tok.encode(''.join(chr(c+256) for c in buf),add_special_tokens=False).ids
   if len(ids)<151:continue
   x=np.array(ids[:151],dtype=np.int32)-2
   assert buf.startswith(b''.join(vocab[i] for i in x))
   h=hashes(x)
   if seen.intersection(h) or (bank[bank.searchsorted(h).clip(max=len(bank)-1)]==h).any():continue
   seen.update(h);rows.append(x);names.append(str(r));break
 g=np.unique([n.split('/')[0] for n in names],return_inverse=True)[1]
 print(pkg,len(rows),len(set(g)),np.bincount(g).max())
 np.save(pkg+'.npy',np.stack(rows));np.save(pkg+'-cluster.npy',g)
 Path(pkg+'.private').write_text('\n'.join(names))
