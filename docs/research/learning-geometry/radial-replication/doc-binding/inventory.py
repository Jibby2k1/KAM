import ast, re, itertools,json,collections
from pathlib import Path
from tokenizers import Tokenizer
tok=Tokenizer.from_file('../xbyte-neural-v1/stream.json')
vocab={i-2:bytes(ord(c)-256 for c in k) for k,i in tok.get_vocab().items() if i>=2}
def enc(s):return [i-2 for i in tok.encode(''.join(chr(c+256) for c in s.encode()),add_special_tokens=False).ids]
root=Path.home()/'micromamba/envs/neurobench-caiman-1.13.1/lib/python3.11/site-packages'
def inventory():
 allrows=[]
 for pkg in ['networkx','skimage','PIL','imageio','zarr','h5py','bokeh','tifffile','joblib','IPython']:
  stats=collections.Counter()
  for p in sorted((root/pkg).rglob('*.py')):
   if p.is_symlink() or 'vendor' in str(p.relative_to(root)).lower() or p.name.startswith('test_') or any(z in ['tests','test','vendor','_vendor','vendored','_vendored','benchmarks'] or z.startswith('.') for z in p.relative_to(root).parts):continue
   tree=ast.parse(p.read_bytes())
   for f in sorted((n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))),key=lambda n:n.lineno):
    doc=ast.get_docstring(f)
    if not doc:continue
    pos=f.args.posonlyargs+f.args.args
    args=list(zip(pos[len(pos)-len(f.args.defaults):],f.args.defaults))+list(zip(f.args.kwonlyargs,f.args.kw_defaults))
    bs=[(a.arg,d.value) for a,d in args if isinstance(d,ast.Constant) and type(d.value)==bool]
    if len(set(d for n,d in bs))!=2:continue
    stats['opposite']+=1
    m=list(re.finditer(r'(?m)^\s*([a-zA-Z_]\w*)\s*:(?!:)',doc))
    fields={x[1]:doc[x.end():m[j+1].start() if j+1<len(m) else len(doc)].split('\n\n')[0] for j,x in enumerate(m)}
    named=[(n,d) for n,d in bs if n in fields]
    if len(set(d for n,d in named))!=2:continue
    stats['named']+=1
    repeated=[(n,d) for n,d in named if re.search(r'(?i)default(?:s| is| to)?[\s:=,\x60]*(?:is |to )?'+str(d)+r'\b',fields[n])]
    if len(set(d for n,d in repeated))==2:stats['repeat']+=1
    allrows.append((str(p.relative_to(root)),f.lineno,f.name,named,repeated))
  print(pkg,dict(stats))
 Path('inventory.private').write_text(json.dumps(allrows))
if __name__=='__main__':
 for s in ['True','False','yes','no','1','0',' = 1;',' = 0;',' is 1',' is 0']:
  print(s,enc(s))
 inventory()
