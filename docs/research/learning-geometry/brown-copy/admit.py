from byte_tape import windows,encode_window
import zipfile,json,numpy as np,re,hashlib
from tokenizers import Tokenizer
from pathlib import Path
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert digest('brown.zip')=='9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6'
tok=Tokenizer.from_file('word.json');stream=Tokenizer.from_file('stream.json')
def vocabulary(t):return [bytes(ord(c)-256 for c in t.id_to_token(i)) for i in range(2,2048)]
v=vocabulary(tok);vf=vocabulary(stream)
def codes(row):
 x=row.astype('<i2').tobytes()
 words=re.findall(r'[^\W_]+',b''.join(v[j] for j in row).decode(errors='replace').casefold())
 return {hash(x[i:i+64]) for i in range(0,len(x)-63,2)}|{hash(' '.join(words[i:i+13])) for i in range(len(words)-12)}
seen=set();refs={}
for p in [Path('../xjoint-responsibility-v1')/(n+'.npy') for n in ['fit','held','joss']]+[Path('../xcountread-'+n+'/held.npy') for n in ['fresh-v2','arxiv-v1']]+[Path('../xcountread-'+d+'-v1')/n/'held.npy' for d in ['domain','match'] for n in ['fineweb','c4','arxiv','pubmed']]:
 refs[str(p)]=digest(p)
 for row in np.load(p):seen.update(codes(row))
z=zipfile.ZipFile('brown.zip')
cats=dict(line.split() for line in z.read('brown/cats.txt').decode().splitlines())
assert len(cats)==500
accepted=[];rows=[]
for file,cat in sorted(cats.items()):
 s=' '.join(w.rsplit('/',1)[0] for w in z.read('brown/'+file).decode('ascii').split())
 batch=[];local=set()
 for window in windows(s):
  e=encode_window(tok,'word-boundary',window)
  if len(window.target.encode())!=256 or len(e['ids'])-e['target_offset']<64 or len(e['ids'])<130:continue
  row=np.array(e['ids'][-129:],dtype=np.int16)-2
  assert row.min()>=0
  bits=codes(row)
  if bits&seen or bits&local:break
  local.update(bits);batch.append(row)
  if len(batch)==4:break
 if len(batch)==4:
  seen.update(local);rows+=batch;accepted.append((file,cat))
print(len(accepted),len(set(t[1] for t in accepted)),flush=True)
assert len(accepted)>=350 and len(set(t[1] for t in accepted))==15
for k in 'WF':
 a=[];sizes=[];starts=[]
 for row in rows:
  x=[]
  for part in (row[:65],row[65:]):
   raw=b''.join(v[i] for i in part)
   ids=list(part) if k=='W' else [j-2 for j in stream.encode(''.join(chr(256+b) for b in raw)).ids]
   assert b''.join((v if k=='W' else vf)[i] for i in ids)==raw
   x.append(ids);sizes.append(len(raw))
  starts.append(len(x[0]));a.append(x[0]+x[1])
 lengths=list(map(len,a));assert max(lengths)<=178
 y=np.full((len(a),max(lengths)),-1,np.int16)
 for i,r in enumerate(a):y[i,:len(r)]=r
 np.savez(k+'brown.npz',x=y,start=starts,size=np.array(sizes).reshape(-1,2),length=lengths)
Path('roster.json').write_text(json.dumps(accepted))
Path('source.json').write_text(json.dumps(refs,indent=2))
