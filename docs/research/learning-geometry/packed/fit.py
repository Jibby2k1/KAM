from model import *
from pathlib import Path
import sys,json,hashlib

def fit(x):
    x=x.astype(np.int64)
    key=x[:,1:]
    out=[]
    for k in range(3):
        if k:key=x[:,:-k]*V**k+key[:,int(k==2):]
        keys,c=np.unique(key,return_counts=True)
        assert c.sum()==len(x)*(x.shape[1]-max(1,k))
        out.append((keys,c))
    return out

def encode(rows):
    data=bytearray(header.pack(b'WB01',V,len(rows)-1,*([len(k) for k,c in rows]+[0]*(3-len(rows)))))
    for keys,counts in rows:
        for key,c in zip(keys.tolist(),counts.tolist()):
            data.extend((key+((c if c<=127 else 0)<<33)).to_bytes(5,'little'))
            if c>127:data.extend(struct.pack('<I',c))
    return data

toy=np.array([[0,1,2,1],[1,2,1,0],[V-1,V-1,V-1,0]]*130)
t=decode(encode(fit(toy)))
assert t[2][0].max()==V**3-1 and len(t[2][0])==5
for a in [0,1,2,3,V-1]:
    for b in [0,1,2,3,V-1]:
        p=probability(t,a,b,np.arange(V))
        assert p.min()>0 and abs(p.sum()-1)<1e-13
print('fixture passed')
out=Path(sys.argv[1])
x=np.load(sys.argv[2])
assert x.shape==(16384,129) and 0<=x.min()<=x.max()<V
rows=fit(x)
meta={}
for name,subset in [('zero',rows[:1]),('one',rows[:2])]+[('two'+str(m),rows[:2]+[(k[c>=m],c[c>=m])]) for k,c in rows[2:] for m in (16,8,4,2,1)]:
    path=out/(name+'.wb')
    path.write_bytes(encode(subset))
    raw=path.read_bytes()
    tables=decode(raw)
    assert encode([z[:2] for z in tables])==raw
    for row,z in zip(subset,tables):
        for a,b in zip(row,z):np.testing.assert_array_equal(a,b)
    pairs=[len(k) for k,c in subset]
    escapes=[int((c>127).sum()) for k,c in subset]
    assert len(raw)==20+5*sum(pairs)+4*sum(escapes)<=2524152
    meta[name]=dict(bytes=len(raw),pairs=pairs,escapes=escapes,sha256=hashlib.sha256(raw).hexdigest(),arrays=sum(a.nbytes for z in tables for a in z))
print(meta['two1'])
(out/'sizes.json').write_text(json.dumps(meta,indent=2))
