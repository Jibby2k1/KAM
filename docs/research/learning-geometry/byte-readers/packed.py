import numpy as np
import struct
V=2046
header=struct.Struct('<4sHH3I')

def decode(raw):
    magic,v,d,*sizes=header.unpack_from(raw)
    assert magic==b'WB01' and v==V and d<=2 and not any(sizes[d+1:])
    pos=header.size
    tables=[]
    for k,n in enumerate(sizes[:d+1]):
        keys=np.empty(n,np.int64)
        counts=np.empty(n,np.int64)
        for i in range(n):
            word=int.from_bytes(raw[pos:pos+5],'little')
            pos+=5
            keys[i]=word & ((1<<33)-1)
            c=word>>33
            if not c:
                c=struct.unpack_from('<I',raw,pos)[0]
                pos+=4
                assert c>127
            counts[i]=c
        assert np.all(keys[1:]>keys[:-1]) and np.all(keys<V**(k+1))
        ctx,start,types=np.unique(keys//V,return_index=True,return_counts=True)
        totals=np.add.reduceat(counts,start)
        tables.append((keys,counts,ctx,types,totals))
    assert pos==len(raw)
    return tables

def lookup(keys,values,q):
    i=np.minimum(keys.searchsorted(q),len(keys)-1)
    return np.where(keys[i]==q,values[i],0)

def probability(tables,a,b,y):
    keys,c,_,_,total=tables[0]
    p=(lookup(keys,c,y)+.5)/(total[0]+V/2)
    for (keys,c,ctx,t,n),h in zip(tables[1:],(b,a*V+b)):
        types=lookup(ctx,t,h)
        mass=lookup(ctx,n,h)
        hit=lookup(keys,c,h*V+y)
        p=np.where(mass,(hit+types*p)/np.maximum(1,mass+types),p)
    return p

def score(tables,x):
    x=x.astype(np.int64)
    p=probability(tables,x[:,63:127],x[:,64:128],x[:,65:129])
    assert np.all((p>0)&(p<=1))
    return -np.log(p).sum(1)
