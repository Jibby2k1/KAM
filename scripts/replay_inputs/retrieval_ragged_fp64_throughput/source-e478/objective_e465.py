"""Generated binary64 inputs and a shared analytic packed scoring objective."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch


D=384
BATCH=32
RIDGE=.10
SCALE=20.
MODES=('global_uniform','source_chunk_max','length_bucketed')
BUCKETS=(16,24,32,48,64,96,128,192,256)
PROTOCOL='2c4449c366b817cbdbfa46be974f42314d961b277f395321fea039cf79cb82e1'


@dataclass(frozen=True)
class Source:
    query: np.ndarray
    key: np.ndarray
    offsets: np.ndarray
    anchor: np.ndarray
    mass: np.ndarray
    width: np.ndarray
    matrix: np.ndarray

    @property
    def n(self):
        return len(self.query)

    @property
    def d(self):
        return self.query.shape[1]

    @property
    def arrays(self):
        return self.query,self.key,self.offsets,self.anchor,self.mass,self.width,self.matrix

    @property
    def bytes(self):
        return sum(x.nbytes for x in self.arrays)

    def pin(self):
        digest=sha256()
        for a in self.arrays:
            digest.update(str((a.shape,a.dtype.str)).encode('ascii'))
            digest.update(memoryview(np.ascontiguousarray(a)).cast('B'))
        return digest.hexdigest()


def normal(vec):
    vec/=np.sqrt(np.einsum('ij,ij->i',vec,vec))[:,None]
    return vec


def source(n,d=D):
    rng=np.random.Generator(np.random.PCG64(465113+n))
    w=np.empty(n,np.int64)
    for i in range(n):
        slot=i%100
        low,high=((16,48) if slot<60 else (49,96) if slot<95 else (97,160) if slot<99 else (161,256))
        w[i]=rng.integers(low,high+1)
    w[0],w[-1]=16,256
    offsets=np.r_[0,np.cumsum(w)].astype(np.int64)
    q=normal(rng.standard_normal((n,d)))
    k=np.empty((offsets[-1],d),dtype=np.float64)
    for low in range(0,len(k),16384):
        high=min(low+16384,len(k))
        k[low:high]=normal(rng.standard_normal((high-low,d)))
    anchor=np.empty(len(k),np.float64)
    target=np.zeros(len(k),np.float64)
    for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True)):
        anchor[a:b]=SCALE*np.einsum('ij,j->i',k[a:b],q[i])
        arity=1+i%4
        labels=rng.choice(b-a,size=arity,replace=False)
        target[a+labels]=1./arity
    wg=np.random.Generator(np.random.PCG64(465771+n))
    matrix=wg.standard_normal((d,d))*.01/np.sqrt(d)
    return Source(q,k,offsets,anchor,target,w,matrix)


def calibration(d=D,n=64):
    if n%2 or d<4:
        raise ValueError('e465 complementary-pair calibration geometry')
    w=np.repeat(np.resize(np.array([16,32,64,128],np.int64),n//2),2)
    offsets=np.r_[0,w.cumsum()].astype(np.int64)
    q=np.zeros((n,d),np.float64)
    q[:,0]=1.
    key=np.zeros((offsets[-1],d),np.float64)
    mass=np.zeros(len(key),np.float64)
    for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True)):
        half=(b-a)//2
        key[a:a+half,1]=1.
        key[a+half:b,1]=-1.
        if i%2==0:
            mass[a:a+half]=1./half
        else:
            mass[a+half:b]=1./half
    matrix=np.zeros((d,d),np.float64)
    matrix[0,1]=1e-7
    return Source(q,key,offsets,np.zeros(len(key),np.float64),mass,w,matrix)


@dataclass(frozen=True)
class BatchSpec:
    rows: np.ndarray
    width: int


def layout(widths,mode):
    def chunk(rows,sizing):
        for j in range(0,len(rows),BATCH):
            emitted=rows[j:j+BATCH].astype(np.int64,copy=True)
            yield BatchSpec(emitted,sizing(emitted))
    all_rows=np.arange(len(widths))
    if mode=='global_uniform':
        result=tuple(chunk(all_rows,lambda ignored:int(widths.max())))
    elif mode=='source_chunk_max':
        result=tuple(chunk(all_rows,lambda inds:int(widths[inds].max())))
    elif mode=='length_bucketed':
        lower=0
        pieces=[]
        for upper in BUCKETS:
            rows=np.flatnonzero((widths>lower)&(widths<=upper))
            pieces.extend(chunk(rows,lambda ignored:upper))
            lower=upper
        result=tuple(pieces)
    else:
        raise ValueError('e465 unknown packing mode')
    flat=np.concatenate([s.rows for s in result])
    if not np.array_equal(np.sort(flat),all_rows) or any(np.max(widths[s.rows])>s.width for s in result):
        raise ValueError('e465 complete query and candidate plan capacity')
    return result


@dataclass(frozen=True)
class Packed:
    rows: object
    keys: object
    anchor: object
    mass: object
    valid: object

    @property
    def arrays(self):
        return self.rows,self.keys,self.anchor,self.mass,self.valid

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.arrays)


def expected_bytes(plans,d):
    return sum(len(s.rows)*(8+s.width*(8*d+8+8+1)) for s in plans)


def pack(src,plan):
    result=[]
    for s in plan:
        sizes=(len(s.rows),s.width)
        keys=np.zeros((*sizes,src.d),np.float64)
        prior=np.zeros(sizes,np.float64)
        mass=np.zeros(sizes,np.float64)
        valid=np.zeros(sizes,np.bool_)
        for local,original in enumerate(s.rows):
            a,b=src.offsets[original:original+2]
            length=b-a
            keys[local,:length]=src.key[a:b]
            prior[local,:length]=src.anchor[a:b]
            mass[local,:length]=src.mass[a:b]
            valid[local,:length]=True
        if not np.allclose(mass.sum(axis=1),1.,atol=1e-15,rtol=0) or int(valid.sum())!=int(src.width[s.rows].sum()):
            raise ValueError('e465 exact packed live and target geometry')
        result.append(Packed(s.rows,keys,prior,mass,valid))
    if sum(b.nbytes for b in result)!=expected_bytes(plan,src.d):
        raise ValueError('e465 packed host byte count')
    return tuple(result)


def sync(device):
    if device=='cuda':
        torch.cuda.synchronize()


def upload(packed,device):
    return tuple(Packed(*(torch.from_numpy(a).to(device) for a in b.arrays)) for b in packed)


@torch.inference_mode()
def evaluate(query,tensors,parameter_cpu,device):
    # The timed interval includes W transport and contiguous CPU returns for a SciPy callback.
    sync(device)
    begin=perf_counter()
    w=torch.from_numpy(parameter_cpu).to(device)
    transformed=query@w
    key_grad=torch.empty_like(query)
    per_query_loss=torch.empty(len(query),dtype=torch.float64,device=device)
    for batch in tensors:
        step=transformed.index_select(0,batch.rows)
        scores=batch.anchor+SCALE*torch.bmm(batch.keys,step[:,:,None]).squeeze(2)
        log_term=torch.logsumexp(scores.masked_fill(~batch.valid,-torch.inf),dim=1)
        per_query_loss.index_copy_(0,batch.rows,log_term-(scores*batch.mass).sum(dim=1))
        weights=torch.exp(scores.masked_fill(~batch.valid,-torch.inf) - log_term[:,None])-batch.mass
        derivative=torch.bmm(weights[:,None,:],batch.keys).squeeze(1)
        key_grad.index_copy_(0,batch.rows,derivative)
    loss=per_query_loss.mean()+(RIDGE/2.)*(w*w).sum()
    grad=(SCALE/len(query))*(query.T@key_grad)+RIDGE*w
    scalar=float(loss.item())
    derivative=grad.contiguous().cpu().numpy()
    sync(device)
    return scalar,derivative,perf_counter()-begin


def independent(src,w):
    grad=np.zeros_like(w)
    ordinary=[]
    for i,(a,b) in enumerate(zip(src.offsets[:-1],src.offsets[1:],strict=True)):
        q=src.query[i]
        k=src.key[a:b]
        z=np.array([src.anchor[a+j]+SCALE*(q@w@kv) for j,kv in enumerate(k)])
        shift=float(z.max())
        e=np.exp(z-shift)
        p=e/e.sum()
        mass=src.mass[a:b]
        ordinary.append(shift+float(np.log(e.sum()))-float(z@mass))
        grad+=SCALE*np.outer(q,k.T@(p-mass))
    return float(np.mean(ordinary)+RIDGE*np.sum(w*w)/2),grad/src.n+RIDGE*w
