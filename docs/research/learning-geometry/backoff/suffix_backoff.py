"""Reproduce the continuation interpolation with NumPy.

Use extract(old, short_prefix, targets) for one window. These inputs are sequences of nonnegative
integer token IDs. Each target becomes visible only after its prediction. Bank keys never extend
before the first bank token. Concatenate the returned rows for each split. The model probability
vector contains the probability of the actual next token in the corresponding frozen decoder.
Run this file for an example on artificial token IDs.
"""
import hashlib
import numpy as np
GRID=np.array([0,.001,.003,.01,.03,.1,.2,.4,.6,.8])

def weights(old,visible):
    # visible includes previous input at each query, then advances one token per query.
    n=len(old)
    q=np.lib.stride_tricks.sliding_window_view(visible,4)[:,::-1]
    k=np.lib.stride_tricks.sliding_window_view(np.pad(old,(4,0),constant_values=-1),4)[:-1,::-1]
    eq=q[:,None,:]==k
    length=np.cumprod(eq,axis=2).sum(2)
    best=length.max(1)
    def norm(x):return x/x.sum(1,keepdims=True)
    return np.minimum(best,3),[norm(length==best[:,None]),norm(4.**eq.sum(2)),
        norm((length>0)|(best[:,None]==0)),np.full(length.shape,1/n)]

def gain(p,q,a):
    return np.log((1-a)+a*q/p)

def fit_gate(x,p,cal,pc):
    def pred(x,p,m):
        b=x[:,0].astype(int)
        return gain(p[:,None],x[:,2:6],m[b])
    m=np.zeros((4,4))
    for b in range(4):
        mask=x[:,0]==b
        scores=[gain(p[mask,None],x[mask,2:6],v).sum(0) for v in GRID]
        m[b]=GRID[np.argmax(scores,axis=0)]
    options=np.minimum(.9,m[None]*np.array([0,.25,.5,1,1.25])[:,None,None])
    idx=np.argmax([pred(cal,pc,v).sum(0) for v in options],axis=0)
    return options[idx,:,np.arange(4)].T

# The first six fields exactly reproduce the old gate-fitting input.
BIN,Y,LONG,DOT,COPY,FREQ,LENGTH,SUPPORT,TOTAL,TV,HASH,SLOT,SLOT_TV=range(13)
ROUTES=('constant','length','support','adaptive','random','slot')
ARMS=('copy','long','old_long','old_copy',*ROUTES)
MIN=128

def laws(old,visible):
    # No labels. A query contains the four tokens ending at the current predictor.
    bins,(long,dot,copy,freq)=weights(old,visible)
    seen=np.lib.stride_tricks.sliding_window_view(visible,4)[:,::-1]
    keys=np.lib.stride_tricks.sliding_window_view(np.pad(old,(4,0),constant_values=-1),4)[:-1,::-1]
    best=np.cumprod(seen[:,None,:]==keys,axis=2).sum(2).max(1)
    assert np.array_equal(bins,np.minimum(best,3))
    n=(long>0).sum(1)
    m=(copy>0).sum(1)
    assert (n<=m).all() and not ((long>0)&(copy==0)).any()
    # Rotate the selected weights only among the one-token candidate slots.
    # Exact support counts, one-token law and candidate histogram are preserved.
    i,j=(copy>0).nonzero()
    start=m.cumsum()-m
    k=np.arange(len(i))
    other=start[i]+(k-start[i]+m[i]//2)%m[i]
    assert np.array_equal(i[other],i)
    slot=np.zeros_like(long)
    slot[i,j]=long[i,j[other]]
    assert np.array_equal((slot>0).sum(1),n)
    _,idx=np.unique(old,return_inverse=True)
    width=idx.max()+1
    where=idx[None,:]+width*np.arange(len(bins))[:,None]
    def dist(w):
        return np.bincount(where.ravel(),w.ravel(),minlength=len(bins)*width).reshape(len(bins),width)
    d=dist(long)
    tv=.5*np.abs(d-dist(copy)).sum(1)
    stv=.5*np.abs(d-dist(slot)).sum(1)
    # Independent prefix-only variate for the fitted routing sham.
    root=hashlib.sha256(b'kam-routing-sham-v1'+np.array(old,dtype='<i8').tobytes())
    u=[]
    for query in seen:
        h=root.copy()
        h.update(np.array(query,dtype='<i8').tobytes())
        u.append((int.from_bytes(h.digest()[:8],'little')>>11)/2**53)
    return (bins,best,n,m,tv,u,stv),(long,dot,copy,freq,slot)

def extract(old,short_prefix,targets):
    old=np.asarray(old,dtype=np.int64)
    ids=np.r_[np.asarray(short_prefix,dtype=np.int64),np.asarray(targets,dtype=np.int64)]
    i=len(short_prefix)
    if len(old)==0 or i<4 or i==len(ids) or min(old)<0 or min(ids)<0:
        raise ValueError('Need a nonempty bank and targets, at least four preceding tokens and nonnegative IDs.')
    (bins,best,n,m,tv,u,stv),w=laws(old,ids[i-4:-1])
    y=ids[i:]
    L,D,C,F,S=[(a*(old==y[:,None])).sum(1) for a in w]
    return np.column_stack((bins,y,L,D,C,F,best,n,m,tv,u,S,stv))

def binned(x):
    active=x[:,TV]>1.e-12
    two=(x[:,LENGTH]>=3).astype(int)
    support=2*two+(x[:,SUPPORT]>=2)
    code=2*support+(x[:,TV]>.5+1.e-12)
    assert (x[active,LENGTH]>=2).all()
    return active,(np.zeros(len(x),dtype=int),two,support,code)

def solve(base,end,default=0.):
    # Maximize the fit log score. Conventional first tie and no model access.
    delta=end-base
    if not len(base) or not np.any(delta):return float(default)
    assert np.all(base>0) and np.all(end>0)
    if np.sum(delta/base)<=0:return 0.
    if np.sum(delta/end)>=0:return 1.
    l,r=0.,1.
    for _ in range(50):
        v=(l+r)/2
        if np.sum(delta/((1-v)*base+v*end))>0:l=v
        else:r=v
    return (l+r)/2

def train(x,p):
    # Recompute both uncalibrated fitted mass schedules from fit targets alone.
    raw=np.zeros((4,4))
    for j in range(4):
        mask=x[:,BIN]==j
        lookup=x[mask,2:6];prob=p[mask,None]
        scores=[np.log((1-a)+a*lookup/prob).sum(0) for a in GRID]
        raw[j]=GRID[np.argmax(scores,axis=0)]
    a=raw[x[:,BIN].astype(int),2]
    base=(1-a)*p+a*x[:,COPY]
    end=(1-a)*p+a*x[:,LONG]
    active,levels=binned(x)
    tables={}
    prior=[0.]
    for stage,(name,keys) in enumerate(zip(ROUTES[:4],levels)):
        out=[];counts=[]
        for k in range(1<<stage):
            mask=active&(keys==k)
            parent=prior[k//2]
            n=int(mask.sum())
            value=solve(base[mask],end[mask],parent) if n>=MIN or stage==0 else parent
            out.append(float(value));counts.append(n)
        tables[name]=dict(weight=out,n=counts)
        prior=out
    return dict(raw=raw.tolist(),tables=tables)

def predict(x,fitted):
    active,levels=binned(x)
    out={}
    tables=fitted['tables']
    for k,keys in zip(ROUTES[:4],levels):
        out[k]=np.where(active,np.asarray(tables[k]['weight'])[keys],0.)
    # Draw an adaptive weight using fit-cell frequencies matched within the length stratum.
    # Do not permute held rows, which would mix future inputs into the prediction.
    random=np.zeros(len(x))
    for group in (0,1):
        mask=active&(levels[1]==group)
        n=np.array(tables['adaptive']['n'][4*group:4*group+4])
        if n.sum():
            keys=np.searchsorted(n.cumsum(),x[mask,HASH]*n.sum(),side='right')
            random[mask]=np.asarray(tables['adaptive']['weight'])[4*group+keys]
        else:random[mask]=out['length'][mask]
    out['random']=random
    out['slot']=out['adaptive']
    return out

def evaluate(x,p,groups,fitted,gates):
    active,levels=binned(x)
    b=x[:,BIN].astype(int)
    a=gates[b,2]
    old=gates[b,0]
    def loggain(q,m=a):return np.log((1-m)+m*q/p)
    c=x[:,COPY];l=x[:,LONG]
    vals={'copy':loggain(c),'long':loggain(l),'old_long':loggain(l,old),'old_copy':loggain(c,old)}
    alpha=predict(x,fitted)
    for k,v in alpha.items():
        candidate=x[:,SLOT] if k=='slot' else l
        vals[k]=loggain((1-v)*c+v*candidate)
    hit=x[:,FREQ]>0
    for k,v in vals.items():
        m=old if k in ('old_long','old_copy') else a
        np.testing.assert_allclose(v[~hit],np.log1p(-m[~hit]),atol=1e-12)
    def sums(v):return np.bincount(groups,weights=v).tolist()
    total=dict(n=sums(np.ones(len(p))),hits=sums(hit),active=sums(active),base=sums(-np.log(p)),
        base_hit=sums(-np.log(p)*hit),mass=sums(a),old_mass=sums(old),
        absent_penalty=sums(-np.log1p(-a)*(~hit)),old_absent_penalty=sums(-np.log1p(-old)*(~hit)),
        tv=sums(a*x[:,TV]),slot_tv=sums(a*alpha['adaptive']*x[:,SLOT_TV]),
        routing_tv=sums(a*np.abs(alpha['random']-alpha['adaptive'])*x[:,TV]))
    gains={k:dict(all=sums(v),hit=sums(v*hit)) for k,v in vals.items()}
    # Exact partition by how the realized continuation changes.
    kind=np.where(~hit,0,np.where((c>0)&(l==0),1,np.where((l<c-1e-12),2,np.where(l>c+1e-12,3,4))))
    def partition(mask):
        return dict(n=sums(mask),long=sums((vals['long']-vals['copy'])*mask),
            adaptive=sums((vals['adaptive']-vals['copy'])*mask),
            constant=sums((vals['constant']-vals['copy'])*mask),
            original=sums((vals['old_long']-vals['copy'])*mask),
            alpha=sums(alpha['adaptive']*mask))
    categories={k:partition(kind==i) for i,k in enumerate(('absent','lost','diluted','boosted','same'))}
    cells={str(i):partition(active&(levels[-1]==i)) for i in range(8)}
    return dict(totals=total,gains=gains,categories=categories,cells=cells)

def fit(x_fit,p_fit,x_calibration,p_calibration):
    """Estimate the interpolation only from fit rows, then calibrate the historical mass controls."""
    if any((np.asarray(p)<=0).any() or (np.asarray(p)>1).any() for p in (p_fit,p_calibration)):
        raise ValueError('Frozen target probabilities must be positive and at most one.')
    fitted=train(x_fit,np.asarray(p_fit))
    gates=fit_gate(x_fit,np.asarray(p_fit),x_calibration,np.asarray(p_calibration))
    return fitted,gates

if __name__=='__main__':
    old=[2,3,4,5,6,7,8,5,8,9,5,8]
    prefix=[2,3,4,5]
    cases=[extract(old,prefix,[y]) for y in (6,8,9,11)]
    x=np.vstack(cases)
    np.testing.assert_allclose(x[:,LONG],[1.,0.,0.,0.])
    np.testing.assert_allclose(x[:,COPY],[1/3,2/3,0.,0.])
    assert abs(solve(np.array([.2,.8]),np.array([.8,.2]))-.5)<1e-12
    print('Example bank',old)
    print('Visible suffix',prefix)
    print('Long and one-token probabilities for targets 6, 8, 9 and 11')
    print(x[:,[LONG,COPY]])
    print('The sum of log probabilities for opposite two-outcome endpoints is maximized at a half blend.')
