"""CPU verification of replay identity, count entropy bins and paired tests."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = dict(wire=32, reviews=32, xsum=48, arxiv=48, c4=48)
MODELS = ('dot','radial')
SEEDS = range(46101,46110)
TESTS = ('Smooth','Weight','SmoothFirst','WeightFirst','FullOriginal',
         'FullDouble','FullRefit','Neural')
N = 2046


def read(path):
    digest, name = Path(str(path)+'.sha256').read_text().split()
    assert digest == sha256(path.read_bytes()).hexdigest() and Path(name).name == path.name
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def source_path(name):
    if name.startswith(('newsfit','medfit')):
        return ROOT.parent / ('xpiecelearn-v1' if '-span' in name else 'xradial-scale-v1') / name
    if name.startswith(('xsum','arxiv','c4')) and name.endswith('.npy'):
        return ROOT.parent / 'xpieceoutside-v1' / name
    return ROOT / name


def verify():
    assert (ROOT/'RUN.sha256').read_bytes() == (ROOT/'receipts/RUN.sha256').read_bytes()
    for line in (ROOT/'RUN.sha256').read_text().splitlines():
        digest,name = line.split()
        assert sha256(source_path(name).read_bytes()).hexdigest() == digest,name
    paths = {f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,'LF')}
    assert paths == {p.name for p in (ROOT/'receipts').glob('*.npz')}
    z = {}
    for m,s,a in product(MODELS,SEEDS,'LF'):
        name = f'{m}-{s}-{a}.npz'
        now = read(ROOT/'receipts'/name)
        residual = read(ROOT.parent/'xpieceresid-v1/receipts'/name)
        anchors = [(residual,2)]
        if a == 'L':
            anchors.append((read(ROOT.parent/'xpiecegenres-v1/receipts'/name),0))
        assert set(now) == {'trace','init','head','rows','coef'} | {
            kind+str(i) for kind in ('panel','cross','bins') for i in range(5)}
        for prior,offset in anchors:
            for key,value in prior.items():
                field = 'panel'+str(int(key[5:])+offset) if key.startswith('panel') else key
                assert now[field].dtype == value.dtype
                np.testing.assert_array_equal(now[field],value,err_msg=f'{name} {key}')
        assert now['rows'].shape == (2048,7) and now['trace'].shape == (7,)
        assert now['coef'].shape == (15,) and np.all(np.isfinite(now['coef']))
        assert np.all((0<=now['coef'][:2]) & (now['coef'][:2]<=1))
        z[m,s,a] = now
    print('Verified 36 L/F training trajectories and dev coefficients, 108 prior residual panels and 36 prior L genre panels.')
    return z


def count_bins(fit,panels):
    """Rebuild full distribution entropies using dense rows for unique held contexts."""
    x,y = fit[:,:-1],fit[:,1:]
    marg = np.bincount(y.ravel(),minlength=N) + .5
    marg /= marg.sum()
    one = np.bincount((x*N+y).ravel(),minlength=N*N).reshape(N,N)
    freq = one.sum(axis=1)
    types = np.count_nonzero(one,axis=1)
    base = ((one + np.maximum(types,1)[:,None]*marg) /
            np.maximum(1, freq+types)[:,None]).astype(np.float32)
    del one
    seen, hits = np.unique(((x[:,:-1]*N + x[:,1:])*N + y[:,1:]).ravel(),return_counts=True)
    prefix = seen // N
    distinct = np.bincount(prefix,minlength=N*N)
    occurrences = np.bincount(prefix,weights=hits,minlength=N*N).astype(np.int64)
    q = np.vstack([p[:,:-1] for p in panels.values()])
    # Absent contexts use the one-token table, represented by negative codes.
    codes = -1-q
    pair = q[:,:-1]*N+q[:,1:]
    codes[:,1:] = np.where(occurrences[pair]>0,pair,codes[:,1:])
    k = np.zeros_like(q)
    k[:,0] = freq[q[:,0]]
    k[:,1:] = occurrences[pair]
    keys,inv = np.unique(codes.ravel(),return_inverse=True)
    entropy = np.empty(keys.size)
    for j in range(0,len(keys),512):
        u = keys[j:j+512]
        rows = base[np.where(u<0,-1-u,u%N)]
        keep = u>=0
        ctx = u[keep]
        if len(ctx):
            total = occurrences[ctx]+distinct[ctx]
            rows[keep] *= (distinct[ctx]/total).astype(np.float32)[:,None]
            lo = prefix.searchsorted(ctx)
            r = np.repeat(np.arange(len(ctx)),distinct[ctx])
            pos = lo[r]+np.arange(len(r))-(np.cumsum(distinct[ctx])-distinct[ctx])[r]
            assert np.all(prefix[pos] == ctx[r])
            rows[np.flatnonzero(keep)[r],seen[pos]%N] += (hits[pos]/total[r]).astype(np.float32)
        prob = rows.astype(float)
        prob /= prob.sum(axis=1,keepdims=True)
        entropy[j:j+len(u)] = -np.einsum('ij,ij->i',prob,np.log(prob))
    h = entropy[inv].reshape(q.shape)
    cell = 6*np.floor(2*h).astype(int)+np.digitize(k,[0,1,7,31,127],right=True)
    result = {}
    j=0
    for panel,w in panels.items():
        sl = slice(j,j+len(w))
        result[panel] = np.stack([np.bincount(cell[sl].ravel(),weights=b[sl].ravel(),minlength=96)
                                  for b in (np.ones_like(h),h,np.log1p(k))],axis=1)
        j += len(w)
    return result


def convex(values):
    # For a fixed count distribution the loss is convex in the neural share.
    rows = sorted(values,key=lambda ab:ab[0])
    for (a,x),(b,y) in zip(rows,rows[1:]):
        if a == b:
            np.testing.assert_allclose(x,y,atol=1e-11,rtol=0)
    for (a,x),(b,y),(c,z) in zip(rows,rows[1:],rows[2:]):
        assert np.all((c-a)*y <= (c-b)*x+(b-a)*z+1e-10)


def check(data):
    fit = np.vstack([np.load(source_path(s+'fit.npy')) for s in ('news','med')]).astype(np.int64)
    panels = {p:np.load(source_path(p+'.npy')).astype(np.int64) for p in SOURCES}
    bins = count_bins(fit,panels)
    common = {}
    for (m,s,a),r in data.items():
        orig,new = r['coef'][:2]
        u,w = data[m,s,'L']['coef'][:2]
        for i,(p,n) in enumerate(SOURCES.items()):
            v,c,b = [r[name+str(i)] for name in ('panel','cross','bins')]
            assert v.shape==(n,7) and c.shape==(n,5) and b.shape==(96,6)
            assert all(np.isfinite(arr).all() for arr in (v,c,b))
            assert np.all(v>=0) and np.all(c>=0)
            np.testing.assert_array_equal(b[:,0],bins[p][:,0])
            np.testing.assert_allclose(b[:,4:6],bins[p][:,1:],atol=1e-7,rtol=1e-10)
            np.testing.assert_array_equal(common.setdefault(p,v[:,[0,2]]),v[:,[0,2]])
            assert b[:,0].sum()==4800*n and np.all(abs(b[:,1])<=2*b[:,0])
            assert np.all(b[:,2]>=0) and np.all(b[:,2]<=b[:,0])
            assert np.all(b[b[:,0]==0]==0)
            np.testing.assert_allclose(b[:,3].sum()/(4800*n),np.mean(v[:,5]-v[:,4]),rtol=0,atol=1e-11)
            convex([(0,v[:,0]),(.5,v[:,3]),(1,v[:,1]),(orig,v[:,4]),(new,c[:,1]),(u,c[:,2])])
            convex([(0,v[:,2]),(.5,c[:,4]),(1,v[:,1]),(orig,c[:,0]),(new,v[:,6]),(w,c[:,3])])
    print('Verified 180 entropy/frequency bin tables, gate contributions, equal-weight crossing and convexity constraints.')
    for m in MODELS:
        b=[data[m,s,'L']['bins0'] for s in SEEDS]
        c=[data[m,s,'L']['bins1'] for s in SEEDS]
        lhs,rhs=np.mean(b,axis=0),np.mean(c,axis=0)
        mass=np.minimum(lhs[:,0]/lhs[:,0].sum(),rhs[:,0]/rhs[:,0].sum())
        valid=mass>0
        assert 0<mass.sum()<=1+1e-12
        print(m,'matched overlap',mass.sum())
        for name,r in [('wire',lhs),('reviews',rhs)]:
            print(name,'matched derivative, gate, gate cost',
                  np.average(r[valid,1:4]/r[valid,:1],axis=0,weights=mass[valid]))


def interval(d,starts,blocks):
    vals=np.einsum('ij,jk,ik->i',starts,d,blocks,optimize=True)/(9*d.shape[1])
    vals.sort()
    def at(q):
        pos=q*(len(vals)-1)
        j=int(pos)
        return vals[j]+(pos-j)*(vals[j+1]-vals[j])
    return at(.025/80),at(1-.025/80)


def test(data):
    with (ROOT/'tests.csv').open(newline='') as f:
        lines=list(csv.DictReader(f))
    rows={(r['model'],r['source'],r['test']):r for r in lines}
    assert len(rows)==len(lines)==80
    rng=np.random.default_rng(48601)
    draw=lambda n:rng.multinomial(n,[1/n]*n,100000).astype(float)
    starts=draw(9)
    blocks={p:draw(n) for p,n in SOURCES.items()}
    passed={k:[] for k in TESTS}
    for m,(i,p) in product(MODELS,enumerate(SOURCES)):
        def part(a,k,j):
            return np.stack([data[m,s,a][k+str(i)][:,j] for s in SEEDS])
        old=part('L','panel',4)
        new=part('L','panel',6)
        smooth=part('L','cross',0)
        weight=part('L','cross',1)
        net=old-new
        shift=weight-smooth
        diffs=[(net+shift)*.5,(net-shift)*.5,old-smooth,old-weight,
               part('F','cross',2)-old,part('F','cross',3)-new,
               part('F','panel',6)-new,part('L','panel',2)-new]
        for name,d in zip(TESTS,diffs):
            row=rows[m,p,name]
            lo,hi=interval(d,starts,blocks[p])
            np.testing.assert_allclose([float(row[k]) for k in ('saving','lo','hi')],
                                       [d.mean(),lo,hi],rtol=1e-11,atol=1e-12,err_msg=str(row))
            wins=int(np.count_nonzero(d.sum(axis=1)>0))
            decision=bool(wins>=8 and lo>0)
            assert int(row['wins'])==wins and row['passed']==str(decision),row
            passed[name].append(decision)
    print('Verified 80 paired contrasts, intervals and gates.')
    for name,values in passed.items():
        print(name,sum(values),'of 10, common',all(values))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    z=verify()
    check(z)
    test(z)
