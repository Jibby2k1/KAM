"""Work-weighted, whole-call Cartesian bootstrap for the head transfer panel."""
import hashlib
import io
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError('Run with assertions enabled.')

SEED = 51777
NCALL = 166
GROUP_SHA = 'b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'


def _groups():
    path = Path(__file__).resolve().parent/'intake/fresh-group.npy'
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==GROUP_SHA
    g = np.load(io.BytesIO(b),allow_pickle=False)
    assert g.shape==(1024,) and g.dtype.kind in 'iu'
    assert np.array_equal(np.unique(g),np.arange(NCALL))
    assert np.array_equal(g[::2],g[1::2])
    assert np.max(np.bincount(g))<=20
    return g


def _aggregate(delta):
    """Return per-call sums over original works and call sizes in works."""
    x = np.asarray(delta,dtype=np.float64)
    assert x.shape in ((136,6,4,512),(112,6,4,1024)) and np.isfinite(x).all()
    group = _groups()
    mult = 1024//x.shape[-1]
    keys = group[::mult]
    # Pair means each represent exactly two works in one call.
    order = np.argsort(keys,kind='stable')
    starts = np.r_[0,np.cumsum(np.bincount(keys))[:-1]]
    sums = np.add.reduceat(np.take(x,order,axis=-1),starts,axis=-1)*mult
    return sums,np.bincount(group)


def resample(delta,n=50000,chunk=512):
    """Return n by tests paired draws. Recreate exactly the same stream per family."""
    assert n>0 and chunk>0
    sums,sizes = _aggregate(delta)
    rng = np.random.Generator(np.random.PCG64(SEED))

    def weight(rows,width):
        ix = rng.integers(width,size=(rows,width),dtype=np.int64)
        ix += width*np.arange(rows)[:,None]
        return np.bincount(ix.ravel(),minlength=rows*width).reshape(rows,width)

    tests = len(sums)
    s = weight(n,6)
    o = weight(n,4)
    pairs = (s[:,:,None]*o[:,None,:]).reshape(n,24)
    mat = np.ascontiguousarray(sums.reshape(tests*24,NCALL))
    result = np.empty((n,tests))
    for i in range(0,n,chunk):
        k = min(n-i,chunk)
        calls = weight(k,NCALL)
        denom = (calls@sizes)*24
        v = (calls.astype(float)@mat.T).reshape(k,tests,24)
        result[i:i+k] = np.einsum('ktc,kc->kt',v,pairs[i:i+k])/denom[:,None]
    return result


def sensitivity(delta):
    """Return tests by 166, each column omitting all work from that call."""
    sums,sizes = _aggregate(delta)
    v = sums.mean(axis=(1,2))
    return (v.sum(axis=1,keepdims=True)-v)/(sizes.sum()-sizes)


def _fixture():
    # Literal reference sampling a list of each selected call's row indices.
    # No reuse of fast-path aggregation, denominator, or count matrices.
    g = _groups()
    indices = [np.flatnonzero(g==j) for j in range(NCALL)]
    assert {len(v) for v in indices}=={2,4,6,8,10,12,14,16,18,20}
    rng = np.random.default_rng(880)
    x = rng.normal(size=(112,6,4,1024))
    x[0]=np.bincount(g)[g]  # Detect accidental equal-call weighting.
    x[1]=1.
    x[2]=np.arange(1024)
    y = rng.normal(size=(136,6,4,512))
    y[:112] = (x[...,::2]+x[...,1::2])/2
    n = 23
    stream = np.random.default_rng(51777)
    starts,orders,calls = [stream.integers(k,size=(n,k),dtype=np.int64) for k in (6,4,166)]
    denom = [sum(len(indices[c]) for c in row) for row in calls]
    assert min(denom)<1024<max(denom)
    samples = []
    for data in (x,y):
        got = resample(data,n,chunk=11)
        for block in (1,512):
            np.testing.assert_allclose(resample(data,n,chunk=block),got,atol=1e-12,rtol=0)
        reps = np.repeat(data[[0,1,2,31,99,-1]],1024//data.shape[-1],axis=-1)
        for i,(s,o,c) in enumerate(zip(starts,orders,calls)):
            docs = np.concatenate([indices[j] for j in c])
            sample = np.take(np.take(np.take(reps,s,axis=1),o,axis=2),docs,axis=3)
            np.testing.assert_allclose(got[i,[0,1,2,31,99,-1]],sample.mean((1,2,3)),
                                       rtol=1e-13,atol=1e-12)
        leave = sensitivity(data)
        means = np.repeat(data.mean((1,2)),1024//data.shape[-1],axis=-1)
        for j in range(166):
            np.testing.assert_allclose(leave[:,j],means[:,g!=j].mean(1),rtol=1e-13,atol=1e-12)
        samples.append((got,leave))
    np.testing.assert_allclose(samples[0][0],samples[1][0][:,:112],rtol=1e-13,atol=1e-12)
    np.testing.assert_allclose(samples[0][1],samples[1][1][:112],rtol=1e-13,atol=1e-12)
    print('Synthetic only, frozen grouping metadata. No predictions accessed.')
    print('Verified 166 calls, 512 within-call pairs and 1024 works.')
    print('Literal project resampling matched both shapes, including unequal call sizes.')
    print('Sampled works per draw ranged from',min(denom),'to',max(denom),'in the fixture.')
    print('Verified all 248 x 166 deletion estimates, pairing equivalence and chunk invariance.')


if __name__=='__main__':
    if sys.argv[1:] not in ([],['--self-test']):
        raise SystemExit('Use --self-test.')
    _fixture()
