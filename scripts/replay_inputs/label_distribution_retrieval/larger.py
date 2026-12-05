"""Generate the separate nine-record held test without changing fit tapes."""
from hashlib import sha256
import numpy as np

from panel import A, ANSWER, FIELD_COUNT, QUESTION, VOCAB


def panel(n=512, seed=624991):
    rng = np.random.default_rng(seed)
    res_x = rng.integers(4, size=n)
    res_y = (3 - res_x) % 4
    x = np.stack([rng.choice(6, 3, replace=False)*4+r for r in res_x])
    y = FIELD_COUNT + np.stack([rng.choice(6, 3, replace=False)*4+r for r in res_y])
    x.sort(axis=1)
    y.sort(axis=1)
    order = rng.random((n,9)).argsort(1)
    inverses = order.argsort(1)
    array = rng.integers(56, VOCAB, (n,128), dtype=np.uint8)
    offsets = 2 + np.arange(9)[None, :]*8 + rng.integers(0,3,(n,9))
    indices = np.arange(n)[:,None]
    # Independent opaque balanced-up-to-one table labels rather than a 3x3 parity shortcut.
    labels = (rng.random((n,9)).argsort(1) < 4).astype(np.uint8)
    labels ^= rng.integers(2,size=(n,1),dtype=np.uint8)
    array[indices,offsets] = x[indices,order//3]
    array[indices,offsets+1] = y[indices,order%3]
    array[indices,offsets+2] = A+labels[indices,order]
    ranks = np.broadcast_to(np.arange(9),(n,9))
    xq = x[indices,ranks//3]
    yq = y[indices,ranks%3]
    target = offsets[indices,inverses]+2
    # Wrong slots vary independently of the payload and hold all address features available.
    wrong = offsets[indices,inverses[indices,(ranks+1+((indices+ranks)%8))%9]]+2
    sample = np.repeat(array[:,None,:],9,axis=1)
    sample[:,:,-4] = QUESTION
    sample[:,:,-3] = xq
    sample[:,:,-2] = yq
    sample[:,:,-1] = ANSWER
    flipped = sample.copy()
    flipped[np.arange(n)[:,None,None],np.arange(9)[None,:,None],(offsets+2)[:,None,:]] = (
        2*A+1-flipped[np.arange(n)[:,None,None],np.arange(9)[None,:,None],(offsets+2)[:,None,:]])
    result = np.stack((sample,flipped),axis=2)
    truth = np.stack((labels,1-labels),axis=2)
    positions = np.repeat((offsets+2)[:,None,:],9,axis=1)
    assert np.array_equal(sample[:,:,-48:],flipped[:,:,-48:])
    assert np.array_equal(sample[indices,ranks,target], A+labels)
    assert np.array_equal(flipped[indices,ranks,target], A+1-labels)
    assert np.array_equal(sample[indices,ranks,target-2],xq)
    assert np.array_equal(sample[indices,ranks,target-1],yq)
    assert (target != wrong).all()
    assert (((x[:,:,None]+y[:,None,:]) % 4)==3).all()
    return result,truth,target,wrong,positions


if __name__=="__main__":
    data=panel()
    print(sha256(b"".join(v.tobytes() for v in data)).hexdigest())
