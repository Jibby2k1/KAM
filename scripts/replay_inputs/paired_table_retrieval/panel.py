"""Generated paired lookup tables with an exact conjunctive holdout split."""
from hashlib import sha256
import numpy as np

A, B, QUESTION, ANSWER = 48, 49, 50, 51
VOCAB, FIELD_COUNT = 96, 24
WIDTH, FAR = 64, 96
POSITIONS = np.array([2, 10, 18, 26])
ROLES = {"train": (0, 1), "dev": (2,), "test": (3,)}


def make(rng, n, width, role, four_queries=False):
    x_remainder = rng.integers(4, size=n)
    y_remainder = (rng.choice(ROLES[role], size=n)-x_remainder) % 4
    x = np.stack([rng.choice(6, size=2, replace=False)*4+r for r in x_remainder])
    y = 24 + np.stack([rng.choice(6, size=2, replace=False)*4+r for r in y_remainder])
    x.sort(axis=1)
    y.sort(axis=1)
    # Record order is independent of the rank address and orientation.
    order = rng.random((n,4)).argsort(1)
    record_order = np.argsort(order, axis=1)
    raw = rng.integers(56, VOCAB, (n,width), dtype=np.uint8)
    base = np.broadcast_to(np.array([0, 1, 1, 0], dtype=np.uint8), (n,4)).copy()
    if role == "train":
        random_pattern = rng.random((n,4)).argsort(1) >= 2
        alternate = rng.random(n) < .5
        base[alternate] = random_pattern[alternate]
    base ^= rng.integers(2,size=(n,1),dtype=np.uint8)
    offsets = POSITIONS[None, :] + rng.integers(0,3,size=(n,4))
    ix = np.arange(n)[:,None]
    raw[ix,offsets] = x[ix,order//2]
    raw[ix,offsets+1] = y[ix,order%2]
    raw[ix,offsets+2] = A + base[ix,order]
    # One query per fit episode, all four for evaluated tables.
    query = np.tile(np.arange(4)[None,:], (n,1)) if four_queries else rng.integers(4,size=(n,1))
    words = np.repeat(raw[:,None,:], query.shape[1],axis=1)
    words[:,:,-4] = QUESTION
    words[:,:,-3] = x[ix,query//2]
    words[:,:,-2] = y[ix,query%2]
    words[:,:,-1] = ANSWER
    truth = base[ix,query]
    target = offsets[ix,record_order[ix,query]]+2
    sham_code = np.where((ix+query)%3==0,1,np.where((ix+query)%3==1,2,3))
    sham = offsets[ix,record_order[ix,query^sham_code]]+2
    positions = np.repeat((offsets+2)[:,None,:],query.shape[1],axis=1)
    both = np.stack((words,words.copy()),axis=2)
    table_cells = np.arange(n)[:,None,None],np.arange(query.shape[1])[None,:,None],positions
    both[:,:,1,:][table_cells] = 2*A+1 - both[:,:,1,:][table_cells]
    labels = np.stack((truth,1-truth),axis=2)
    return both, labels, target, sham, positions


def verify(view, role):
    x, y, target, sham, pos = view
    assert x.shape[:3] == y.shape and (pos < x.shape[-1] - 32).all()
    assert np.array_equal(x[:,:,0,-32:],x[:,:,1,-32:])
    assert (target!=sham).all()
    n,q = target.shape
    batch=np.arange(n)[:,None]
    query=np.arange(q)[None,:]
    allowed=ROLES[role]
    for world in (0,1):
        data=x[:,:,world,:]
        target_value=data[batch,query,target]
        assert np.array_equal(target_value,y[:,:,world]+A)
        assert np.array_equal(data[batch,query,target-2],data[:,:,-3])
        assert np.array_equal(data[batch,query,target-1],data[:,:,-2])
        values=data[batch[:,:,None],query[:,:,None],pos]
        tab_x=data[batch[:,:,None],query[:,:,None],pos-2]
        tab_y=data[batch[:,:,None],query[:,:,None],pos-1]-24
        assert (values.sum(-1)==2*A+2*B).all()
        assert np.isin((tab_x+tab_y)%4,allowed).all()
        if role!="train":
            qlabels=y[:,:,world].reshape(n,2,2)
            assert (qlabels.sum(-1)==1).all() and (qlabels.sum(-2)==1).all()
    assert (y[:,:,0]+y[:,:,1]==1).all()


def digest(view):
    h=sha256()
    for v in view:
        h.update(v.tobytes())
    return h.hexdigest()


def fixture():
    for role in ROLES:
        view=make(np.random.default_rng(981),13,WIDTH,role,role!="train")
        verify(view,role)
        assert digest(view)==digest(make(np.random.default_rng(981),13,WIDTH,role,role!="train"))


if __name__ == "__main__":
    fixture()
    for i,width in enumerate((WIDTH,FAR)):
        view=make(np.random.default_rng(812787+i),512,width,"test",True)
        verify(view,"test")
        print(width,digest(view))
