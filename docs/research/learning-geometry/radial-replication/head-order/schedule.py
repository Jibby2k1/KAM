import numpy as np
def epochs(seed,order):
    assert 52901<=seed<=52912 and 0<=order<4
    def shuffle(x,key):
        return np.random.Generator(np.random.PCG64([52931,int(seed),key])).permutation(x)
    deck=shuffle(32768,0)
    first=np.concatenate([shuffle(deck[:4096],1+order//2),shuffle(deck[4096:],3+order%2)])
    return [first,shuffle(32768,5)]
if __name__=='__main__':
    import hashlib
    for s in range(52901,52913):
        v=np.array([epochs(s,o) for o in range(4)])
        assert all(np.array_equal(np.sort(y),np.arange(32768)) for e in v for y in e)
        assert np.unique(v[:,1],axis=0).shape[0]==1
        for i in range(4):
            for j in range(4):
                for k,r in [(2,slice(None,4096)),(1,slice(4096,None))]:
                    a,b=v[i,0,r],v[j,0,r]
                    assert np.array_equal(np.sort(a),np.sort(b))
                    assert np.array_equal(a,b)==((i&k)==(j&k))
        print(s,hashlib.sha256(v.astype('<i8').tobytes()).hexdigest())
