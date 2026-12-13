"""Generate a cross-document negative control using only training input positions."""
from pathlib import Path
import hashlib,json,os
import numpy as np

ROOT=Path(__file__).resolve().parent
WIDTH=150
VOCAB=2046
N=32768

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def get_inputs():
    manifest={k:h for h,k in (line.split() for line in (ROOT.parent/'xpiecedistill-v1'/'RUN.sha256').read_text().splitlines())}
    def load(directory,name):
        path=ROOT.parent/directory/name
        h=sha(path)
        assert h==manifest[name],path
        print(name,h)
        return np.load(path,mmap_mode='r',allow_pickle=False)
    folds=load('xpiecedistill-v1','fold.npy')
    assert folds.shape==(N,) and np.array_equal(np.bincount(folds),[8192]*4)
    seen=set()
    inputs=[]
    for source,(stem,old) in enumerate([('news','news'),('med','position')]):
        x=load('xradial-scale-v1',stem+'fit.npy')
        assert x.shape==(N//2,151)
        inputs.append(x[:,:150].astype(np.int32))
        prior=ROOT.parent/f'xstep-{old}-v1'
        assert sha(prior/'fit.npy')==manifest[stem+'fit.npy']
        docs=[r[1] for r in json.loads((prior/'roster.private').read_text())]
        assert len(docs)==len(set(docs))==N//2 and seen.isdisjoint(docs)
        seen.update(docs)
        ranking=sorted(range(len(docs)),key=lambda i:hashlib.sha256(('xpiecefold-v1/'+docs[i]).encode()).digest())
        np.testing.assert_array_equal(folds.reshape(2,-1)[source,ranking],np.arange(len(docs))%4)
    assert len(seen)==N
    x=np.concatenate(inputs)
    assert x.min()>=0 and x.max()<VOCAB
    return x,folds

def generate(x,folds):
    out=np.full_like(x,-1)
    for group in range(8):
        rng=np.random.Generator(np.random.PCG64([47013,group]))
        ix=np.flatnonzero(folds+4*(np.arange(N)//(N//2))==group)
        assert len(ix)==4096
        original=x[ix].ravel()
        dest=np.arange(original.size)
        donor=rng.permutation(dest)
        bad=np.flatnonzero(donor//WIDTH==dest//WIDTH)
        for i in bad:
            # Exchange with a currently valid pair disjoint from this document.
            while True:
                j=int(rng.integers(original.size))
                if len({i//WIDTH,j//WIDTH,donor[j]//WIDTH})==3:
                    donor[i],donor[j]=donor[j],donor[i]
                    break
        assert np.all(donor//WIDTH!=dest//WIDTH)
        np.testing.assert_array_equal(np.sort(donor),dest)
        changed=original[donor]
        np.testing.assert_array_equal(np.bincount(changed,minlength=VOCAB),
                                      np.bincount(original,minlength=VOCAB))
        out[ix]=changed.reshape(len(ix),WIDTH)
        print(('news','med')[group//4],group%4,'slots',len(dest),'repaired',len(bad),
              'changed',np.sum(changed!=original),'donor_sha256',hashlib.sha256(donor.astype('<i8').tobytes()).hexdigest())
    assert out.min()>=0 and out.max()<VOCAB
    print('changed',np.sum(x!=out),'of',x.size,'%.6f%%'%(100*np.mean(x!=out)))
    return out

if __name__=='__main__':
    os.umask(0o077)
    assert __debug__
    print('perm.py',sha(Path(__file__)),'numpy',np.__version__)
    x,folds=get_inputs()
    result=generate(x,folds)
    path=ROOT/'perm.npy'
    if not path.exists():
        with path.open('xb') as f:np.save(f,result,allow_pickle=False)
    read=np.load(path,allow_pickle=False)
    assert read.shape==(N,WIDTH) and read.dtype==np.int32
    np.testing.assert_array_equal(read,result)
    print('perm.npy',sha(path),read.shape,read.dtype)
