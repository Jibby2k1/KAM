"""Generate a cross-document negative control using only training input positions."""
from pathlib import Path
import hashlib,json,os
import numpy as np

ROOT=Path(__file__).resolve().parent
WIDTH=149
VOCAB=2046
N=32768

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def get_inputs():
    manifest={k:h for h,k in (line.split() for line in (ROOT.parent/'xpieceresid-v1'/'RUN.sha256').read_text().splitlines())}
    def load(directory,name):
        path=ROOT.parent/directory/name
        h=sha(path)
        assert h==manifest[name],path
        print(name,h)
        return np.load(path,mmap_mode='r',allow_pickle=False)
    folds=load('xpiecefold-v1','fold.npy')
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
    # Flat order is document index then position. Stable grouping keeps this order.
    source=np.arange(N,dtype=np.int32)//(N//2)
    stratum=(source*4+folds)*VOCAB
    group=(stratum[:,None]+x[:,1:]).ravel()
    prev=x[:,:-1].ravel()
    order=np.argsort(group,kind='stable')
    cuts=np.r_[0,np.flatnonzero(np.diff(group[order]))+1,len(order)]
    out=np.full(len(order),-1,dtype=np.int32)
    rotation_count=0
    for l,r in zip(cuts[:-1],cuts[1:]):
        ix=order[l:r]
        docs=ix//WIDTH
        # Distinct document blocks are contiguous. A shift of max block length
        # separates identical documents in either direction when 2*max <= n.
        maxblock=int(np.diff(np.r_[0,np.flatnonzero(np.diff(docs))+1,r-l]).max())
        if maxblock*2>r-l:continue
        donor=np.roll(ix,-maxblock)
        assert np.all(donor//WIDTH!=docs)
        np.testing.assert_array_equal(group[donor],group[ix])
        out[ix]=prev[donor]
        rotation_count+=1
    # Reconstruct feasibility independently from document/token multiplicities.
    doc_key=(np.arange(N,dtype=np.int32)[:,None]*VOCAB+x[:,1:]).ravel()
    keys,counts=np.unique(doc_key,return_counts=True)
    unique_group=stratum[keys//VOCAB]+keys%VOCAB
    sizes=np.bincount(group,minlength=8*VOCAB)
    highest=np.zeros_like(sizes)
    np.maximum.at(highest,unique_group,counts)
    usable=(sizes>0)&(2*highest<=sizes)
    valid=out!=-1
    np.testing.assert_array_equal(usable[group],valid)
    assert rotation_count==usable.sum()
    assert np.all((out[valid]>=0)&(out[valid]<VOCAB))
    # Exact conditional predecessor histograms, including all repeated counts.
    offset=group[valid]*VOCAB
    np.testing.assert_array_equal(np.sort(offset+prev[valid]),np.sort(offset+out[valid]))
    print('Matching groups (source, fold, current):',rotation_count,'of',int((sizes>0).sum()),'nonempty')
    print('No within-document donations. Exact predecessor histograms for every matched group.')
    full=np.full((N,150),-1,dtype=np.int32)
    full[:,1:]=out.reshape(N,WIDTH)
    for label,sel in [('news',slice(0,N//2)),('med',slice(N//2,None)),('all',slice(None))]:
        v=full[sel,1:]
        matched=v>=0
        n=int(matched.sum())
        changed=int(((v!=x[sel,:-1])&matched).sum())
        print(label,'matched',n,'of',v.size,'(%.4f%%)'%(100*n/v.size),
              'changed',changed,'of matched (%.4f%%)'%(100*changed/n),
              'fallback including pos0',full[sel].size-n)
    return full

if __name__=='__main__':
    os.umask(0o077)
    assert __debug__
    print('sham.py',sha(Path(__file__)))
    result=generate(*get_inputs())
    dest=ROOT/'prev.npy'
    if not dest.exists():
        with dest.open('xb') as f:np.save(f,result,allow_pickle=False)
    check=np.load(dest,allow_pickle=False)
    assert check.shape==(32768,150) and check.dtype==np.int32 and np.all(check[:,0]==-1)
    np.testing.assert_array_equal(check,result)
    print('prev.npy',sha(dest),check.shape,check.dtype)
