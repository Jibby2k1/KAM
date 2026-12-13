"""Construct training-only log c using four disjoint groups of document digests."""
import hashlib
import json
from pathlib import Path
import numpy as np
from reference import fit,prepare,data
from independent import context_reference


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inputs():
    expected={x.split()[1]:x.split()[0] for x in Path('shared.sha256').read_text().splitlines()}
    f=Path('../xpiecemarginal-v1/fold.npy')
    inputs={str(f):sha(f)}
    assert sha(f)==expected['fold.npy']
    labels=np.load(f)
    assert labels.shape==(32768,) and labels.dtype==np.int8
    seen=set()
    parts=[]
    for i,(source,tag) in enumerate([('news','newsfit'),('position','medfit')]):
        folder=Path('../xstep-'+source+'-v1')
        trained=folder/'fit.npy'
        p=folder/'roster.private'
        inputs[str(p)]=sha(p)
        inputs[str(trained)]=sha(trained)
        assert sha(trained)==expected[tag+'.npy']
        w=data(tag)
        assert w.shape==(16384,151)
        ids=[r[1] for r in json.loads(p.read_text())]
        assert len(ids)==len(set(ids))==16384 and seen.isdisjoint(ids)
        seen.update(ids)
        ranks=sorted(range(len(ids)),key=lambda k:hashlib.sha256(('xpiecefold-v1/'+ids[k]).encode()).digest())
        np.testing.assert_array_equal(labels[16384*i+np.array(ranks)],np.arange(len(ids))%4)
        parts.append(w)
    return np.vstack(parts),labels,inputs


def table(w,labels,fold):
    return fit(w[labels!=fold])


def signature(model):
    return hashlib.sha256(b''.join(a.tobytes() for a in model)).hexdigest()


def compute(w,labels):
    assert w.dtype==np.int64
    output=np.full((len(w),w.shape[1]-1),np.nan)
    checks=[]
    for k in range(4):
        held=labels==k
        assert held.sum()==8192
        model=table(w,labels,k)
        digest=signature(model)
        perturbed=w.copy()
        perturbed[held]=(perturbed[held]+1)%2046
        assert digest==signature(table(perturbed,labels,k))
        # Evaluate only the excluded training fold. No development or test data.
        pred=prepare(w[held],model)[0](1.)[0]
        alt=context_reference(w[~held],w[held])[1]
        np.testing.assert_allclose(pred,alt,rtol=0,atol=1e-12)
        output[held]=-pred
        checks.append(dict(fold=k,fit=int((~held).sum()),held=int(held.sum()),
                           table_hash=digest,max_error=float(np.max(np.abs(pred-alt)))))
        print('Verified fold',k,digest,flush=True)
    assert np.isfinite(output).all() and output.max()<=0
    return output,checks


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    w,labels,paths=inputs()
    logs,checks=compute(w,labels)
    out=Path('crossfit.npy')
    if out.exists():np.testing.assert_array_equal(np.load(out),logs)
    else:
        with out.open('xb') as f:np.save(f,logs,allow_pickle=False)
    record=dict(inputs=paths,checks=checks,log_sha256=sha(out),targets=logs.size)
    text=json.dumps(record,indent=2,sort_keys=True)+'\n'
    path=Path('crossfit.json')
    if path.exists():assert path.read_text()==text
    else:
        with path.open('x') as f:f.write(text)
