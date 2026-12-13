"""CPU audit of matched teacher training. Run after collecting and scoring."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import csv
import math
import numpy as np

ROOT=Path(__file__).resolve().parent
MODELS=('dot','radial')
SOURCES={'wire':32,'reviews':32,'xsum':48,'arxiv':48,'c4':48}
SEEDS=range(46101,46110)
STEPS=(1024,2048)
ARMS='LTCSH'
PAIRS=[('T',a) for a in 'LCSH']+[('C','L'),('S','L')]
TAIL=.025/120
BLOCK=32*150


def checked(path):
    digest,name=Path(str(path)+'.sha256').read_text().split()
    assert sha256(path.read_bytes()).hexdigest()==digest and Path(name).name==path.name
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def inputs():
    import sham
    raw=ROOT/'receipts'
    assert (raw/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    for line in (ROOT/'RUN.sha256').read_text().splitlines():
        checksum,name=line.split()
        if name.startswith(('newsfit','medfit')):
            path=ROOT.parent/('xpiecelearn-v1' if '-span' in name else 'xradial-scale-v1')/name
        elif name.startswith(('xsum','arxiv','c4')) and name.endswith('.npy'):
            path=ROOT.parent/'xpieceoutside-v1'/name
        else:
            path=ROOT/name
        assert sha256(path.read_bytes()).hexdigest()==checksum,path
    x,fold=sham.get_inputs()
    np.testing.assert_array_equal(fold,np.load(ROOT/'fold.npy'))
    prev=np.load(ROOT/'prev.npy')
    assert prev.dtype==np.int32 and prev.shape==(32768,150)
    np.testing.assert_array_equal(prev,sham.generate(x,fold))
    assert np.all(prev[:,0]==-1)
    # Independently group by source, fold and current token, including the sentinel.
    # The joint multiset completely determines the multiset of teacher distributions.
    changed=0
    for domain,f in product(range(2),range(4)):
        select=(np.arange(len(x))//16384==domain)&(fold==f)
        assert select.sum()==4096
        code=x[select]*2047
        donor=prev[select]
        actual=np.where(donor>=0,np.roll(x[select],1,axis=1),-1)
        np.testing.assert_array_equal(np.sort((code+donor+1).ravel()),np.sort((code+actual+1).ravel()))
        changed+=int((actual!=donor).sum())
    assert changed>0
    print('Verified predecessor and fallback histograms in all 8 source/fold strata, changed positions',changed)


def training():
    raw=ROOT/'receipts'
    names={f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,ARMS)}
    assert {p.name for p in raw.glob('*.npz')}==names
    fields={'init','head','rows','trace'}|{f'eval{step}_{i}' for step,i in product(STEPS,range(5))}
    starts={}
    panels={}
    training_rows={}
    for m,s in product(MODELS,SEEDS):
        file=f'{m}-{s}-L.npz'
        orig=checked(ROOT.parent/'xpieceoutside-v1/receipts'/file)
        genre=checked(ROOT.parent/'xpiecegenres-v1/receipts'/file)
        z={a:checked(raw/f'{m}-{s}-{a}.npz') for a in ARMS}
        for k in ('init','head','rows','trace'):
            np.testing.assert_array_equal(z['L'][k],orig[k])
            np.testing.assert_array_equal(z['L'][k],genre[k])
        for a,r in z.items():
            assert set(r)==fields
            x=r['rows']
            training_rows.setdefault((m,a),[]).append(x[:,0])
            assert x.shape==(2048,7) and np.isfinite(x).all()
            assert (x[:,[0,1,4,5]]>0).all() and np.all(abs(x[:,3])<=1.00001)
            assert ((x[:,2]>=0)&(x[:,2]<=1)).all()
            # Diagnostic ratio only. The probe gradient is detached on every arm.
            np.testing.assert_allclose(x[:,6],.1,rtol=1e-5)
            assert r['trace'].shape==(7,) and len(set(r['trace']))==7
            ident=(r['init'].item(),r['head'].item(),r['trace'][0])
            assert starts.setdefault(s,ident)==ident
            np.testing.assert_array_equal(x[0,[0,1,2,5]],orig['rows'][0,[0,1,2,5]])
            if a=='H':
                np.testing.assert_array_equal(x[0],orig['rows'][0])
            for step,(i,(p,n)) in product(STEPS,enumerate(SOURCES.items())):
                val=r[f'eval{step}_{i}']
                assert val.shape==(n,5) and np.isfinite(val).all() and val.min()>=0
                hits=val[:,[1,3]]
                assert np.all(hits<=BLOCK) and np.all(hits==np.rint(hits))
                if a=='L' and i>=2:
                    np.testing.assert_array_equal(val,orig[f'p{step}_{i-2}'])
                if a=='L' and i<2 and step==2048:
                    np.testing.assert_allclose(val[:,0],genre[f'panel{i}'][:,1]*BLOCK,rtol=0,atol=.005)
                panels.setdefault((m,p,step,a),[]).append(val)
        for j in range(1,7):
            assert len({fit['trace'][j] for fit in z.values()})==5
    assert all(len(set(col))==9 for col in zip(*starts.values()))
    print('Verified 90 training records, 18 L replays, identical first hard losses, H hidden-gradient summaries and 900 evaluation arrays.')
    print('L exact anchors on XSum, arXiv and C4 at both steps. Wire and reviews have historical final double NLL anchors only.')
    history=table('history.csv',('model','arm','end'),320)
    for (m,a),losses in training_rows.items():
        for j in range(32):
            expected=math.fsum(float(x) for v in losses for x in v[64*j:64*(j+1)])/(64*9)
            # analyze.py performs a float32 reduction on the 576 values.
            observed=float(history[m,a,str(64*(j+1))]['hard_train_nll'])
            np.testing.assert_allclose(observed,expected,rtol=2e-6,atol=0)
    print('Verified 320 hard training loss summaries.')
    return {k:np.stack(v) for k,v in panels.items()}


def reference_teacher():
    import torch
    import teacher
    torch.set_num_threads(1)
    rng=np.random.default_rng(48615)
    # Small alphabets exercise both dense and sparse storage, including missing contexts.
    corpus=rng.integers(0,32,size=(480,22))
    corpus[:100]=rng.integers(0,6,size=(100,22))
    fold=np.arange(len(corpus))%2
    test=rng.integers(0,37,size=(12,10))
    test[:5,:6]=rng.integers(0,6,size=(5,6))
    assignment=np.arange(len(test))%2
    prev=np.roll(np.roll(test,1,axis=0),1,axis=1)
    prev[:,0]=-1
    prev[::2,2]=-1
    bank=teacher.Prior([teacher.build(corpus[fold!=f],2) for f in (0,1)],'cpu')
    actual={}
    for a in 'TSCH':
        actual[a]=teacher.distribution(bank,torch.tensor(test),torch.tensor(assignment),torch.tensor(prev),a).numpy()
        np.testing.assert_allclose(actual[a].sum(axis=2),1,atol=1e-6,rtol=0)
        assert np.all(actual[a]>0)
    np.testing.assert_array_equal(actual['H'],actual['T'])
    differs=0
    for r,t in product(range(len(test)),range(test.shape[1])):
        subset=corpus[fold!=assignment[r]]
        now=test[r,t]
        def backoff(y,q):
            freq=np.bincount(y.ravel(),minlength=2046)
            pseudo=2*np.count_nonzero(freq)
            return q if pseudo==0 else (freq+pseudo*q)/(len(y)+pseudo)
        base=np.bincount(subset[:,1:].ravel(),minlength=2046)+.5
        base=backoff(subset[:,1:][subset[:,:-1]==now],base/base.sum())
        for a in 'CTS':
            reference=base
            if a!='C' and prev[r,t]>=0:
                pre=prev[r,t] if a=='S' else test[r,t-1]
                match=(subset[:,:-2]==pre)&(subset[:,1:-1]==now)
                reference=backoff(subset[:,2:][match],base)
            np.testing.assert_allclose(actual[a][r,t],reference,rtol=2e-6,atol=1e-10)
        differs+=int(not np.array_equal(actual['T'][r,t],actual['S'][r,t]))
    assert differs>0
    print('Synthetic full-vocabulary teacher, normalization, unseen contexts, fold exclusion and fallbacks passed.')


def interval(delta,starts,blocks):
    values=np.einsum('ij,jk,ik->i',starts,delta,blocks,optimize=True)/(9*delta.shape[1])
    values.sort()
    def at(q):
        pos=q*(len(values)-1)
        j=int(pos)
        return values[j]+(pos-j)*(values[j+1]-values[j])
    return at(TAIL),at(1-TAIL)


def table(filename,keys,count):
    with (ROOT/filename).open(newline='') as f:
        lines=list(csv.DictReader(f))
    result={tuple(row[k] for k in keys):row for row in lines}
    assert len(result)==len(lines)==count
    return result


def score(data):
    fields=('model','source','step','arm')
    scores=table('scores.csv',fields,100)
    tests=table('tests.csv',fields+('against',),120)
    for (m,p,j,a),v in data.items():
        assert v.shape==(9,SOURCES[p],5)
        row=scores[m,p,str(j),a]
        nll,top1=v[:,:,:2].sum(axis=(0,1))/(9*SOURCES[p]*BLOCK)
        np.testing.assert_allclose([float(row[k]) for k in ('nll','ppl','top1')],
                                   [nll,math.exp(nll),top1],atol=1e-12,rtol=1e-11,err_msg=str(row))
    rng=np.random.default_rng(48612)
    sample=lambda n:rng.multinomial(n,[1/n]*n,120000).astype(float)
    starts=sample(9)
    blocks={p:sample(n) for p,n in SOURCES.items()}
    advances={m:[] for m in MODELS}
    for m,p,j,(a,b) in product(MODELS,SOURCES,STEPS,PAIRS):
        row=tests[m,p,str(j),a,b]
        delta=(data[m,p,j,b][:,:,0]-data[m,p,j,a][:,:,0])/BLOCK
        lo,hi=interval(delta,starts,blocks[p])
        np.testing.assert_allclose([float(row[k]) for k in ('saving','lo','hi')],
                                   [delta.mean(),lo,hi],atol=1e-12,rtol=1e-11,err_msg=str(row))
        wins=int(np.count_nonzero(delta.sum(axis=1)>0))
        passed=bool(lo>0 and wins>=8)
        assert int(row['wins'])==wins and row['passed']==str(passed),row
        if j==2048 and a=='T' and b in 'LCS':
            advances[m].append(passed)
    print('Verified 100 scores and 120 paired contrasts, intervals, favorable starts and decisions.')
    for m,flags in advances.items():
        assert len(flags)==15
        print(m,sum(flags),'of 15 final primary tests. Advances',all(flags))


def synthetic():
    reference_teacher()
    rng=np.random.default_rng(48614)
    for k in (32,48):
        d=rng.normal(size=(9,k))
        starts=rng.multinomial(9,[1/9]*9,100)
        blocks=rng.multinomial(k,[1/k]*k,100)
        direct=[d[np.repeat(np.arange(9),i)[:,None],np.repeat(np.arange(k),j)].mean()
                for i,j in zip(starts,blocks)]
        np.testing.assert_allclose(interval(d,starts,blocks),np.quantile(direct,[TAIL,1-TAIL]))
    print('Explicit crossed resampling passed.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    synthetic()
    inputs()
    score(training())
