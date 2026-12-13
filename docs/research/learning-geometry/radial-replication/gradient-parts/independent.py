"""Independent CPU audit of position-wise vocabulary gradient decompositions and paired block tests."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import ast,csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'xpiecefrequency-v1'
RAW=ROOT/'receipts'
MODELS=('dot','radial')
FORMAT=ROOT.parent/'xpieceformat-v1'
SOURCES=('wire','reviews','xsum','arxiv','c4')
CTX=ROOT.parent/'xpiececontext-v1'
PREV=ROOT.parent/'xpieceprefixtrust-v1'
ARMS='C'
SEEDS=range(46101,46110)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def checked(path):
    h,name=Path(str(path)+'.sha256').read_text().split()
    assert digest(path)==h and Path(name).name==path.name
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def locate(name):
    for base in [ROOT,CTX,OLD,FORMAT,ROOT.parent/"xpiecemarginal-v1",ROOT.parent/'xpieceoutside-v1',ROOT.parent/'xradial-scale-v1',ROOT.parent/'xpiecelearn-v1']:
        if (base/name).is_file():
            return base/name
    raise FileNotFoundError(name)

def inputs():
    assert digest(CTX/'RUN.sha256')=='b866ab0664bad1954256816cb0b60a7e38a8aafc63b61e7067320eb5ca9d36ac'
    assert digest(ROOT/'PLAN.md')=='0181b9c54316e281c9dbc805eaf3b0c1f7ed8178ef3073ecdab6bb7de66efc2e'
    for h,name in map(str.split,(CTX/'RUN.sha256').read_text().splitlines()):
        if name.endswith(('.npy','.npz')):assert digest(locate(name))==h,name
    assert digest(ROOT/'RUN.sha256')=='1b184569e8e0ac012259d58f506522b111340ce6c0b4403e26438d084712eb66'
    for prev,h in [(PREV,'052ca90d928da6fe4b48cf76da7bde2ad1122bc9046ad857980231f83fc13099'),(CTX,'d9d0368d6bb949c3ac8823f0c763b50aad33dbf0b98a892d17cc3f92505e857a'),(OLD,'d6694e865289c1f8ac49c9345011b4732756a851965d90b9da47c98cff6eaaf6')]:
        path=ROOT.parent.parent/'receipts'/('kam-'+prev.name+'.json')
        assert digest(path)==h
        logs=json.loads(path.read_text())['hashes']
        for m,i in product(MODELS,SEEDS):
            receipt=f'receipts/{m}-{i}-C.npz.sha256'
            assert digest(prev/receipt)==logs[receipt]
    assert digest(FORMAT/'SEAL.sha256')=='53053b001bd33bd1d017b64dba8fbeabe166a3b79a726c8b1833bd6be1e5eab3'
    assert digest(OLD/'RUN.sha256')=='c088a65c3c202adbdd7d7f98520ee2f1ea97a6af7da4a1021227b3af72fa6546'
    for line in (FORMAT/'SEAL.sha256').read_text().splitlines():
        h,name=line.split()
        assert digest(FORMAT/name)==h,name
    baseline={name:h for h,name in map(str.split,(OLD/'RUN.sha256').read_text().splitlines())}
    for name,h in baseline.items():
        if name.endswith('.npy'):
            assert digest(locate(name))==h,name
    if '--inputs-only' not in sys.argv:assert (ROOT/'RUN.sha256').is_file()
    if (ROOT/'RUN.sha256').exists():
        for line in (ROOT/'RUN.sha256').read_text().splitlines():
            h,name=line.split()
            assert digest(locate(name))==h,name
    def load(stem):
        return np.load(locate(stem+'.npy'),allow_pickle=False)
    train=np.vstack([load(s+'fit') for s in ('news','med')])
    freq=np.bincount(train[:,1:].ravel(),minlength=2046)
    assert train.shape==(32768,151) and freq.sum()==4915200
    np.testing.assert_array_equal(freq,load('freq'))
    rare=freq<10
    assert digest(ROOT.parent/'xbyte-neural-v1'/'stream.json')=='2b1af91495ab50e0842ceb98b7fe2abbbdfb22f7bfb581134aa8a535815741d4'
    vocab=json.loads((ROOT.parent/'xbyte-neural-v1'/'stream.json').read_text())['model']['vocab']
    ids={i-2:bytes(ord(c)-256 for c in s) for s,i in vocab.items() if i>=2}
    flags=np.array([(ids[i]==b'@',10 in ids[i],len(ids[i])==1) for i in range(2046)])
    np.testing.assert_array_equal(flags,load('flags'))
    np.testing.assert_array_equal(flags[:,2],load('single'))
    assert digest(FORMAT/'RUN.sha256')=='c6372dc1310644457636304142676413bbf865fb5fdc81381862bc47499c8902'
    assert digest(locate('views.npz'))==digest(FORMAT/'views.npz')
    assert digest(locate('external.npy'))=='16bd0e2d8b02d7f4c448ca396b131ae703ff028affcc5c9971aff07a7ca0ae5e'
    assert digest(locate('fit.npy'))=='f4a1fb1137f9200bb17b61cbefd65165ea3dcc806d6f5f1e178cc10d4b48268a'
    assert digest(locate('valid.npy'))=='e511f07cc82c5f1f366c1031ad0471a7737fedce8d046473faa1c5c66c7402bb'
    for src in ['news','med']:
        a=np.load(ROOT.parent/'xradial-scale-v1'/(src+'held.npy'))
        for stem,w,h in [('fit',16896,2048),('valid',18944,1024)]:
            j=0 if src=='news' else h
            np.testing.assert_array_equal(a[w:w+h],load(stem)[j:j+h])
    lens=np.array([len(ids[i]) for i in range(2046)])
    with np.load(locate('views.npz'),allow_pickle=False) as d:
        np.testing.assert_array_equal(lens,d['width'])
    assert rare.sum()==208
    return [load(k) for k in SOURCES],rare,lens,rare[load('dev')[:,1:]].mean()

def jobs():
    assert (RAW/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    jobs=(RAW/'base.jobs').read_text().splitlines()
    assert 6<=len(jobs)<=8 and jobs==(ROOT/'submitted.log').read_text().splitlines()[-len(jobs):]
    accounts={}
    indices=[]
    for job in jobs:
        j,a,seq=job.split(maxsplit=2)
        assert j not in accounts and a in ('uf-dsi','uf-sps','joel.harley')
        accounts[j]=a
        idx=ast.literal_eval(seq)
        indices.extend(idx)
        log=(RAW/f'slurm-{j}.out').read_text().splitlines()
        expected={f'{MODELS[k//9]}-{46101+k%9}-{arm}.npz complete' for k in idx for arm in ARMS}
        assert expected.issubset(log)
    assert sorted(indices)==list(range(18)) and list(accounts.values()).count('uf-sps')<=2
    seconds=0
    for line in (RAW/'base.accounting').read_text().splitlines():
        j,state,rc,a,s,tres=line.split('|')
        assert accounts.pop(j)==a and state=='COMPLETED' and rc=='0:0' and int(s)>0
        assert 'gres/gpu=1' in tres.split(',')
        seconds+=int(s)
    assert not accounts
    print('Verified',len(jobs),'single-GPU jobs and all fit assignments. GPU seconds',seconds)

MAP=ROOT.parent/'xpiecegradientmap-v1'
def close(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=False)

def csv_index(name,fields,n):
    with (ROOT/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
    indexed={tuple(r[k] for k in fields.split()):r for r in rows}
    assert len(rows)==len(indexed)==n
    return indexed

def read_jobs():
    panels,rare,_,_=inputs()
    jobs()
    assert digest(MAP/'RUN.sha256')=='4b40d8c86d009556e470b48f003db58c3fbd7311307aa8fc7dff722cfd223114'
    assert digest(MAP/'gradient.py')==digest(ROOT/'gradient.py')
    expected={f'{m}-{s}-C.npz' for m,s in product(MODELS,SEEDS)}
    assert expected=={p.name for p in RAW.glob('*.npz')}
    for source,x in zip(SOURCES,panels):
        assert len(x)>=768 and x.shape[1]==151 and x.min()>=0 and x.max()<2046
        rows=np.concatenate((x[:256],x[-512:]))
        assert len({bytes(w) for w in rows})==768
        counts=[np.count_nonzero(rare[d[:,16::19]]) for d in (x[:128],x[128:256],x[-256:],x[-512:-256])]
        print(source,'rare targets in two donor and two evaluation slices',list(map(int,counts)))
    results={}
    starts={}
    for m,s in product(MODELS,SEEDS):
        name=f'{m}-{s}-C.npz'
        r=checked(RAW/name)
        ref=checked(MAP/'receipts'/name)
        assert set(r)=={'trace','data0','data1','norm0','norm1'}
        assert r['trace'].shape==(7,)
        np.testing.assert_array_equal(r['trace'],ref['trace'])
        for base in (PREV,OLD):
            path=base/'receipts'/name
            assert digest(path)==Path(str(path)+'.sha256').read_text().split()[0]
            with np.load(path,allow_pickle=False) as f:np.testing.assert_array_equal(r['trace'],f['trace'])
        assert starts.setdefault(s,r['trace'][0])==r['trace'][0]
        for k in range(2):
            close(r['data0'][:,:,k],ref['map2048'][:,0,5*k:5*(k+1)])
        for part in range(2):
            x,norm=r[f'data{part}'],r[f'norm{part}']
            assert x.shape==(5,5,6,8,5) and norm.shape==(5,6)
            assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in (x,norm))
            assert np.all(norm>0)
            plus,minus,linear,event,inside=np.moveaxis(x,-1,0)
            close(linear,event+inside)
            assert np.max(plus-linear)<1e-10 and np.max(minus+linear)<1e-10
            # Reverse normalization on total, group and conditional slopes separately.
            raw=x[...,2:]*norm[None,:,:,None,None]
            close(raw[:,:,0],raw[:,:,2]+raw[:,:,4])
            close(raw[:,:,2],raw[:,:,3]+raw[:,:,5])
            for i,j,k in [(0,2,4),(2,3,5)]:
                assert np.all(abs(norm[:,j]-norm[:,k])<=norm[:,i]+1e-10)
                assert np.all(norm[:,i]<=norm[:,j]+norm[:,k]+1e-10)
            results[m,s,str(part)]=(x,norm)
    assert len(set(starts.values()))==9
    print('Verified 18 file hashes, all seven model digests across three archives, first-slice correct and cyclic maps, shapes, norm bounds, gradient splits and both KL bounds on saved blocks.')
    return results

def verify(results):
    tests=csv_index('tests','model slice targets contrast',32)
    summary=csv_index('summary','model slice targets',8)
    norms=csv_index('norms','model slice source',20)
    rng=np.random.default_rng(49118)
    def draws(n):return rng.multinomial(n,np.full(n,1/n),180000)
    seed=draws(9)
    blocks=np.stack([draws(8) for _ in SOURCES],axis=1).reshape(-1,40)
    # Combine five source contrasts only after block resampling within each one.
    for model,part in product(MODELS,('0','1')):
        d,n=[np.stack(q) for q in zip(*(results[model,s,part] for s in SEEDS))]
        for j,source in enumerate(SOURCES):
            close([float(norms[model,part,source][k]) for k in 'FSUMYQ'],n[:,j].mean(0))
        saved=d[...,0]*1000
        slope=d[...,2]*1000
        component=slope*n[:,None,:,:,None]/n[:,None,:,0:1,None]
        renorm=component[:,:,:,2]-slope[:,:,:,2]
        kl=slope-saved
        cost=kl[:,:,:,0]-kl[:,:,:,2]
        close(saved[:,:,:,0]-saved[:,:,:,2],component[:,:,:,4]+renorm-cost,1e-8)
        for target,mat in [('same',np.eye(5)),('other',(1-np.eye(5))/4)]:
            def pool(a):return np.einsum('td,std...->st...',mat,a)
            ids=(model,part,target)
            r=summary[ids]
            scores=pool(saved)
            close(scores.mean(axis=(0,1,3)),[float(r[k]) for k in 'FSUMYQ'])
            m,y,q=[pool(component[:,:,:,j]) for j in (3,4,5)]
            close([v.mean() for v in (m,y,q,pool(renorm),pool(cost))],
                  [float(r[k]) for k in ['Mpart','Ypart','minusQpart','renorm','kl_diff']])
            f,s,u,margin=np.moveaxis(scores[:,:,:4],2,0)
            for code,delta in [('FU',f-u),('SU',s-u),('UM',u-margin),('Ypart',y)]:
                row=tests[ids+(code,)]
                assert delta.shape==(9,5,8)
                samples=np.einsum('ij,jk,ik->i',seed,delta.reshape(9,40),blocks,optimize=True)/360
                for j in (0,1985,179999):
                    start_ix=np.repeat(np.arange(9),seed[j])
                    picks=[np.repeat(np.arange(8),b) for b in blocks[j].reshape(5,8)]
                    direct=np.mean([delta[start_ix,i][:,picks[i]].mean() for i in range(5)])
                    close(direct,samples[j])
                lo,hi=np.quantile(samples,[.025/32,1-.025/32])
                close([delta.mean(),lo,hi],[float(row[k]) for k in ('estimate','lo','hi')])
                assert (delta.sum((1,2))>0).sum()==int(row['wins'])
    print('Verified 20 donor norm rows, 8 summaries, renormalization and KL accounting and all 32 paired estimates, adjusted intervals and signed start counts.')
    print('Only block aggregates saved. The original job assertions check zero bias and full gradient matrices before aggregation.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Requires assertions')
    verify(read_jobs())
