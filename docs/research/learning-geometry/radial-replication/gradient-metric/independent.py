"""Independent CPU audit of matched logit-step geometry and paired block tests."""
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
    assert digest(ROOT/'PLAN.md')=='6073b046934a9af5a2a8864dd563ed8a798c18d05dbb3d375c67acfaa4c72f80'
    for h,name in map(str.split,(CTX/'RUN.sha256').read_text().splitlines()):
        if name.endswith(('.npy','.npz')):assert digest(locate(name))==h,name
    assert digest(ROOT/'RUN.sha256')=='44f4b5e58eb47079d947d2ae8f16e8b6ff572aa85994c7336a118da30edc2cf2'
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
    # Confirm the scheduler moved only the two pending jobs before they started.
    change=ROOT/'reassignment.log'
    assert digest(change)=='8462cf869c01277809e52ccf27f29cf1e5b3bc9cc61160de3cbe9261892ba8f8'
    for row in change.read_text().splitlines()[-2:]:
        job,status,dest,_=row.split()
        assert accounts[job]=='uf-sps' and status=='PENDING' and dest in ('uf-dsi','joel.harley')
        accounts[job]=dest
    seconds=0
    for line in (RAW/'base.accounting').read_text().splitlines():
        j,state,rc,a,s,tres=line.split('|')
        assert accounts.pop(j)==a and state=='COMPLETED' and rc=='0:0' and int(s)>0
        assert 'gres/gpu=1' in tres.split(',')
        seconds+=int(s)
    assert not accounts
    print('Verified',len(jobs),'single-GPU jobs and all fit assignments. GPU seconds',seconds)

PARTS=ROOT.parent/'xpiecegradparts-v1'
def close(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=False)

def csv_index(name,fields,n):
    with (ROOT/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
    indexed={tuple(r[k] for k in fields.split()):r for r in rows}
    assert len(rows)==len(indexed)==n
    return indexed

METRICS=('euclidean','fisher')
CASES=('UF','UT','UB','UC','UP','U0','RF','RT','RB','RC','R0','Rctx')
LABELS='FUTBCxyzRP'

def geometry(g,stats,measure):
    # measure axes: evaluation source, metric, step, block, statistic.
    close(g,g.T)
    assert np.linalg.eigvalsh(g).min()>=-1e-11
    scale,length,quad,actual,fraction=np.moveaxis(stats,-1,0)
    assert np.all(stats>0)
    close(length[0],.01,1e-12)
    close(actual[1],1e-6)
    close(length[:,:5],scale[:,:5])
    close(fraction[0],(length[0]/scale[0])**2)
    close(fraction[:,1],1)
    close(fraction[:,8]+fraction[:,9],1)
    assert np.all(fraction[:,5:8]<=1+1e-9)
    assert np.all(fraction[:,8:9]<=fraction[:,5:8]+1e-9)
    # Rebuild Fisher coefficients by least squares on a Gram factor.
    eigen,V=np.linalg.eigh(g)
    A=np.sqrt(eigen.clip(min=0))[:,None]*V.T
    eye=np.eye(5)
    fisher=np.zeros((10,5))
    fisher[:5]=eye
    spans=[[2],[3],[4],[2,3,4]]
    for k,ix in enumerate(spans,5):
        c=np.linalg.lstsq(A[:,ix],A[:,1],rcond=None)[0]
        fisher[k]=eye[1]-c@eye[ix]
        close(A[:,ix].T@(A@fisher[k]),0,1e-9)
    fisher[9]=eye[1]-fisher[8]
    moment=np.sum((fisher@A.T)**2,axis=1)
    close(fraction[1],moment/g[1,1],1e-7)
    close(quad[1],moment*scale[1]**2/2,1e-11)
    # The derivative is exactly the finite saving plus held KL. Both this
    # and correct-minus-shifted saving are linear in the unscaled direction.
    linear=measure[...,0]+measure[...,2]
    signal=np.stack([linear,measure[...,5]],axis=-1)
    design=signal.transpose(1,2,0,3,4).reshape(2,10,-1)/scale[:,:,None]
    close(design[0,:5],design[1,:5],1e-8)
    close(design[:,8]+design[:,9],design[:,1],1e-8)
    close(design[1],fisher@design[0,:5],1e-8)
    # The Frobenius Gram was not archived. Recover signed coefficients from
    # the held responses. Audit the Pythagorean and Fisher-energy implications.
    euclid=np.zeros_like(fisher)
    euclid[:5]=eye
    for k,ix in enumerate(spans,5):
        basis=design[0,ix].T
        coef,_,rank,_=np.linalg.lstsq(basis,design[0,1]-design[0,k],rcond=None)
        assert rank==len(ix)
        euclid[k]=eye[1]-coef@eye[ix]
    euclid[9]=eye[1]-euclid[8]
    close(design[0],euclid@design[0,:5],1e-8)
    dots=-np.diag(euclid[5:8,2:])
    close(fraction[0,5:8],1-dots**2,1e-7)
    close(fraction[0,9],euclid[9,2:]@dots,1e-7)
    close(quad[0],np.sum((euclid@A.T)**2,axis=1)*scale[0]**2/2,1e-11)
    # A pure bias step leaves the sum invariant after rolling target labels
    # across all windows, though separate blocks can exhibit a nonzero change.
    close(measure[:,:,3,:,5].mean(-1),0)
    return abs(actual[1]-1e-6).max()

def read_jobs():
    panels,rare,_,_=inputs()
    jobs()
    receipt=ROOT.parent.parent/'receipts'/'kam-xpiecegradparts-v1.json'
    assert digest(receipt)=='c1b19c727c3159eac785fc09eef58f5b92f686a0d34f5a19a2a0ad2afd4109b5'
    logs=json.loads(receipt.read_text())['hashes']
    assert digest(PARTS/'gradient.py')==digest(ROOT/'gradient.py')
    expected={f'{m}-{s}-C.npz' for m,s in product(MODELS,SEEDS)}
    assert expected=={p.name for p in RAW.glob('*.npz')}
    for source,x in zip(SOURCES,panels):
        assert len(x)>=1024 and x.shape[1]==151 and x.min()>=0 and x.max()<2046
        rows=np.concatenate((x[:512],x[-512:]))
        assert len({bytes(w) for w in rows})==1024
    results={}
    starts={}
    errors=[]
    for m,s in product(MODELS,SEEDS):
        name=f'{m}-{s}-C.npz'
        r=checked(RAW/name)
        label=f'receipts/{name}.sha256'
        assert digest(PARTS/label)==logs[label]
        ref=checked(PARTS/'receipts'/name)
        assert set(r)=={'trace','data0','data1','gram0','gram1','stats0','stats1'}
        assert r['trace'].shape==(7,)
        np.testing.assert_array_equal(r['trace'],ref['trace'])
        for base in (PREV,OLD):
            path=base/'receipts'/name
            assert digest(path)==Path(str(path)+'.sha256').read_text().split()[0]
            with np.load(path,allow_pickle=False) as f:np.testing.assert_array_equal(r['trace'],f['trace'])
        assert starts.setdefault(s,r['trace'][0])==r['trace'][0]
        for j in range(2):
            x,stats,gram=[r[f'{k}{j}'] for k in ('data','stats','gram')]
            assert x.shape==(5,5,2,10,8,6) and stats.shape==(5,2,10,5) and gram.shape==(5,5,5)
            assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in (x,stats,gram))
            plus,minus,kl,group,within,ctx=np.moveaxis(x,-1,0)
            close(plus,group+within)
            assert kl.min()>=-1e-10 and (-plus-minus-kl).min()>=-1e-10
            for k,old in ((0,0),(1,2)):
                prior=ref[f'data{j}'][:,:,old]
                close(x[:,:,0,k,:,:2],prior[:,:,:,:2])
                close(plus[:,:,0,k]+kl[:,:,0,k],prior[:,:,:,2])
            for donor in range(5):
                errors.append(geometry(gram[donor],stats[donor],x[:,donor]))
            results[m,str(j)]=results.get((m,str(j)),[])+[(x,stats)]
    assert len(set(starts.values()))==9
    print('Verified all 18 traces against three archives and both signs and slopes of prior F/U in both slices.')
    print('Verified Gram geometry, projection responses, scale, quadratic estimates, group split, cyclic bias and block KL inequalities.')
    print('Maximum absolute calibration KL deviation in nats',max(errors))
    print('Frobenius checks use recovered linear responses. Calibration KL uses saved measurements. Full donor activations were not archived.')
    return results

def statistics(results):
    tests=csv_index('tests','model slice metric contrast',104)
    scores=csv_index('scores','model slice metric arm scope',160)
    geometry_rows=csv_index('geometry','model slice metric arm',80)
    rng=np.random.default_rng(49121)
    sample=lambda n:rng.multinomial(n,[1/n]*n,180000)
    seeds=sample(9)
    blocks=np.stack([sample(8) for _ in SOURCES],axis=1).reshape(-1,40)
    cases={}
    for m,j in product(MODELS,('0','1')):
        arrays,stats=[np.stack(q) for q in zip(*results[m,j])]
        for i,metric in enumerate(METRICS):
            ids=m,j,metric
            for a,arm in enumerate('F U T B C noT noB noC R P'.split()):
                row=geometry_rows[ids+(arm,)]
                close(stats[:,:,i,a].mean((0,1)),[float(row[k]) for k in ('scale','length','fisher_estimate','calibration_kl','energy_ratio')])
            for scope,mix in [('same',np.eye(5)),('cross',(1-np.eye(5))/4)]:
                obs=np.einsum('td,stdabc->stabc',mix,arrays[:,:,:,i])*1000
                for a,arm in enumerate('F U T B C noT noB noC R P'.split()):
                    row=scores[ids+(arm,scope)]
                    close(obs[:,:,a].mean((0,1,2)),[float(row[k]) for k in ('gain','reverse','kl','group','within','context')])
                if scope=='cross':
                    for c in CASES:
                        if c=='Rctx':
                            d=obs[:,:,8,:,5]
                        else:
                            d=obs[:,:,LABELS.index(c[0]),:,0]
                            if c[1]!='0':d=d-obs[:,:,LABELS.index(c[1]),:,0]
                        cases[ids+(c,)]=d
    for j,t,c in product(('0','1'),METRICS,('UF','RF')):
        cases['interaction',j,t,c]=cases['radial',j,t,c]-cases['dot',j,t,c]
    assert cases.keys()==tests.keys()
    verdict={}
    for key,d in cases.items():
        assert d.shape==(9,5,8)
        row=tests[key]
        samples=np.einsum('ij,jk,ik->i',seeds,d.reshape(9,40),blocks,optimize=True)/360
        for j in (0,1985,179999):
            idx=np.repeat(np.arange(9),seeds[j])
            columns=np.repeat(np.arange(40),blocks[j])
            close(samples[j],d.reshape(9,40)[np.ix_(idx,columns)].mean())
        lo,hi=np.quantile(samples,[.025/104,1-.025/104])
        close([d.mean(),lo,hi],[float(row[k]) for k in ('estimate','lo','hi')])
        wins=int(np.count_nonzero(d.sum((1,2))>0))
        losses=int(np.count_nonzero(d.sum((1,2))<0))
        assert (wins,losses)==(int(row['wins']),int(row['losses'])),row
        verdict[key]=int(wins>=8 and lo>0)-int(losses>=8 and hi<0)
    print('Verified 80 geometry rows, 160 scores and all 104 paired contrasts, signed counts and family-adjusted intervals.')
    for m,sign in zip(MODELS,(-1,1)):
        good=all(verdict[m,j,'fisher',c]==1 for j,c in product(('0','1'),('RF','RT','RB','RC','R0')))
        safe=all(verdict[m,j,'fisher','Rctx']>=0 for j in ('0','1'))
        advantage=all(verdict['interaction',j,'fisher','RF']==sign for j in ('0','1'))
        print(m,'all required wins',good,'no context harm',safe,'advance',good and safe,'decoder advantage',good and safe and advantage)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Requires assertions')
    results=read_jobs()
    if '--receipts-only' not in sys.argv:statistics(results)
