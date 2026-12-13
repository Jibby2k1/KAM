"""Independent CPU audit of replay anchors, sequential posterior likelihoods and 72 decisions."""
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
SOURCES=('wire','reviews','xsum','arxiv','c4','books','manuals','reports','external')
CTX=ROOT.parent/'xpiececontext-v1'
PREV=ROOT.parent/'xpiececausal-v1'
PAIRS=('PA','PC','PF','PD')
ARMS='C'
SEEDS=range(46101,46110)
TAIL=.025/72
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
    assert digest(ROOT/'PLAN.md')=='642ad51c1f7961417a31dfa7a03491abb7da3ea9d62daf7c454c4fe9463ee676'
    for h,name in map(str.split,(CTX/'RUN.sha256').read_text().splitlines()):
        if name.endswith(('.npy','.npz')):assert digest(locate(name))==h,name
    assert digest(ROOT/'RUN.sha256')=='de2af0d715f7c902822c2def47245b2268a1618cc9513388d504244ee745519f'
    for prev,h in [(PREV,'e118a2f79cc072c4666c621741b727f000f99500db5ee902104473683327ec12'),(CTX,'d9d0368d6bb949c3ac8823f0c763b50aad33dbf0b98a892d17cc3f92505e857a'),(OLD,'d6694e865289c1f8ac49c9345011b4732756a851965d90b9da47c98cff6eaaf6')]:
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
    table=np.column_stack((np.ones_like(freq),lens,rare))
    with np.load(locate('views.npz'),allow_pickle=False) as d:
        np.testing.assert_array_equal(lens,d['width'])
    layout={}
    for i,name in enumerate(SOURCES):
        if 5<=i<=7:
            docs=json.loads((FORMAT/(name+'.private')).read_bytes())
            assert len(docs)==1024
            rows=[r[2] for r in docs]
        else:
            rows=load(name)
            assert rows.shape==((512 if i==8 else 1024 if i<2 else 1536),151)
        if 5<=i<=7:
            with np.load(locate('views.npz')) as data:
                np.testing.assert_array_equal(data[f'x{i-5}0'],np.concatenate(rows))
                np.testing.assert_array_equal(data[f'n{i-5}0'],[len(r) for r in rows])
        counts=np.stack([table[w[1:]].sum(0) for w in rows])
        dup=[len(rows)-len({tuple(w[:k]) for w in rows}) for k in (150,None)]
        first=np.array([next((j for j,t in enumerate(w[1:]) if rare[t]),len(w)-1) for w in rows])
        layout[name]=(counts,dup,first)
        print(name,'duplicate starts and sequences',dup)
    print('Verified input seals, archived fit and validation slices, full and prefix target counts, byte widths and rare counts.')
    return layout,rare[load('dev')[:,1:]].mean()

def jobs():
    assert (RAW/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    jobs=(RAW/'base.jobs').read_text().splitlines()
    assert 6<=len(jobs)<=8 and all(k in (ROOT/'submitted.log').read_text() for k in jobs)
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

def equal(x,y,atol=1e-7):
    np.testing.assert_allclose(x,y,rtol=1e-10,atol=atol)

def check_seq(x,layout,dup,old):
    counts,reps,first=layout
    np.testing.assert_array_equal(dup,reps)
    assert x.shape==(len(counts),28)
    np.testing.assert_array_equal(x[:,:3],counts)
    np.testing.assert_array_equal(x[:,24],first)
    n=counts[:,0]
    t=first[:,None]+np.arange(-2,4)
    valid=(first[:,None]<n[:,None])&(t>=0)&(t<n[:,None])
    missing=np.zeros_like(x,dtype=bool)
    missing[:,18:24]=~valid
    np.testing.assert_array_equal(missing,np.isnan(x))
    assert np.isfinite(x[~missing]).all()
    assert x[:,3:14].min()>=-1e-7
    assert np.nanmin(x[:,14:24])>=0 and np.nanmax(x[:,14:24])<=1+1e-10
    equal(x[:,18:24][valid&(t<=1)],.5)
    ll=x[:,4:9]
    ev=x[:,9:14]
    equal(ll,ev+x[:,3:4])
    # Compare total event likelihood with direct log of sequence mixture.
    a,c,f,p,d=ev.T
    regret=p-np.minimum(a,c)
    equal(regret,np.log(2)-np.log1p(np.exp(-abs(a-c))))
    assert regret.min()>=-1e-8 and regret.max()<=np.log(2)+1e-8
    assert np.all(f<=(a+c)*.5+1e-8)
    equal(x[:,25:].sum(1),a-p)
    equal(x[first==n,26:],0.)
    equal(x[first>=n-1,27],0.)
    equal(x[first<=1,25],0.)
    equal(x[first==0,26],0.)
    for arr,j in [(ll,2),(ev,6)]:
        equal(arr[:,:2].reshape(-1,32,2).sum(1),old[:,[0,2],j],1e-6)
    equal(x[:,3].reshape(-1,32).sum(1),old[:,0,7])
    return (ev[:,[0,1,2,4]]-ev[:,3:4]).reshape(-1,32,4).sum(1)

def training(layout,prevalence):
    names={f'{m}-{s}-C.npz' for m,s in product(MODELS,SEEDS)}
    assert {p.name for p in RAW.glob('*.npz')}==names
    data={};starts={}
    for m,s in product(MODELS,SEEDS):
        name=f'{m}-{s}-C.npz'
        r=checked(RAW/name)
        ref=checked(OLD/'receipts'/name)
        trained=checked(CTX/'receipts'/name)
        assert len(ref)==67 and set(ref)<=set(r)
        for key in ref:
            np.testing.assert_array_equal(r[key],ref[key])
            np.testing.assert_array_equal(trained[key],ref[key])
        for key in ['weightsA','weightsH','biases']:
            np.testing.assert_array_equal(r[key],trained[key])
        init=(r['init'].item(),r['head'].item(),r['trace'][0])
        assert starts.setdefault(s,init)==init
        assert abs(prevalence-ref['bias2048'][1])<1e-12
        prev=checked(PREV/'receipts'/name)
        for key in prev:
            if not key.startswith('seq'):
                np.testing.assert_array_equal(prev[key],r[key])
        for i,p in enumerate(SOURCES):
            delta=check_seq(r[f'seq{i}'],layout[p],r[f'dup{i}'],prev[f'seq{i}'])
            data.setdefault((m,p),[]).append(delta)
    assert len(set(starts.values()))==9
    print('Verified 18 paired replay anchors, frozen readouts, A/C agreement, event and within-group loss, first-event positions, posterior telescoping and one-bit bound.')
    return {k:np.stack(v) for k,v in data.items()},layout

def draws(delta,nbytes,starts,blocks):
    total=np.einsum('ij,jk,ik->i',starts,delta,blocks,optimize=True)
    den=(blocks@nbytes)*starts.sum(1)
    return total/(den*np.log(2))

def interval(x):
    x.sort()
    def at(q):
        i=q*(len(x)-1)
        j=int(i)
        return x[j]+(i-j)*(x[j+1]-x[j])
    return at(TAIL),at(1-TAIL)

def score(data,layout):
    rows=list(csv.DictReader((ROOT/'tests.csv').open()))
    tests={(r['model'],r['source'],r['contrast']):r for r in rows}
    assert len(tests)==len(rows)==72
    rng=np.random.default_rng(48653)
    sample=lambda n:rng.multinomial(n,[1/n]*n,180000)
    starts=sample(9)
    decisions={};tolerance={}
    for p in SOURCES:
        nbytes=layout[p][0][:,1].reshape(-1,32).sum(1)
        blocks=sample(len(nbytes))
        for m in MODELS:
            losses=data[m,p]
            for code in PAIRS:
                row=tests[m,p,code]
                delta=1000*losses[:,:,PAIRS.index(code)]
                lo,hi=interval(draws(delta,nbytes,starts,blocks))
                est=delta.sum()/(len(delta)*nbytes.sum()*np.log(2))
                np.testing.assert_allclose([float(row[n]) for n in ('estimate','lo','hi')],
                                           [est,lo,hi],atol=1e-8,rtol=1e-10,err_msg=str(row))
                wins=int(np.count_nonzero(delta.sum(axis=1)>0))
                passed=bool(lo>0 and wins>=8)
                negative=int(np.count_nonzero(delta.sum(1)<0))
                assert int(row['wins'])==wins and int(row['losses'])==negative,row
                decisions[m,p,code]=int(passed)-int(hi<0 and negative>=8)
                if code=='PA' and p in SOURCES[:2]:
                    margin=delta.sum(1)/(nbytes.sum()*np.log(2))
                    tolerance[m,p]=lo>-.25 and np.count_nonzero(margin>-.25)>=8
    print('Verified all 72 crossed bootstrap intervals, start counts and byte denominators.')
    for m in MODELS:
        passes=[decisions[m,p,c]>0 for p,c in product(SOURCES[2:8],('PA','PF'))]
        harm=[p for p in SOURCES[:2] if not tolerance[m,p]]
        print(m,sum(passes),'of',len(passes),'pass. Low-exposure tolerance failures',harm,'Qualifies',all(passes) and not harm)

def fixture():
    rng=np.random.default_rng(48619)
    z=rng.normal(size=(9,32))
    counts=rng.integers(10,1000,size=32)
    s=rng.multinomial(9,[1/9]*9,128)
    b=rng.multinomial(32,[1/32]*32,128)
    direct=[]
    for i,j in zip(s,b):
        ii,jj=np.repeat(np.arange(9),i),np.repeat(np.arange(32),j)
        direct.append(z[ii[:,None],jj].sum()/len(ii)/counts[jj].sum()/np.log(2))
    np.testing.assert_allclose(draws(z,counts,s,b),direct)
    np.testing.assert_allclose(interval(draws(z,counts,s,b)),np.quantile(direct,[TAIL,1-TAIL]))
    print('Explicit paired ratio resampling passed.')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    fixture()
    args=inputs()
    if '--inputs-only' not in sys.argv:
        jobs()
        data=training(*args)
        if '--receipts-only' not in sys.argv:
            score(*data)
