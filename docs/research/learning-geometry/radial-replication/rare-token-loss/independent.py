"""Independent CPU audit of replay anchors, splits, group offsets and 30 decisions."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import ast,csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'xpiecemarginal-v1'
RAW=ROOT/'receipts'
MODELS=('dot','radial')
SOURCES={'wire':32,'reviews':32,'xsum':48,'arxiv':48,'c4':48}
ARMS='LCU'
SEEDS=range(46101,46110)
STEPS=(1024,2048)
BLOCK=4800
TAIL=.025/30

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def checked(path):
    h,name=Path(str(path)+'.sha256').read_text().split()
    assert digest(path)==h and Path(name).name==path.name
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def locate(name):
    for base in [ROOT,OLD,ROOT.parent/'xpieceoutside-v1',ROOT.parent/'xradial-scale-v1',ROOT.parent/'xpiecelearn-v1']:
        if (base/name).is_file():
            return base/name
    raise FileNotFoundError(name)

def inputs():
    assert digest(ROOT/'DESIGN.sha256')=='afd9676a6b8a37b74726f15591e4b36bcf107e52b7cd7ccc593d67ee51d18422'
    assert digest(OLD/'RUN.sha256')=='188bd619813c686facd1c4b6e16ef4c18b1e989a4c9470a3b0c0431f0b7bb729'
    for line in (ROOT/'DESIGN.sha256').read_text().splitlines():
        h,name=line.split()
        assert digest(ROOT/name)==h,name
    baseline={name:h for h,name in map(str.split,(OLD/'RUN.sha256').read_text().splitlines())}
    for name,h in baseline.items():
        if name.endswith('.npy'):
            assert digest(locate(name))==h,name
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
    bins=sum((freq>=k).astype(int) for k in (1,10,100,1000))
    vocab=json.loads((ROOT.parent/'xbyte-neural-v1'/'stream.json').read_text())['model']['vocab']
    ids={i-2:bytes(ord(c)-256 for c in s) for s,i in vocab.items() if i>=2}
    flags=np.array([(ids[i]==b'@',10 in ids[i],len(ids[i])==1) for i in range(2046)])
    np.testing.assert_array_equal(flags,load('flags'))
    np.testing.assert_array_equal(flags[:,2],load('single'))
    prevalence=rare[load('dev')[:,1:]].mean()
    layout={}
    for p,n in SOURCES.items():
        y=load(p)[:,1:]
        groups=[np.ones_like(y)]+[bins[y]==k for k in range(5)]+[q[y] for q in flags.T]+[load(p+'-span')>1,rare[y]]
        counts=lambda x:np.stack([g.reshape(n,BLOCK).sum(1) for g in x],axis=1)
        layout[p]=(counts(groups),counts([g*rare[y] for g in groups]))
    print('Verified design, input arrays and strata reconstructed from training counts and vocabulary.')
    return layout,prevalence,rare.mean()

def jobs():
    assert (RAW/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    jobs=(RAW/'base.jobs').read_text().splitlines()
    assert 6<=len(jobs)<=8 and all(k in (ROOT/'launch.log').read_text() for k in jobs)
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

def biascheck(diag,prevalence):
    assert diag.shape==(4,) and np.isfinite(diag).all()
    d,p,before,after=diag
    assert p==prevalence and abs(d)<=10 and 0<before<1 and 0<after<1
    assert d*(after-before)>=-1e-12
    if abs(d)<10-1e-9:
        assert abs(after-p)<1e-11
    else:
        assert d*(p-after)>=-1e-10
    return d

def blockcheck(arr,layout,share,d,r,j,i):
    counts,rare=layout
    n=len(counts)
    assert arr.shape==(n,3,11,11) and np.isfinite(arr).all()
    assert np.all(arr[:,:,:,0]==counts[:,None,:])
    assert np.all(arr[:,:,:,[1,2,3,4,5,6,7,9,10]]>=-1e-8)
    assert np.all(arr[:,:,:,6]==arr[:,:,:,6].round()) and np.all(arr[:,:,:,6]<=counts[:,None,:])
    assert np.all(arr[:,:,:,10]<=counts[:,None,:]+1e-9)
    assert np.all(arr[:,:,:,1]+1e-9>=arr[:,:,:,9])
    equal=lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)
    equal(arr[:,:,1:6].sum(2),arr[:,:,0])
    equal(arr[:,:,1:3].sum(2),arr[:,:,10])
    equal(arr[:,:,:,2]+arr[:,:,:,3],arr[:,:,:,1])
    equal(arr[:,:,:,4]+arr[:,:,:,5],arr[:,:,:,1])
    raw,cal,bias=arr.transpose(1,0,2,3)
    beta=float(r[f'scale{j}'])
    for k,name in enumerate(('eval','cal')):
        old=r[f'{name}{j}_{i}']
        np.testing.assert_allclose(arr[:,k,0,1]/BLOCK,old[:,0]/BLOCK,rtol=0,atol=1e-6)
        if not k:
            np.testing.assert_array_equal(arr[:,k,0,6],old[:,1])
    stats=r[f'stats{j}_{i}'].reshape(n,32,8).mean(1)
    np.testing.assert_allclose(raw[:,0,[7,9]]/BLOCK,stats[:,[1,4]],rtol=0,atol=2e-6)
    np.testing.assert_allclose(cal[:,:,[7,8,9]]/BLOCK,beta*raw[:,:,[7,8,9]]/BLOCK,rtol=0,atol=2e-6)
    # Conditional losses are invariant. A common shift changes the centered
    # target logit by d*(1_R - R_vocabulary_share) at every position.
    equal(bias[:,:,[3,5]],cal[:,:,[3,5]])
    equal(bias[:,:,8]-cal[:,:,8],d*(rare-share*counts))
    # Convexity bounds each stratum's summed log-partition change between
    # the endpoint tangents, even for negative shifts.
    change=bias[:,:,1]-cal[:,:,1]+d*rare
    assert np.all(change>=d*cal[:,:,10]-1e-7)
    assert np.all(change<=d*bias[:,:,10]+1e-7)
    assert np.all(d*(bias[:,:,10]-cal[:,:,10])>=-1e-7)
    return cal[:,[0,10],1]/BLOCK

def training(layout,prevalence,share):
    files={f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,ARMS)}
    assert {p.name for p in RAW.glob('*.npz')}==files
    new={f'freq{j}_{i}' for j,i in product(STEPS,range(5))}|{f'bias{j}' for j in STEPS}
    data={}
    starts={}
    for m,s,a in product(MODELS,SEEDS,ARMS):
        name=f'{m}-{s}-{a}.npz'
        r=checked(RAW/name)
        ref=checked(OLD/'receipts'/name)
        assert len(ref)==55 and set(r)==set(ref)|new
        for key in ref:
            np.testing.assert_array_equal(r[key],ref[key])
        init=(r['init'].item(),r['head'].item(),r['trace'][0])
        assert starts.setdefault(s,init)==init
        for j in STEPS:
            d=biascheck(r[f'bias{j}'],prevalence)
            for i,p in enumerate(SOURCES):
                z=blockcheck(r[f'freq{j}_{i}'],layout[p],share,d,r,j,i)
                if j==2048:
                    data.setdefault((m,p,a),[]).append(z)
    assert len(set(starts.values()))==9
    print('Verified 54 complete replays, 108 development offsets and all 22,464 paired blocks across three scoring modes.')
    return {k:np.stack(v) for k,v in data.items()}

def interval(delta,starts,blocks):
    x=np.einsum('ij,jk,ik->i',starts,delta,blocks,optimize=True)/(9*delta.shape[1])
    x.sort()
    def at(q):
        i=q*(len(x)-1)
        j=int(i)
        return x[j]+(i-j)*(x[j+1]-x[j])
    return at(TAIL),at(1-TAIL)

def score(data):
    rows=list(csv.DictReader((ROOT/'tests.csv').open()))
    tests={(r['model'],r['source'],r['contrast']):r for r in rows}
    assert len(tests)==len(rows)==30
    rng=np.random.default_rng(48614)
    sample=lambda n:rng.multinomial(n,[1/n]*n,240000)
    starts=sample(9)
    decisions=[]
    residual=[]
    for p,n in SOURCES.items():
        blocks=sample(n)
        for m in MODELS:
            total,rare=(data[m,p,'C']-data[m,p,'U']).transpose(2,0,1)
            for c,delta in [('total',total),('majority',rare-total/2),('common',total-rare)]:
                row=tests[m,p,c]
                lo,hi=interval(delta,starts,blocks)
                np.testing.assert_allclose([float(row[k]) for k in ('estimate','lo','hi')],
                                           [delta.mean(),lo,hi],atol=1e-12,rtol=1e-11,err_msg=str(row))
                wins=int(np.count_nonzero(delta.sum(axis=1)>0))
                passed=bool(lo>0 and wins>=8)
                assert int(row['wins'])==wins and str(passed)==row['passed'],row
                if p in ('xsum','arxiv','c4') and c!='common':
                    decisions.append(passed)
                if c=='common' and passed:
                    residual.append((m,p))
    assert len(decisions)==12
    print('Verified all 30 crossed intervals, seed counts and decisions. Concentration passes',all(decisions))
    print('Positive residuals on common tokens',residual)

def fixture():
    rng=np.random.default_rng(48615)
    for n in (32,48):
        z=rng.normal(size=(9,n))
        s=rng.multinomial(9,[1/9]*9,128)
        b=rng.multinomial(n,[1/n]*n,128)
        direct=[z[np.repeat(np.arange(9),i)[:,None],np.repeat(np.arange(n),j)].mean() for i,j in zip(s,b)]
        np.testing.assert_allclose(interval(z,s,b),np.quantile(direct,[TAIL,1-TAIL]))
    print('Explicit paired resampling passed.')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    fixture()
    args=inputs()
    if '--inputs-only' not in sys.argv:
        jobs()
        data=training(*args)
        if '--receipts-only' not in sys.argv:
            score(data)
