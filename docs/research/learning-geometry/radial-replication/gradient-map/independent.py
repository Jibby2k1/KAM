"""Independent CPU audit of vocabulary gradient maps and paired source tests."""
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
    assert digest(ROOT/'PLAN.md')=='b3649617f570cc3aa9eb88a3c5a67f9b2cdfc4fbc5b22ee571f77453aaf99f20'
    for h,name in map(str.split,(CTX/'RUN.sha256').read_text().splitlines()):
        if name.endswith(('.npy','.npz')):assert digest(locate(name))==h,name
    assert digest(ROOT/'RUN.sha256')=='4b40d8c86d009556e470b48f003db58c3fbd7311307aa8fc7dff722cfd223114'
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

STEPS=(0,32,128,512,1024,1536,2048)
CONTRASTS=('balanced_raw','balanced_adam','adam_pooled','adam_balanced','pooled_raw')

def rare_targets(panels,rare):
    # Index inputs explicitly, independently of the strided label slice.
    positions=np.array([15,34,53,72,91,110,129,148])+1
    rates=[]
    for i,(name,w) in enumerate(zip(SOURCES,panels)):
        assert w.shape==((1024 if i<2 else 1536),151)
        assert w.min()>=0 and w.max()<len(rare) and np.issubdtype(w.dtype,np.integer)
        donor=w[:128]
        held=w[-256:]
        assert set(map(bytes,donor)).isdisjoint(map(bytes,held))
        counts=np.array([np.count_nonzero(rare[block[:,positions]]) for block in np.split(held,8)])
        assert counts.sum()==rare[held[:,positions]].sum()
        print(name,'rare targets, fit /1024 and evaluation /2048',rare[donor[:,positions]].sum(),counts.sum())
        rates.append(counts/256.)
    return np.array(rates)

def arrays(rates,prevalence):
    names={f'{m}-{s}-C.npz' for m,s in product(MODELS,SEEDS)}
    assert {p.name for p in RAW.glob('*.npz')}==names
    starts={}
    final={m:[] for m in MODELS}
    errors=[]
    tolerance=1e-10
    for m,s in product(MODELS,SEEDS):
        name=f'{m}-{s}-C.npz'
        r=checked(RAW/name)
        old=checked(OLD/'receipts'/name)
        assert len(old)==67
        assert set(r)==set(old)|{f'{k}{j}' for k,j in product(('map','norm','base'),STEPS)}
        with np.load(PREV/'receipts'/name,allow_pickle=False) as prev:
            path=PREV/'receipts'/name
            h,filename=Path(str(path)+'.sha256').read_text().split()
            assert h==digest(path) and Path(filename).name==name
            for k,a in old.items():
                np.testing.assert_array_equal(a,r[k])
                np.testing.assert_array_equal(a,prev[k])
        start=(r['init'].item(),r['head'].item(),r['trace'][0])
        assert starts.setdefault(s,start)==start
        assert abs(prevalence-r['bias2048'][1])<1e-12
        assert r['trace'].shape==(7,)
        for j in STEPS:
            b,u,n=[r[f'{k}{j}'] for k in ('base','map','norm')]
            assert b.shape==(5,8,3) and u.shape==(5,2,12,8,5) and n.shape==(5,24)
            assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in (b,u,n))
            np.testing.assert_array_equal(b[:,:,2],rates)
            assert b[:,:,:2].min()>=-tolerance and (b[:,:,0]-b[:,:,1]).min()>=-tolerance
            np.testing.assert_allclose(n,.01,atol=1e-12,rtol=0)
            if j==0:
                np.testing.assert_allclose(u[:,0],u[:,1],atol=1e-12,rtol=0)
            plus,minus,linear,group,conditional=np.moveaxis(u,-1,0)
            np.testing.assert_allclose(linear,group+conditional,rtol=0,atol=tolerance)
            # Block means preserve the two tangent bounds and reversal identity.
            forward=linear-plus
            reverse=-linear-minus
            assert min(forward.min(),reverse.min())>=-tolerance
            assert max((plus-b[:,None,None,:,0]).max(),(minus-b[:,None,None,:,0]).max())<=tolerance
            central=(plus-minus)*.5-linear
            np.testing.assert_allclose(central,(reverse-forward)*.5,rtol=0,atol=tolerance)
            assert (abs(central)+(plus+minus)*.5).max()<=tolerance
            errors.append(np.abs(central).max())
        final[m].append(r['map2048'][:,:,10:12,:,0].copy())
    assert len(set(starts.values()))==9
    print('Verified 18 paired runs, 67 anchors per run against both archives, seven checkpoints, step norms, baseline counts, group split, reversal and KL inequalities on saved block means.')
    print('Maximum absolute central derivative discrepancy in millinats per target',1000*max(errors))
    return {m:np.stack(records) for m,records in final.items()}

def statistics(data):
    rows=list(csv.DictReader((ROOT/'tests.csv').open()))
    lookup={(r['model'],r['source'],r['contrast']):r for r in rows}
    assert len(lookup)==len(rows)==50
    rng=np.random.default_rng(49113)
    sample=lambda n:rng.multinomial(n,[1/n]*n,180000)
    seeds=sample(9)
    outcomes={}
    for i,src in enumerate(SOURCES):
        blocks=sample(8)
        for model in MODELS:
            p,q=data[model][:,i,0].transpose(1,0,2)
            a,b=data[model][:,i,1].transpose(1,0,2)
            for code,z in zip(CONTRASTS,(q-p,b-a,a-p,b-q,p)):
                assert z.shape==(9,8)
                row=lookup[model,src,code]
                draws=np.einsum('ij,jk,ik->i',seeds,z,blocks,optimize=True)*(1000./72)
                # Check paired multiplicities with direct index replication.
                for t in (0,11,16003):
                    si=np.repeat(np.arange(9),seeds[t])
                    bi=np.repeat(np.arange(8),blocks[t])
                    assert abs(draws[t]-z[np.ix_(si,bi)].mean()*1000)<1e-10
                tail=.025/50
                lo,hi=np.quantile(draws,[tail,1-tail])
                np.testing.assert_allclose([float(row[k]) for k in ('estimate','lo','hi')],
                                           [1000*z.mean(),lo,hi],rtol=1e-10,atol=1e-9,err_msg=str(row))
                wins=int(np.count_nonzero(z.sum(axis=1)>0))
                losses=int(np.count_nonzero(z.sum(axis=1)<0))
                assert (wins,losses)==(int(row['wins']),int(row['losses'])),row
                outcomes[model,src,code]=int(lo>0 and wins>=8)-int(hi<0 and losses>=8)
    print('Verified all 50 paired estimates, signed starts and adjusted intervals.')
    for code in CONTRASTS[:2]:
        advance=True
        for m in MODELS:
            verdicts=[outcomes[m,s,code] for s in SOURCES]
            print(code,m,'wins',verdicts.count(1),'losses',verdicts.count(-1))
            advance &= verdicts.count(1)>=4 and -1 not in verdicts
        print(code,'advance',advance)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    if sys.argv[1:] not in ([],['--inputs-only'],['--receipts-only']):
        raise SystemExit('usage: independent.py [--inputs-only | --receipts-only]')
    panels,rare,_,prevalence=inputs()
    rates=rare_targets(panels,rare)
    if '--inputs-only' not in sys.argv:
        jobs()
        data=arrays(rates,prevalence)
        if '--receipts-only' not in sys.argv:statistics(data)
