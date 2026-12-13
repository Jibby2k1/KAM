"""Independent CPU audit of prefix replay, 31 visible outcomes and 119 scored outcomes."""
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
PREV=ROOT.parent/'xpieceposterior-v1'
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
    assert digest(ROOT/'PLAN.md')=='eed8e83accf2186913209f6866267233d182f90c058a61028d0a48105eab9e7e'
    for h,name in map(str.split,(CTX/'RUN.sha256').read_text().splitlines()):
        if name.endswith(('.npy','.npz')):assert digest(locate(name))==h,name
    assert digest(ROOT/'RUN.sha256')=='45158a3182399c5c717e126d00424904ba5899dc589648ba63841a4b60e68766'
    for prev,h in [(PREV,'8f7424a2f28c8ce1004cfd2e3b76ea3015e1439dada88d69791b872c51d3b176'),(CTX,'d9d0368d6bb949c3ac8823f0c763b50aad33dbf0b98a892d17cc3f92505e857a'),(OLD,'d6694e865289c1f8ac49c9345011b4732756a851965d90b9da47c98cff6eaaf6')]:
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

def layout(w,rare,lens):
    assert w.ndim==2 and w.shape[1]==151 and len(w)>0 and len(w)%32==0
    assert np.issubdtype(w.dtype,np.integer) and w.min()>=0 and w.max()<2046
    assert len(set(map(bytes,w)))==len(w)
    y=rare[w[:,1:]]
    return rare[w[:,:32]].sum(1),lens[w[:,32:]].sum(1),y,lens[w[:,1:]].sum(1)

def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)

def verify(r,meta,prev=None):
    counts,widths,y,total_bytes=meta
    assert r.shape==(len(y),438) and r.dtype==np.float64 and np.isfinite(r).all()
    assert np.std(r[:,2:194],axis=0).max()>0
    eq=np.testing.assert_array_equal
    eq(r[:,0],counts)
    eq(r[:,196],widths)
    eq(r[:,199],y[:,31:].sum(1))
    eq(r[:,319:],y[:,31:])
    # 31 observed predictions from 32 inputs. Position 31 starts the suffix.
    g=r[:,200:319]
    a,full_gain,_,cond,event,_=r[:,194:200].T
    close(r[:,1]+g.sum(1),full_gain)
    c=a-full_gain
    event_c=event-g.sum(1)
    costs=np.column_stack([a,c,cond,event,event_c,a-cond-event,c-cond-event_c])
    assert costs.min()>=-1e-7
    # Every positive difference in log likelihood costs A at least that much.
    assert np.all(event+1e-7>=g.clip(min=0).sum(1))
    z=r[:,1,None]+np.cumsum(np.column_stack([np.zeros(len(y)),g[:,:-1]]),axis=1)
    p=np.exp(-np.logaddexp(0,-z))
    step=np.logaddexp(-np.logaddexp(0,z),g-np.logaddexp(0,-z))
    close(step.sum(1),np.logaddexp(0,full_gain)-np.logaddexp(0,r[:,1]))
    if prev is not None:
        eq(prev[:,0],np.full(len(y),150))
        eq(prev[:,1],total_bytes)
        eq(prev[:,2],y.sum(1))
        close(a,prev[:,4])
        close(c,prev[:,5])
        assert (prev[:,3]>=cond-1e-7).all() and (prev[:,9]>=event-1e-7).all()
        assert (prev[:,10]>=event_c-1e-7).all()
        # The archived posterior used the entire window. Later quarter averages
        # cross-check both the prefix evidence and ordering of suffix gains.
        for j,ind in enumerate(np.array_split(np.arange(150),4)[1:]):
            close(p[:,ind-31].mean(1),prev[:,15+j])
        first=np.where(y.any(1),y.argmax(1),150)
        eq(prev[:,24],first)
        for j in range(6):
            index=first+j-2
            mask=(first<150)&(index>=31)&(index<150)
            close(p[mask,index[mask]-31],prev[mask,18+j])

def run(held):
    panels,rare,lens,prevalence=inputs()
    assert list(map(len,panels))==[1024,1024,1536,1536,1536]
    dev=[layout(w,rare,lens) for w in panels]
    print('Verified pinned inputs, fit slices, vocabulary widths and rare group.')
    jobs()
    starts={}
    names={f'{m}-{s}-C.npz' for m,s in product(MODELS,SEEDS)}
    assert {p.name for p in RAW.glob('*.npz')}==names
    if held:
        fresh=[]
        assert {p.name for p in (ROOT/'held').glob('held-*-C.npz')}=={'held-'+n for n in names}
        for i in (1,2):
            path=ROOT/f'held{i}.npy'
            assert digest(path)==digest(ROOT.parent/f'xpieceprior-source{i}-v1'/'external.npy')
            w=np.load(path,allow_pickle=False)
            assert w.dtype==np.int32
            fresh.append(layout(w,rare,lens))
    eq=np.testing.assert_array_equal
    for m,s in product(MODELS,SEEDS):
        name=f'{m}-{s}-C.npz'
        r=checked(RAW/name)
        ref=checked(OLD/'receipts'/name)
        trained=checked(CTX/'receipts'/name)
        prev=checked(PREV/'receipts'/name)
        assert len(ref)==67
        for key,val in ref.items():
            for other in (r,prev,trained):
                eq(other[key],val)
        for key in ('weightsA','weightsH','biases'):
            eq(r[key],trained[key])
            eq(r[key],prev[key])
        start=(r['init'].item(),r['head'].item(),r['trace'][0])
        assert starts.setdefault(s,start)==start
        assert abs(prevalence-ref['bias2048'][1])<1e-12
        for i,meta in enumerate(dev):
            verify(r[f'prefix{i}'],meta,prev[f'seq{i}'])
        if held:
            u=checked(ROOT/'held'/('held-'+name))
            for key in ('weightsA','weightsH','biases','scale2048'):
                eq(u[key],r[key])
            for i,meta in enumerate(fresh):
                verify(u[f'prefix{i}'],meta)
    assert len(set(starts.values()))==9
    print('Verified 18 paired replays, 67 anchors each, frozen heads and full historical A/C losses.')
    print('Verified visible counts, suffix byte totals, outcomes, gains and archived posterior trajectories.')
    if held:
        print('Verified both held input copies, frozen heads, scales, suffix accounting and token-derived columns.')
    print('Hidden summaries are finite and nonconstant. Prefix perturbation is asserted inside the GPU extraction code.')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    if sys.argv[1:] not in ([],['--held']):
        raise SystemExit('usage: audit.py [--held]')
    run('--held' in sys.argv)
