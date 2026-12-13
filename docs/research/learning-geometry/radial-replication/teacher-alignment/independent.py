"""Read-only CPU verification of xpiecemarginal-v1. Use --receipts-only before CSVs exist."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import ast
import csv
import math
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'receipts'
OLD=ROOT.parent/'xpiecedistill-v1'/'receipts'
MODELS=('dot','radial')
SOURCES={'wire':32,'reviews':32,'xsum':48,'arxiv':48,'c4':48}
SEEDS=range(46101,46110)
STEPS=(0,1024,2048)
ARMS='LCUGP'
PAIRS=('CL','CU','CG','CP','GU','PG','UL','GL')
TAIL=.025/320
BLOCK=32*150
KINDS=('eval','cal')


def checked(path):
    digest,name=Path(str(path)+'.sha256').read_text().split()
    assert sha256(path.read_bytes()).hexdigest()==digest and Path(name).name==path.name
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def inputs():
    import perm
    for line in (ROOT/'RUN.sha256').read_text().splitlines():
        checksum,name=line.split()
        if name.startswith(('newsfit','medfit')):
            path=ROOT.parent/('xpiecelearn-v1' if '-span' in name else 'xradial-scale-v1')/name
        elif name.startswith(('xsum','arxiv','c4')) and name.endswith('.npy'):
            path=ROOT.parent/'xpieceoutside-v1'/name
        else:
            path=ROOT/name
        assert sha256(path.read_bytes()).hexdigest()==checksum,path
    for name in ('dev.npy','dev-span.npy'):
        assert (ROOT/name).read_bytes()==(ROOT.parent/'xpieceresid-v1'/name).read_bytes()
    x,fold=perm.get_inputs()
    np.testing.assert_array_equal(fold,np.load(ROOT/'fold.npy'))
    donor=np.load(ROOT/'perm.npy')
    np.testing.assert_array_equal(donor,perm.generate(x,fold))
    group=fold.astype(np.int64)+4*(np.arange(len(x))//16384)
    def histogram(values):
        return np.bincount((2046*group[:,None]+values).ravel(),minlength=8*2046)
    np.testing.assert_array_equal(histogram(x),histogram(donor))
    print('Verified training and dev hashes, generator replay, source-by-fold conditional row multisets.')


def jobs():
    assert (RAW/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    jobs=(RAW/'base.jobs').read_text().splitlines()
    assert len(jobs)==8 and all(k in (ROOT/'launch.log').read_text() for k in jobs)
    accounts={}
    indices=[]
    for job in jobs:
        j,a,seq=job.split(maxsplit=2)
        accounts[j]=a
        indices.extend(ast.literal_eval(seq))
    assert sorted(indices)==list(range(18))
    seconds=0
    rows=(RAW/'base.accounting').read_text().splitlines()
    assert len(rows)==8
    for line in rows:
        j,state,rc,a,s,tres=line.split('|')
        assert accounts.pop(j)==a and state=='COMPLETED' and rc=='0:0' and int(s)>0
        assert 'gres/gpu=1' in tres.split(',')
        seconds+=int(s)
    assert not accounts
    print('Verified eight single-GPU jobs and all fit assignments. GPU seconds',seconds)


def devcheck(r,j):
    d=r[f'dev{j}']
    assert d.shape==(6,) and np.isfinite(d).all()
    b,raw,cal,grad,left,right=d
    assert r[f'scale{j}'].shape==() and r[f'scale{j}']==b
    assert .5<=b<=2 and raw>0 and 0<cal<=raw+2e-6
    # Convexity bounds the tangent slope and the loss secant from beta to 1.
    assert left-2e-6<=grad<=right+2e-6
    assert raw-cal>=grad*(1-b)-2e-6
    assert raw-cal<=max(left*(1-b),right*(1-b))+2e-6
    if b==.5:
        assert left>=0 and grad==left
    elif b==2:
        assert right<=0 and grad==right
    elif b==1:
        assert left==right==0
    else:
        assert left<0<right
        pos=(b-.5)*4096/1.5
        assert pos%1==.5
        # Var_beta(z) <= E_beta[(log p)^2]/beta².
        # P[-log p > u] <= min(1,V exp(-u)), then integrate 2u times this bound.
        width=.75/4096
        bound=(math.log(2046)**2+2*math.log(2046)+2)/(b-width)**2
        assert abs(grad)<=bound*width+2e-6
    return b


def verify_block(r,j,i,n,b):
    raw,cal,stats=[r[f'{k}{j}_{i}'] for k in ('eval','cal','stats')]
    assert raw.shape==cal.shape==(n,5) and stats.shape==(n*32,8)
    for arr in (raw,cal,stats):
        assert np.isfinite(arr).all() and arr.min()>=0
    np.testing.assert_array_equal(raw[:,1:4],cal[:,1:4])
    hits=raw[:,[1,3]]
    assert (hits<=BLOCK).all() and np.all(hits==np.rint(hits))
    ent,rms,peak,npeak,gap,ent2,peak2,npeak2=stats.T
    assert (rms>0).all()
    for h,m,p in ((ent,peak,npeak),(ent2,peak2,npeak2)):
        assert (h<=math.log(2046)+2e-6).all() and (h>=p-2e-6).all()
        assert (m<=1).all() and (p>=-np.log(m)-2e-6).all()
    for v in (ent-ent2,peak2-peak,npeak-npeak2):
        assert (v*np.sign(b-1)>=-2e-6).all()
    errors=[]
    for per_token,group in ((npeak+gap,raw),(npeak2+b*gap,cal)):
        errors.append(np.max(np.abs(per_token.reshape(n,32).mean(1)-group[:,0]/BLOCK)))
    assert max(errors)<2e-6
    return max(errors)


def training():
    names={f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,ARMS)}
    assert {p.name for p in RAW.glob('*.npz')}==names
    fields={'init','head','trace','rows'}|{f'{k}{j}_{i}' for k,j,i in product(('eval','cal','stats'),STEPS,range(5))}
    fields|={f'{k}{j}' for k,j in product(('dev','scale'),STEPS)}
    starts={}
    panels={}
    metrics={}
    history={}
    residual=0.
    nblocks=0
    for m,s in product(MODELS,SEEDS):
        z={a:checked(RAW/f'{m}-{s}-{a}.npz') for a in ARMS}
        for a,r in z.items():
            assert set(r)==fields
            if a in 'LC':
                orig=checked(OLD/f'{m}-{s}-{a}.npz')
                assert len(orig)==14
                for k in orig:
                    np.testing.assert_array_equal(r[k],orig[k])
            ident=(r['init'].item(),r['head'].item(),r['trace'][0])
            assert starts.setdefault(s,ident)==ident
            assert r['trace'].shape==(7,) and len(set(r['trace']))==7
            x=r['rows']
            assert x.shape==(2048,7) and np.isfinite(x).all()
            assert (x[:,[0,1,4,5]]>0).all() and np.all(abs(x[:,3])<=1.00001)
            assert ((x[:,2]>=0)&(x[:,2]<=1)).all()
            np.testing.assert_allclose(x[1:,6],.1,rtol=1e-5)
            np.testing.assert_array_equal(x[0,[0,1,2,5]],z['L']['rows'][0,[0,1,2,5]])
            history.setdefault((m,a),[]).append(x[:,0].astype(float))
            for k in fields:
                if '0_' in k or k in ('dev0','scale0'):
                    np.testing.assert_array_equal(r[k],z['L'][k])
            for j in STEPS:
                b=devcheck(r,j)
                for i,(p,n) in enumerate(SOURCES.items()):
                    residual=max(residual,verify_block(r,j,i,n,b))
                    nblocks+=n
                    for k in KINDS:
                        key=(m,p,j,k,a)
                        val=r[f'{k}{j}_{i}']
                        entropy,rms,peak,npeak,gap,ent2,peak2,npeak2=r[f'stats{j}_{i}'].T
                        if k=='cal':
                            entropy,peak,npeak,gap=ent2,peak2,npeak2,b*gap
                        metrics.setdefault(key,[]).append([
                            val[:,0].mean()/BLOCK,val[:,1].mean()/BLOCK,b if k=='cal' else 1.,
                            entropy.mean(),peak.mean(),npeak.mean(),gap.mean(),rms.mean()])
                        panels.setdefault((m,p,j,k,a),[]).append(r[f'{k}{j}_{i}'][:,0])
        for j in range(1,7):
            assert len({r['trace'][j] for r in z.values()})==5
    assert all(len(set(col))==9 for col in zip(*starts.values()))
    print('Verified 90 fits, 36 complete replay anchors, paired initialization, 270 dev summaries and rank preservation.')
    print('Raw and calibrated 32-window NLL identities across',nblocks,'blocks. Maximum absolute error per target',residual)
    return {k:np.stack(v) for k,v in panels.items()},metrics,history


def table(name,fields,count):
    with (ROOT/name).open(newline='') as file:
        lines=list(csv.DictReader(file))
    result={tuple(row[k] for k in fields):row for row in lines}
    assert len(result)==len(lines)==count
    return result


def interval(delta,starts,blocks):
    # Contract paired differences directly instead of subtracting two bootstrap means.
    values=np.einsum('ij,jk,ik->i',starts,delta,blocks,optimize=True)/(9*delta.shape[1])
    values.sort()
    def at(q):
        pos=q*(len(values)-1)
        j=int(pos)
        return values[j]+(pos-j)*(values[j+1]-values[j])
    return at(TAIL),at(1-TAIL)


def score(data,metrics,history):
    fields=('model','source','step','kind','arm')
    scores=table('scores.csv',fields,300)
    tests=table('tests.csv',fields+('against',),320)
    curves=table('history.csv',('model','arm','end'),320)
    for (m,a),v in history.items():
        for i,x in enumerate(np.asarray(v).reshape(9,32,64).mean((0,2))):
            obs=curves[m,a,str((i+1)*64)]['hard_train_nll']
            np.testing.assert_allclose(float(obs),x,atol=0,rtol=2e-6)
    names=('nll','top1','temperature_inverse','entropy','confidence','peak_loss','margin','raw_rms')
    for (m,p,j,k,a),v in metrics.items():
        expected=np.mean(v,axis=0)
        row=scores[m,p,str(j),k,a]
        np.testing.assert_allclose([float(row[n]) for n in names],expected,atol=1e-12,rtol=1e-11)
        np.testing.assert_allclose(float(row['ppl']),math.exp(expected[0]),atol=0,rtol=1e-11)
    print('Verified 300 score rows and 320 training-history rows.')
    rng=np.random.default_rng(48613)
    def sample(n):
        return rng.multinomial(n,[1/n]*n,240000).astype(float)
    starts=sample(9)
    decisions={m:[] for m in MODELS}
    for p in SOURCES:
        blocks=sample(SOURCES[p])
        for m,j,k,(a,b) in product(MODELS,STEPS[1:],KINDS,PAIRS):
            row=tests[m,p,str(j),k,a,b]
            delta=(data[m,p,j,k,b]-data[m,p,j,k,a])/BLOCK
            lo,hi=interval(delta,starts,blocks)
            np.testing.assert_allclose([float(row[n]) for n in ('saving','lo','hi')],
                                       [delta.mean(),lo,hi],atol=1e-12,rtol=1e-11,err_msg=str(row))
            wins=int(np.count_nonzero(delta.sum(axis=1)>0))
            passed=bool(lo>0 and wins>=8)
            assert int(row['wins'])==wins and row['passed']==str(passed),row
            if j==2048 and a=='C':
                decisions[m].append(passed)
    print('Verified all 320 paired point estimates, intervals, favorable seeds and decisions.')
    for m,flags in decisions.items():
        assert len(flags)==40
        print(m,sum(flags),'of 40 final C tests. Advances',all(flags))


def synthetic():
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
    jobs()
    result=training()
    if '--receipts-only' not in sys.argv:
        score(*result)
