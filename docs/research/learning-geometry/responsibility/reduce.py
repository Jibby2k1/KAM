"""Crossed bootstrap for the registered decoder responsibility comparison.

From the study directory, run
    python -B audit/reduce.py --fixture
    python -B audit/reduce.py ../../results/xjoint-responsibility-v1
The latter rechecks the synthetic fixture, verifies the grouped arrays and
produces audit/AGG.json. Requires Python 3.9+ and NumPy 1.22+.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANELS = {'held':83019, 'joss':83020}
SEEDS = list(range(8301,8309))
N = len(SEEDS)
QUERY = ('dot','silu')
TRAIN = 'NCJRF'
AGES = (0,32,128,256,512)
READ = 'BCLMRS'
STUDY_SHAPE = (len(QUERY),len(TRAIN),len(AGES),len(READ))
REPS = 24000
FAMILY = 18
TAIL = .025/FAMILY
T7 = 2.364624251592784  # two-sided 95% paired Student interval with eight fixed fits
PROTOCOL = '7f6c19eb1abf8f16f7c062313590b126203707560dd333bb5756453e2bbc24f7'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tests():
    """Every entry is left = candidate, right = comparator."""
    pairs = {}
    for q in QUERY:
        for x in 'JF':
            for other in ('NM','CM','RM',x+'B'):
                pairs[f'{q}_{x}M_vs_{other}'] = ((q,x+'M'),(q,other))
    for x in 'JF':
        pairs[f'silu_{x}M_vs_dot_{x}M'] = (('silu',x+'M'),('dot',x+'M'))
    assert len(pairs)==FAMILY
    extras = {}
    for q in QUERY:
        for a,b in [('JB','NB'),('FB','NB'),('JM','FM'),('NM','NB')]:
            extras[f'{q}_{a}_vs_{b}'] = ((q,a),(q,b))
    return pairs,extras


def boot(data,n,seed,reps=REPS,chunk=500):
    """data[s,g,c] contains paired sums in nats. Divide by the realized token count."""
    assert data.ndim==3 and data.shape[:2]==(N,len(n)) and np.all(n>0)
    G,D = data.shape[1:]
    rng = np.random.Generator(np.random.PCG64(seed))
    seed_pick = rng.integers(0,N,(reps,N),dtype=np.int64)
    group_pick = rng.integers(0,G,(reps,G),dtype=np.int64)
    def hist(indices,k):
        offsets = np.arange(len(indices),dtype=np.int64)[:,None]*k
        return np.bincount((indices+offsets).ravel(),minlength=len(indices)*k).reshape(-1,k).astype(float)
    grouped = np.ascontiguousarray(data.transpose(1,0,2).reshape(G,N*D))
    result = np.empty((reps,D),dtype=float)
    for i in range(0,reps,chunk):
        sl = slice(i,i+chunk)
        u,w = hist(seed_pick[sl],N),hist(group_pick[sl],G)
        den = (w@n)*N
        assert np.all(den==n[group_pick[sl]].sum(1)*N)
        sums = (w@grouped).reshape(len(u),N,D)
        result[sl] = np.einsum('bs,bsd->bd',u,sums)*(1000./den[:,None])
    assert np.isfinite(result).all()
    return result


def classify(v, endpoints):
    if np.all(v>0.) and endpoints[0]>1.:
        return 'pass'
    if np.all(v<0.) and endpoints[1]<-1.:
        return 'loss'
    return 'unresolved'


def decision(tests):
    gates = {}
    for q in QUERY:
        for x in 'JF':
            keys = [f'{q}_{x}M_vs_{k}' for k in ['NM','CM','RM',x+'B']]
            gates[q+'_'+x] = all(tests[k]['status']=='pass' for k in keys)
    increment = {x:gates['silu_'+x] and tests[f'silu_{x}M_vs_dot_{x}M']['status']=='pass' for x in 'JF'}
    return dict(joint=gates,nonlinear_increment=increment)


def paired(data,n,seed,reps=REPS):
    primary,extra = tests()
    pairs = {**primary, **extra}
    def endpoint(q,x):
        return data[:,QUERY.index(q),TRAIN.index(x[0]),-1,READ.index(x[1])]
    delta = np.stack([endpoint(*right)-endpoint(*left) for left,right in pairs.values()],axis=-1)
    values = delta.sum(axis=1)*(1000./n.sum())
    draws = boot(delta,n,seed,reps)
    bounds = np.quantile(draws,[TAIL,.025,.975,1-TAIL],axis=0,method='linear')
    out,desc = {},{}
    for ix,k in enumerate(pairs):
        v=values[:,ix]
        m=float(v.mean())
        width=float(T7*v.std(ddof=1)/math.sqrt(N))
        packet=dict(mean=m,seeds=v.tolist(),interval=bounds[1:3,ix].tolist(),seed_t=[m-width,m+width])
        if k in primary:
            packet['adjusted']=bounds[[0,-1],ix].tolist()
            packet['status']=classify(v,packet['adjusted'])
            out[k]=packet
        else:
            desc[k]=packet
    return out,desc


def scores(data,n):
    """Pooled mean NLL across the same eight seed fits. Exponentiate after averaging."""
    cost = data.sum(-1)/int(n.sum())
    scores = {}
    for iq,q in enumerate(QUERY):
        scores[q]={}
        for ix,x in enumerate(TRAIN):
            scores[q][x]={}
            for it,t in enumerate(AGES):
                read=scores[q][x][str(t)]={}
                for iy,y in enumerate(READ):
                    v=cost[:,iq,ix,it,iy]
                    m=float(np.mean(v))
                    read[y]=dict(nll=m,ppl=math.exp(m),seed_nll=v.tolist(),seed_ppl=np.exp(v).tolist())
    return scores


def summarize(data,n,panel,reps=REPS):
    assert data.shape==(N,*STUDY_SHAPE,len(n)) and data.dtype==np.float64
    assert np.isfinite(data).all() and np.all(data>=0)
    assert n.shape==(data.shape[-1],) and np.all(n>0)
    # All training conditions share the same initial predictions within query.
    assert np.all(data[:,:,:,0]==data[:,:,0:1,0])
    endpoint = scores(data,n)
    results,extra = paired(data,n,PANELS[panel],reps)
    for key,(left,right) in {k:v for d in tests() for k,v in d.items()}.items():
        def at(q,x):
            return np.asarray(endpoint[q][x[0]]['512'][x[1]]['seed_nll'])
        diff = (at(*right)-at(*left))*1000
        np.testing.assert_allclose((results if key in results else extra)[key]['seeds'],diff,rtol=0,atol=1e-8)
    record=dict(groups=len(n),targets=int(n.sum()),group_min=int(n.min()),group_max=int(n.max()),
                bootstrap_seed=PANELS[panel],scores=endpoint,tests=results,descriptive=extra,
                scope='primary diagnostic' if panel=='held' else 'descriptive source shift only')
    record['decision' if panel=='held' else 'sensitivity_pattern']=decision(results)
    return record


def collect(folder):
    counts=dict(held=np.full(384,256,dtype=np.int64),
                joss=64*np.bincount(np.load(ROOT/'groups.npy',allow_pickle=False)))
    assert counts['held'].sum()==98304 and counts['joss'].shape==(227,) and counts['joss'].sum()==164288
    assert all(np.all(ns>0) for ns in counts.values())
    arrays={key:[] for key in counts}
    hashes={}
    for cell in range(N+1):
        file=folder/f'cell_{cell}.npz'
        hashes[file.name]=sha(file)
        with np.load(file,allow_pickle=False) as npz:
            for key,n in counts.items():
                assert np.array_equal(npz['n_'+key],n), (file.name,key,'counts')
                a=npz[key]
                assert a.dtype==np.float64 and a.shape==(*STUDY_SHAPE,len(n)),(file.name,key,'shape')
                assert np.isfinite(a).all() and np.all(a>=0)
                if cell==N:
                    assert np.array_equal(a.view(np.uint64),arrays[key][0].view(np.uint64)),(key,'repeat')
                else:
                    arrays[key].append(a)
    return {k:np.stack(a) for k,a in arrays.items()}, counts, hashes


def fixture():
    # Nonuniform group sizes, draw-by-draw direct resampling. Includes
    # a partial final chunk and two independently seeded panels.
    n=np.array([64,320,768,192,64,128,448],dtype=np.int64)
    v=np.random.default_rng(1571).normal(size=(N,len(n),26))*n[None,:,None]
    for seed in PANELS.values():
        reps=415
        test=boot(v,n,seed,reps,chunk=37)
        rng=np.random.Generator(np.random.PCG64(seed))
        si=rng.integers(0,N,(reps,N),dtype=np.int64)
        gi=rng.integers(0,len(n),(reps,len(n)),dtype=np.int64)
        direct=np.array([1000*v[s][:,g,:].sum((0,1))/(n[g].sum()*len(s)) for s,g in zip(si,gi)])
        np.testing.assert_allclose(test,direct,rtol=0,atol=2e-12)
    # Construct exactly paired likelihoods with known gains and opposite signs.
    data=np.broadcast_to(n*4.,(N,*STUDY_SHAPE,len(n))).copy()
    def setgain(q,train,reader,amount):
        data[:,QUERY.index(q),TRAIN.index(train),-1,READ.index(reader)]-=amount/1000*n
    for q in QUERY:
        setgain(q,'N','M',1.)
        setgain(q,'C','M',2.)
        setgain(q,'R','M',3.)
        setgain(q,'J','B',2.)
        setgain(q,'F','B',-3.)
        setgain(q,'J','M',8. if q=='dot' else 11.)
        setgain(q,'F','M',-9. if q=='dot' else -11.)
    result=summarize(data,n,'held',reps=431)
    for key,gain in [('dot_JM_vs_NM',7.),('dot_JM_vs_CM',6.),('dot_JM_vs_RM',5.),
                     ('silu_JM_vs_JB',9.),('silu_JM_vs_dot_JM',3.),('silu_FM_vs_dot_FM',-2.)]:
        item=result['tests'][key]
        for field in ('mean','seeds','interval','adjusted','seed_t'):
            np.testing.assert_allclose(item[field],gain,atol=2e-12,rtol=0)
        assert item['status']==('pass' if gain>0 else 'loss')
    assert result['decision']==dict(joint={'dot_J':True,'dot_F':False,'silu_J':True,'silu_F':False},
                                    nonlinear_increment={'J':True,'F':False})
    for key,gain in [('dot_JB_vs_NB',2.),('silu_FB_vs_NB',-3.),('dot_JM_vs_FM',17.),('dot_NM_vs_NB',1.)]:
        np.testing.assert_allclose(result['descriptive'][key]['mean'],gain,atol=2e-12,rtol=0)
    assert result['scores']['dot']['N']['512']['B']['ppl']==math.exp(4.)
    assert classify(np.array([1.,3.,0.]), [2.,4.])=='unresolved'
    assert classify(np.full(N,2.), [1.,4.])=='unresolved'
    assert classify(np.full(N,-2.),[-3.,-1.])=='unresolved'
    assert classify(np.array([1.,-3.,-6.]),[-5.,-2.])=='unresolved'
    print('Synthetic gains, all gates and two direct bootstrap cross-checks passed.',flush=True)


def main():
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',nargs='?',type=Path,default=ROOT.parents[1]/'results'/ROOT.name)
    parser.add_argument('--fixture',action='store_true',help='No experiment results loaded or written.')
    args=parser.parse_args()
    fixture()
    if args.fixture:
        return
    assert sha(ROOT/'PROTOCOL.md')==PROTOCOL
    arrays,counts,files=collect(args.results)
    report=dict(protocol=PROTOCOL,reducer_sha256=sha(Path(__file__)),files=files,seeds=SEEDS,ages=AGES,
                training=list(TRAIN),readers=list(READ),queries=QUERY,
                primary='held',replicate='cell_8 exactly repeats both grouped scores from cell_0 and is omitted',
                family=FAMILY,draws=REPS,adjusted_tail=TAIL,
                units='NLL in nats per token. PPL exponentiates mean NLL. Left versus right is right loss minus left loss in millinats per token.',
                rule='Positive seed signs and adjusted lower bound > 1. Symmetric criterion for loss. Only Web endpoint tests decide.',
                uncertainty='Crossed paired bootstrap over seeds and whole hosts or papers. Linear percentile intervals. Seed-only t sensitivity uses seven degrees of freedom.',
                scope='Opened diagnostics. JOSS statuses are descriptive gate patterns. Optimizer, input seal and hardware integrity and count comparators require separate checks.')
    for panel in PANELS:
        p=report[panel]=summarize(arrays[panel],counts[panel],panel)
        print(panel,p['groups'],p['targets'],p.get('decision',p.get('sensitivity_pattern')))
        for key,v in p['tests'].items():
            print(f"{key:20s} {v['mean']:+8.3f} [{v['adjusted'][0]:+8.3f}, {v['adjusted'][1]:+8.3f}] {v['status']}")
        print('Descriptive',', '.join(f"{k} {v['mean']:+.3f}" for k,v in p['descriptive'].items()))
    path=HERE/'AGG.json'
    payload=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if path.exists():
        assert path.read_text()==payload, 'Existing aggregate differs. Investigate before replacing.'
    else:
        with path.open('x') as f:
            f.write(payload)
    print('AGG.json',sha(path))


if __name__=='__main__':
    main()
