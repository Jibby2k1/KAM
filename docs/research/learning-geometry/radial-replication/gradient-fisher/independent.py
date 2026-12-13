"""Read-only audit. Requires archived traces and the two local study directories."""
import ast
import csv
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'xpieceturnadam-v1'
SEEDS = range(46101,46110)
METRICS = ('I_FS','R_FS','I_WV','R_WV')


def check(p,d):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==d,p


def manifest(p):
    items=[line.split(maxsplit=1) for line in p.read_text().splitlines()]
    result={str(Path(name)):digest for digest,name in items}
    assert len(items)==len(result)
    return result


def close(a,b,tol=1e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def inputs():
    check(HERE/'RUN.sha256','c0d7c9524c1cb3cbc9fcbcf5b878afe7530fb3df87ea90cb3cf17698aa34e0e7')
    check(OLD/'RUN.sha256','4736f1a5311975abf2237e364dc89797c29aab1512c1481acec1ceafa71636ea')
    files=sorted((OLD/'receipts').glob('radial-*.npz.sha256'))
    assert len(files)==18
    assert hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()=='061817e3be84da716f199eaba6c16ac91094e112cc479a1fe9efa40ff028501c'
    old={str(p.relative_to(OLD)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    prior=manifest(OLD/'RUN.sha256')
    current=manifest(HERE/'RUN.sha256')
    shared=manifest(HERE/'shared.sha256')
    assert set(current)==set(prior)|{'functional.py'}
    for k,d in current.items():
        if k not in ('run.py','functional.py','PLAN.md','step.py','cut.sbatch'):
            assert prior[k]==d
        if k in shared:
            assert shared[k]==d
        else:
            check(HERE/k,d)
    return old


def accounting():
    r=HERE/'receipts'
    assert (r/'RUN.sha256').read_bytes()==(HERE/'RUN.sha256').read_bytes()
    jobs=(r/'base.jobs').read_text().splitlines()
    assert jobs==(HERE/'submitted.log').read_text().splitlines()[2:]
    rows=[x.split('|') for x in (r/'base.accounting').read_text().splitlines()]
    accounts={row[0]:row for row in rows}
    assert len(accounts)==len(rows)==len(jobs)<=8
    assert sum(row[3]=='uf-sps' for row in rows)<=2
    ids=[]
    for entry in jobs:
        job,account,parts=entry.split(' ',2)
        _,status,exitcode,charged,seconds,alloc=accounts.pop(job)
        assert status=='COMPLETED' and exitcode=='0:0' and int(seconds)>0
        assert charged in ['uf-dsi','uf-sps','joel.harley']
        if account!=charged:
            assert f'{job} PENDING {charged} ' in (HERE/'reassignment.log').read_text()
        assert {'gres/gpu=1','gres/gpu:l4=1'}.issubset(alloc.split(','))
        tasks=ast.literal_eval(parts)
        ids.extend(tasks)
        expected=[f"radial-{46101+i%9}-{'IR'[i//9]}.npz complete" for i in tasks]
        assert (r/f'slurm-{job}.out').read_text().splitlines()==expected
    assert sorted(ids)==list(range(18)) and len(list(r.glob('*.npz')))==18
    print('Verified',len(rows),'jobs and',sum(int(row[4]) for row in rows),'L4 seconds')


def load(root,name,old):
    p=root/'receipts'/name
    side=p.with_suffix('.npz.sha256')
    if root==OLD:
        check(side,old[str(side.relative_to(OLD))])
    check(p,manifest(side)[name])
    return np.load(p,allow_pickle=False)


def fixtures():
    import torch as t
    from functional import signs, observe_step
    from train import make
    from calibration import forward
    from step import pretend
    t.set_num_threads(1)
    for seed in SEEDS:
        for j in range(1568,2049,32):
            actual=signs(seed,j,'cpu').numpy().reshape(4,3,64)
            rng=np.random.Generator(np.random.PCG64([49300,seed,j]))
            want=np.stack([rng.permutation(64) for _ in range(12)]).reshape(4,3,64)
            assert np.array_equal(actual,np.where(want<32,-1.,1.))
            assert (actual.sum(axis=-1)==0).all()
            assert len(np.unique(actual.reshape(4,-1),axis=0))==4
    t.manual_seed(4)
    m=make(192,'radial',24,'cpu')
    m.flag=t.nn.Parameter(t.zeros(192))
    m.body[0].swap_mode='R'
    probe=t.nn.Linear(192,1)
    w=t.randint(0,2046,(17,8))
    flags=t.rand(17,7)>.5
    weight=m.body[0].qkv.weight.detach()[192:384]
    patch=[]
    g=t.randn(2,192,192)*.01
    state={'exp_avg':t.randn(576,192)*.005,'exp_avg_sq':t.rand(576,192)*.0001}
    _,stages=pretend(weight,state,g,1567,.0002,.38,g[1],patch)
    pair,dv,dw=patch
    for delta,j in [(pair[1].double()-pair[0].double(),6),(dv.double(),2),(dw.double(),5)]:
        np.testing.assert_allclose(delta.square().sum().item(),stages[j,3].item(),rtol=2e-6,atol=1e-18)
    initial=[p.clone() for p in m.parameters()]
    got=observe_step(m,probe,(w,flags),patch,46101,1568).numpy()
    assert all(t.equal(p,q) for p,q in zip(initial,m.parameters()))
    with t.no_grad():
        m.double()
        probe.double()
        def logits(k):
            m.body[0].qkv.weight[192:384].copy_(k)
            return forward(m,probe,w[:16],flags[:16])[1]
        x,y=pair.double()
        center=(x+y)/2
        p=logits(center).softmax(-1)
        shams=signs(46101,1568,'cpu')*(y-x)
        candidates=[(x,y)]+[(center-z/2,center+z/2) for z in [*shams,dv.double(),dw.double()]]
        target=w[:16,1:,None]
        for row,(u,v) in zip(got,candidates):
            a,b=logits(u).log_softmax(-1),logits(v).log_softmax(-1)
            kl=.5*((a.exp()*(a-b)).sum(-1)+(b.exp()*(b-a)).sum(-1)).mean()
            fisher=.5*((p*(b-a).square()).sum(-1)-(p*(b-a)).sum(-1).square()).mean()
            loss=(a-b).gather(-1,target).mean()
            close(row,[kl.item(),fisher.item(),loss.item()],1e-14)


def measure(seed,arm,old):
    name=f'radial-{seed}-{arm}.npz'
    with load(OLD,name,old) as ref,load(HERE,name,old) as cur:
        assert set(cur.files)==set(ref.files)|{'effects'}
        for key in ref.files:
            x,y=ref[key],cur[key]
            assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(name,key)
        v=cur['effects']
        assert v.shape==(16,7,3) and v.dtype==np.float64
        assert np.isfinite(v).all() and np.all(v[:,:,:2]>0)
    return v


def intervals(d):
    draws=200000
    ix=np.random.Generator(np.random.PCG64(49301)).integers(0,9,(draws,9))
    counts=np.stack([(ix==i).sum(1) for i in range(9)],axis=1)
    means=counts@d/9
    close(means[::5000],d[ix[::5000]].mean(1))
    means.sort(axis=0)
    def interpolate(p):
        h=(draws-1)*p
        j=int(h)
        return means[j]+(h-j)*(means[j+1]-means[j])
    return interpolate(.025/4),interpolate(1-.025/4)


def tables(samples):
    for name,n in [('effects',2016),('scores',72)]:
        with (HERE/(name+'.csv')).open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==n
        data={(row['arm'],int(row['seed']),int(row.get('step',0)),row['edit']):
              [float(row[k]) for k in ('kl','fisher','nll')] for row in rows}
        assert len(data)==n
        for i,seed in enumerate(SEEDS):
            for j,arm in enumerate('IR'):
                v=samples[i,j]
                if name=='effects':
                    for h,step in enumerate(range(1568,2049,32)):
                        for k,key in enumerate(('F','S1','S2','S3','S4','V','W')):
                            np.testing.assert_array_equal(data.pop((arm,seed,step,key)),v[h,k])
                else:
                    for key,cols in zip('FSVW',([0],[1,2,3,4],[5],[6])):
                        ref=v[:,cols].reshape(-1,3).astype(np.longdouble).mean(axis=0)
                        np.testing.assert_allclose(data.pop((arm,seed,0,key)),ref,rtol=1e-11,atol=1e-22)
        assert not data
    print('Verified 2016 per-step rows and 72 per-start aggregates.')


def main():
    if not __debug__:
        raise RuntimeError('Use Python without optimization for this audit')
    old=inputs()
    accounting()
    fixtures()
    samples=np.stack([[measure(s,a,old) for a in 'IR'] for s in SEEDS])
    print('Verified 18 byte-identical replays, 144 sham schedules and independent synthetic contrasts.')
    tables(samples)
    kl=samples[...,0]
    logs=np.log(kl.sum(axis=2)/16)
    sham=np.log(kl[:,:,:,1:5].sum((2,3))/64)
    d=np.column_stack([logs[:,:,0]-sham,logs[:,:,6]-logs[:,:,5]])
    for i,arm in enumerate('IR'):
        f=samples[:,i,:,0,:].mean(1)
        print(arm,'F KL, signed NLL change, mean per-start Fisher/KL',f[:,0].mean(),f[:,2].mean(),(f[:,1]/f[:,0]).mean())
    lo,hi=intervals(d)
    with (HERE/'tests.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==4 and {r['metric'] for r in rows}==set(METRICS)
    passed={}
    for j,key in enumerate(METRICS):
        row,=[r for r in rows if r['metric']==key]
        close([float(row[k]) for k in ('estimate','lo','hi')],[d[:,j].mean(),lo[j],hi[j]])
        wins=int(np.count_nonzero(d[:,j]>0))
        assert wins==int(row['wins']),key
        decision='win' if lo[j]>0 and wins>=8 else 'loss' if hi[j]<0 and np.sum(d[:,j]<0)>=8 else 'unresolved'
        assert decision==row['decision'],(key,decision)
        passed[key]=decision
    print('Verified four paired decisions with 200000 bootstrap draws.')
    for a,b in [METRICS[:2],METRICS[2:]]:
        print(a,b,'joint',passed[a] if passed[a]==passed[b] else 'unresolved')


if __name__=='__main__':
    main()
