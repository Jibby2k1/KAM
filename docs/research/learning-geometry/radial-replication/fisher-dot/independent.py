"""Read-only audit. Requires archived traces and the two local study directories."""
import ast
import csv
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'xpieceturnfisher-v1'
SEEDS = range(46101,46110)
METRICS = [p+'_'+m for p in ('dev','text') for m in 'D R P RD PR Dloss Rloss RDloss RTloss'.split()]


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
    check(HERE/'RUN.sha256','b04c931294d5f8d9a1eb6003ea0ec26aa73dd9e6581876f57216c48fa38d151f')
    check(OLD/'RUN.sha256','c0d7c9524c1cb3cbc9fcbcf5b878afe7530fb3df87ea90cb3cf17698aa34e0e7')
    files=sorted((OLD/'receipts').glob('radial-*.npz.sha256'))
    assert len(files)==18
    assert hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()=='7926a29dbfef1a0aa15a870611f691ea0aa50376ced5727bc49b11eb1398825a'
    old={str(p.relative_to(OLD)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    prior=manifest(OLD/'RUN.sha256')
    current=manifest(HERE/'RUN.sha256')
    shared=manifest(HERE/'shared.sha256')
    assert set(current)==set(prior)|{'compare.py'}
    for k,d in current.items():
        if k not in ('run.py','compare.py','PLAN.md','step.py','cut.sbatch'):
            assert prior[k]==d
        if k in shared:
            assert shared[k]==d
        else:
            check(HERE/k,d)
    windows=[]
    for k in ['dev','wire','reviews','xsum','arxiv','c4']:
        root=HERE.parent/('xpiecemarginal-v1' if k in ['dev','wire','reviews'] else 'xpieceoutside-v1')
        for f in [k+'.npy',k+'-span.npy']:
            check(root/f,shared[f])
        windows.append(np.load(root/(k+'.npy'))[:32 if k=='dev' else 8])
    calibration=set(map(tuple,windows[0][16:]))
    evaluation=set(map(tuple,np.concatenate([windows[0][:16]]+windows[1:])))
    assert len(calibration)==16 and calibration.isdisjoint(evaluation)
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
        expected=[f"{('radial','dot')[i//9]}-{46101+i%9}-I.npz complete" for i in tasks]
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
    pair,dv,dw,actual=patch
    # History-only control shares the denominator and decay of the observed update.
    history=state['exp_avg'][192:384].double()*.9
    variance=.95*state['exp_avg_sq'][192:384].double()+.05*g[1].double().square()
    denom=(variance/(1-.95**1568)).sqrt()+1e-8
    for j in [0,1]:
        est=weight.double()*(1-.0002*.01)-.0002*(history+.1*j*g[1].double())/(1-.9**1568)/denom
        close(actual[j].numpy(),est.numpy(),2e-7)
    for delta,j in [(pair[1].double()-pair[0].double(),6),(dv.double(),2),(dw.double(),5)]:
        np.testing.assert_allclose(delta.square().sum().item(),stages[j,3].item(),rtol=2e-6,atol=1e-18)
    initial=[p.clone() for p in m.parameters()]
    got=observe_step(m,probe,(w,flags),patch[:3],46101,1568).numpy()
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


def measure(seed,arch,old):
    name=f'{arch}-{seed}-I.npz'
    with load(HERE,name,old) as cur:
        if arch=='radial':
            with load(OLD,name,old) as ref:
                assert set(cur.files)==set(ref.files)
                for key in set(ref.files)-{'effects'}:
                    x,y=ref[key],cur[key]
                    assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(name,key)
                # Probe in isolation used 16 windows. Compare all five radial F native edits on dev.
                oldf=ref['effects'][:,:5]
                newf=cur['effects'][:,1,:5,0,1,:3]
                np.testing.assert_allclose(newf,oldf,atol=1e-15,rtol=1e-10)
        base=HERE.parent/'xpiecerank-v1'
        key=f'{arch}-{seed}-C.npz'
        with load(base,key,old) as txt,load(base/'transfer',key,old) as sp,load(HERE.parent/'xpiecerankfresh-v1',key,old) as bk:
            for k in txt.files:
                if k.startswith('score'):
                    u=cur[k]
                    assert u.shape==(2776,14) and np.isfinite(u).all()
                    close(u[:1280,:9].reshape(5,8,32,9).mean(2),txt[k])
                    np.testing.assert_array_equal(u[1280:1896,:9],sp[k])
                    np.testing.assert_array_equal(u[1896:],bk[k])
                else:
                    for ref in (txt,sp,bk):
                        x,y=ref[k],cur[k]
                        assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(name,k)
        err=cur['errors']
        assert err.shape==(2048,3) and np.isfinite(err).all()
        assert np.all(err>=0) and np.all(err[:,:2]<=[1e-5,2e-7])
        z=cur['effects']
        assert z.shape==(16,2 if arch=='radial' else 1,6,2,3,4) and z.dtype==np.float64
        assert np.isfinite(z).all() and np.all(z[...,:2]>0)
        assert np.all(z[:,:,5,:,:,3]==0) and np.all(z[:,:,5,1,0,2]<=1e-16)
        # Direction rescaling for temperature is linear in logits. Fisher scales exactly quadratically.
        temp=z[:,:,5]
        np.testing.assert_allclose(temp[:,:,1,:,1],temp[:,:,0,:,1]*(1e-9/temp[:,:,0,0,1])[:,:,None],rtol=1e-7,atol=1e-20)
    return z


def intervals(d):
    draws=200000
    ix=np.random.Generator(np.random.PCG64(49401)).integers(0,9,(draws,9))
    counts=np.stack([(ix==i).sum(1) for i in range(9)],axis=1)
    means=counts@d/9
    close(means[::5000],d[ix[::5000]].mean(1))
    means.sort(axis=0)
    def interpolate(p):
        h=(draws-1)*p
        j=int(h)
        return means[j]+(h-j)*(means[j+1]-means[j])
    return interpolate(.025/18),interpolate(1-.025/18)


def tables(samples):
    def read(file,count):
        with (HERE/file).open() as f:
            rows=list(csv.DictReader(f))
        d={(r['panel'],r['arm'],r['mode'],int(r.get('seed',0))):
           [float(r[k]) for k in ('kl','fisher','nll','logrank')] for r in rows}
        assert len(d)==len(rows)==count
        return d
    scores=read('scores.csv',405)
    means=read('means.csv',45)
    modes={'native':(0,[0]),'signs':(0,[1,2,3,4]),'matched':(1,[0]),
           'matched_signs':(1,[1,2,3,4]),'temperature':(1,[5])}
    for i,p in enumerate(('cal','dev','text')):
        for j,a in enumerate('DRP'):
            for mode,(scale,edits) in modes.items():
                z=samples[:,:,j,:,scale,i,:][:,:,edits,:].astype(np.longdouble).mean(axis=(1,2))
                for seed,v in zip(SEEDS,z):
                    np.testing.assert_allclose(scores.pop((p,a,mode,seed)),v,rtol=1e-11,atol=1e-20)
                np.testing.assert_allclose(means.pop((p,a,mode,0)),z.mean(axis=0),rtol=1e-11,atol=1e-20)
    assert not means and not scores
    print('Verified 405 start rows and 45 means.')


def contrasts(samples):
    out=[]
    for panel in [1,2]:
        # axes are seed, step, intervention, edit, scale, panel, measurement
        kl=samples[:,:,:,:5,0,panel,0].astype(np.longdouble)
        signal=kl[:,:,:,0].mean(axis=1)
        control=kl[:,:,:,1:].mean(axis=(1,3))
        dot,radial,part=(np.log(signal)-np.log(control)).T
        dl,rl=samples[:,:,:2,0,1,panel,2].mean(axis=1).T
        temp=samples[:,:,1,5,1,panel,2].mean(axis=1)
        out.extend([dot,radial,part,radial-dot,part-radial,dl,rl,rl-dl,rl-temp])
    return np.stack(out,axis=1).astype(float)


def main():
    if not __debug__:
        raise RuntimeError('Use Python without optimization for this audit')
    old=inputs()
    accounting()
    fixtures()
    samples=np.stack([np.concatenate([measure(s,a,old) for a in ('dot','radial')],axis=1) for s in SEEDS])
    print('Verified 18 replays, original scores, radial marginal bridge and 144 sham schedules.')
    cal=samples[:,:,:,:,1,0,0]
    error=np.abs(cal/1e-9-1).max()
    print('Calibration count, largest relative KL error',cal.size,error)
    tables(samples)
    d=contrasts(samples)
    lo,hi=intervals(d)
    with (HERE/'tests.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==18 and {r['metric'] for r in rows}==set(METRICS)
    passed={}
    for j,key in enumerate(METRICS):
        row,=[r for r in rows if r['metric']==key]
        close([float(row[k]) for k in ('estimate','lo','hi')],[d[:,j].mean(),lo[j],hi[j]])
        wins=int(np.count_nonzero(d[:,j]>0))
        assert wins==int(row['wins']),key
        decision='win' if lo[j]>0 and wins>=8 else 'loss' if hi[j]<0 and np.sum(d[:,j]<0)>=8 else 'unresolved'
        if error>.05 and 'loss' in key:decision='withheld'
        assert decision==row['decision'],(key,decision)
        passed[key]=decision
    print('Verified 18 paired decisions with 200000 bootstrap draws.')
    def both(k,decision):
        return all(passed[p+'_'+k]==decision for p in ('dev','text'))
    specific=both('R','win') and both('RD','win')
    print('Greater radial specificity',specific)
    print('Predictive advantage',specific and all(both(k,'loss') for k in ('Rloss','RDloss','RTloss')))


if __name__=='__main__':
    main()
