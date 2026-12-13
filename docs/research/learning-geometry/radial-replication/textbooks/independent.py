"""Read-only validation of paired textbook comparisons, after every job is collected."""
import csv
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = [arch + '-' + arm for arm in 'LCUP' for arch in ['dot','radial']]
STEPS = (0, 32, 128, 512, 1024, 1536, 2048)
METRICS = ('raw cal acc logrank mrr topchange rankchange slack offset '
           'rare rare_cal rare_logrank common_cal common_logrank').split()
N = 180000
COLUMNS = [('radial-' + a, 'dot-' + a) for a in 'LCUP']
COLUMNS += [(arch + '-' + a, arch + '-' + b) for a,b in ('CL','UL','UC','PC')
            for arch in ('dot','radial')]
KEYS = [(x,y,k) for x,y in COLUMNS for k in ('cal','logrank')]


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)


def hashcheck(path, expected):
    assert sha256(path.read_bytes()).hexdigest() == expected, path


def receipt(base, name):
    path = base/'receipts'/name
    h,n = path.with_suffix('.npz.sha256').read_text().split()
    assert n == name
    hashcheck(path,h)
    return path


def guard():
    assert __debug__
    p = ROOT/'receipts'
    assert all((ROOT/file).is_file() for file in ('tests.csv','trajectory.csv','by_book.csv'))
    jobs = {s.split()[0] for s in (p/'base.jobs').read_text().splitlines()}
    ledger = [s.split('|') for s in (p/'base.accounting').read_text().splitlines()]
    assert len(jobs) == len(ledger) == 8 and jobs == {r[0] for r in ledger}
    assert all(r[1:3] == ['COMPLETED','0:0'] for r in ledger)
    assert all((p/f'slurm-{job}.out').exists() for job in jobs)
    assert (p/'RUN.sha256').read_bytes() == (ROOT/'RUN.sha256').read_bytes()
    assert len(list(p.glob('*.npz'))) == 72
    for m in MODELS:
        for s in range(46101,46110):
            receipt(ROOT,m.replace('-',f'-{s}-')+'.npz')


def structure():
    for line in (ROOT/'SEAL.sha256').read_text().splitlines():
        h,n = line.split()
        hashcheck(ROOT/n,h)
    freq = ROOT.parent/'xpiececontext-v1/freq.npy'
    h, = [s.split()[0] for s in (ROOT/'shared.sha256').read_text().splitlines()
          if s.split()[1]=='freq.npy']
    hashcheck(freq,h)
    count = np.load(freq)
    assert count.shape==(2046,) and count.sum()==4915200
    targets = np.load(ROOT/'openstax.npy')[:,1:]
    assert targets.shape==(880,150)
    rare = (count[targets]<10).mean(1)
    b,c = [np.load(ROOT/f'openstax-{t}.npy') for t in ('book','chapter')]
    assert np.array_equal(c//1000,b)
    ids = np.unique(c)
    clusters = (ids[:,None] == c[None,:]).astype(float)
    membership = (np.arange(7)[:,None] == b[None,:]).astype(float)
    check(membership.sum(1),[94,95,104,169,65,176,177])
    book_counts = np.bincount(ids//1000)
    check(book_counts,[17,21,16,32,12,34,20])
    return rare,membership/membership.sum(1)[:,None],clusters,book_counts


def table(name,cols):
    with (ROOT/name).open() as f:
        rows=list(csv.DictReader(f))
    values={tuple(row[k] for k in cols.split()):row for row in rows}
    assert len(values)==len(rows)
    return values


def recover(model, seed, rare):
    n = model.replace('-',f'-{seed}-')+'.npz'
    prev = 'xpiecerank-v1' if model[-1] in 'LC' else 'xpiecerankcontrols-v1'
    with np.load(ROOT/'receipts'/n) as run, np.load(receipt(ROOT.parent/prev,n)) as ref, \
            np.load(receipt(ROOT.parent/'xpiecemarginal-v1',n)) as tape:
        for k in ['head','init','trace','rows']:
            np.testing.assert_array_equal(run[k],tape[k])
        assert len(run['trace'])==7 and len(run['rows'])==2048
        results=[]
        for step in STEPS:
            np.testing.assert_array_equal(run[f'dev{step}'],ref[f'dev{step}'])
            m=run[f'score{step}']
            assert m.shape==(880,14) and np.isfinite(m).all()
            check(m[:,9],rare)
            check(m[:,1],m[:,0]-m[:,8])
            check(m[:,3],m[:,1]-m[:,7])
            assert m[:,7].min()>=0 and m[:,10:].min()>=0
            check(m[:,10:12]+m[:,12:],m[:,[1,3]])
            check(m[rare==0,10:12],0)
            check(m[rare==1,12:],0)
            results.append(m)
        return np.stack(results)


def check_tables(rare,weights):
    curves=table('trajectory.csv','model step')
    details=table('by_book.csv','model step book')
    outcomes={}
    for model in MODELS:
        values=np.stack([recover(model,s,rare) for s in range(46101,46110)])
        for j,step in enumerate(STEPS):
            books=weights @ values[:,j].mean(0)
            for i,v in enumerate(books):
                report=details.pop((model,str(step),str(i)))
                check(v,[float(report[k]) for k in METRICS])
            row=curves.pop((model,str(step)))
            check(books.mean(0),[float(row[k]) for k in METRICS])
            check(float(row['ppl']),np.exp(books[:,1].mean()))
        last=values[:,-1]
        outcomes[model]={'cal':last[:,:,10]+last[:,:,12],
                         'logrank':last[:,:,11]+last[:,:,13]}
    assert not curves and not details
    print('Replayed all 72 recorded fits, 504 fingerprints, development parameters, '
          'rare frequencies and contributions, 56 trajectory and 392 book rows.')
    return np.stack([outcomes[x][k]-outcomes[y][k] for x,y,k in KEYS],axis=2)


def bootstrap(delta,clusters,book_counts):
    rng=np.random.Generator(np.random.PCG64(49143))
    def draw(k):
        return rng.multinomial(k,np.ones(k)/k,N).astype(np.int16)
    starts=draw(9)
    blocks=[draw(int(k)) for k in book_counts]
    sizes=np.split(clusters.sum(1),np.cumsum(book_counts)[:-1])
    chapter_sum=clusters @ delta.transpose(1,0,2).reshape(880,-1)
    dist=np.empty((N,len(KEYS)))
    for begin in range(0,N,2000):
        idx=slice(begin,begin+2000)
        coeff=np.hstack([x[idx]/(x[idx]@size)[:,None] for x,size in zip(blocks,sizes)])
        scores=(coeff@chapter_sum).reshape(-1,9,len(KEYS))
        dist[idx]=(scores*starts[idx,:,None]).sum(1)/63
    dist.sort(axis=0)
    def quantile(p):
        a,rem=divmod((N-1)*p,1)
        return dist[int(a)]*(1-rem)+dist[int(a)+1]*rem
    return quantile(.025/24),quantile(1-.025/24)


def main():
    guard()
    rare,weights,clusters,book_counts=structure()
    cmp=table('tests.csv','first second metric')
    assert set(cmp)==set(KEYS)
    delta=check_tables(rare,weights)
    perbook=weights @ delta.mean(0)
    perseed=weights.mean(0) @ delta
    check(perbook.mean(0),perseed.mean(0))
    lo,hi=bootstrap(delta,clusters,book_counts)
    for j,key in enumerate(KEYS):
        line=cmp[key]
        check([perbook[:,j].mean(),lo[j],hi[j]],[float(line[k]) for k in ('estimate','lo','hi')])
        sb=perbook[:,j]
        ss=perseed[:,j]
        assert int(line['books'])==sum(sb<0) and int(line['wins'])==sum(ss<0)
        decision='unresolved'
        if hi[j]<0 and sum(ss<0)>=8 and sum(sb<0)>=6:
            decision='win'
        if lo[j]>0 and sum(ss>0)>=8 and sum(sb>0)>=6:
            decision='loss'
        assert line['decision']==decision, key
    print('Verified all 24 estimates, intervals, decisions and matched counts.')
    for a,b in COLUMNS:
        tags={cmp[a,b,k]['decision'] for k in ('cal','logrank')}
        print(a,b,next(iter(tags)) if len(tags)==1 else 'unresolved')


if __name__=='__main__':
    main()
