"""Read-only independent city audit. Run only after the complete replay gate."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
R = H/'receipts'
N = 200000
ARMS = 'CNABD'
PAIRS = ('CD','CN','BA','ND')
STEPS = (0,32,128,512,1024,1536,2048)
NAMES = tuple(f'{p}_{k}' for p in PAIRS for k in ('cal','logrank'))


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)


def hashcheck(file,expected):
    assert hashlib.sha256(file.read_bytes()).hexdigest()==expected,file


def entries(file):
    lines=[s.split(maxsplit=1) for s in file.read_text().splitlines()]
    d={p:h for h,p in lines}
    assert len(d)==len(lines)
    return d


def frozen():
    assert __debug__
    hashcheck(H/'PREREG.sha256','4620522327a09b36f10ee54749b7c3fa768da27099bb59e2e0a626235372f1ee')
    hashcheck(H/'failed/RUN.sha256','ee1d0f59d6c0fac2f9b39e5c2c4e2614b3234e7b09378b9ada472a0b8712a1f1')
    for manifest in ('PREREG.sha256','SEAL.sha256'):
        for p,h in entries(H/manifest).items():
            hashcheck(H/p,h)
    hashcheck(H/'RUN.sha256','8d9ff7cf39181fe483b38a1609c213e104497242e7cbd6f020811506a6a09d32')
    files=entries(H/'RUN.sha256')
    old=entries(H/'failed/RUN.sha256')
    assert set(files)==set(old) and {k for k in old if old[k]!=files[k]}=={'run.py','cut.sbatch'}
    for key in ['run.py','cut.sbatch']:
        hashcheck(H/'failed'/key,old[key])
        before=(H/'failed'/key).read_text()
        assert (H/key).read_text()==before.replace('bag[k].tobytes()', 'np.asarray(bag[k]).tobytes()').replace('kam-xpiececityhold-v1','kam-xpiececityhold-v1b')
    linked=entries(H/'shared.sha256')
    for p,h in files.items():
        if p in linked:
            assert linked[p]==h
        else:
            hashcheck(H/p,h)
    cities=('seattlecitycouncil','longbeachcc')
    months=[]
    targets=[]
    for city,n in zip(cities,[257,276]):
        rows=json.loads((H/(city+'.private')).read_text())
        dates=[int(row['date'][:7].replace('-','')) for row in rows]
        assert len({r['date'] for r in rows})==n
        np.testing.assert_array_equal(np.load(H/(city+'-month.npy')),dates)
        months.append(dates)
        x=np.load(H/(city+'.npy'))
        assert x.shape==(n,151) and x.min()>=0 and x.max()<2046
        targets.append(x[:,1:])
    grid=sorted(set(months[0]+months[1]))
    assert len(grid)==104
    path=H.parent/'xpiececontext-v1'/'freq.npy'
    hashcheck(path,files['freq.npy'])
    freq=np.load(path)
    assert freq.shape==(2046,) and freq.sum()==32768*150
    return tuple(np.searchsorted(grid,v) for v in months),(freq[np.vstack(targets)]<10).mean(1)


def filename(i):
    key=ARMS[i//9]
    seed=46101+i%9
    return f'dot-{seed}-C.npz' if key=='D' else f'radial-{seed}-{key}.npz'


def load(folder,name):
    p=folder/name
    hashcheck(p,entries(folder/(name+'.sha256'))[name])
    return np.load(p,allow_pickle=False)


def precheck():
    assert (R/'RUN.sha256').read_bytes()==(H/'RUN.sha256').read_bytes()
    jobs=(R/'base.jobs').read_text().splitlines()
    assert jobs==(H/'submitted.log').read_text().splitlines()[2:]
    acct=[s.split('|') for s in (R/'base.accounting').read_text().splitlines()]
    byid={r[0]:r for r in acct}
    assert 1<=len(byid)==len(acct)==len(jobs)<=8
    tasks=[]
    for line in jobs:
        jid,account,raw=line.split(' ',2)
        _,status,code,charged,secs,res=byid.pop(jid)
        assert account==charged and account in ('uf-dsi','joel.harley')
        assert status=='COMPLETED' and code=='0:0' and int(secs)>0
        assert {'gres/gpu=1','gres/gpu:l4=1'}<=set(res.split(','))
        ids=ast.literal_eval(raw)
        tasks.extend(ids)
        assert (R/f'slurm-{jid}.out').read_text().splitlines()==[filename(i)+' complete' for i in ids]
    assert sorted(tasks)==list(range(45)) and len(list(R.glob('*.npz')))==45
    refs=json.loads((H/'refs.json').read_text())
    assert len(refs)==45
    reference=set(('init','head','rows','trace'))|{f'dev{s}' for s in STEPS}
    for i in range(45):
        name=filename(i)
        origin=H.parent/('xpiecerank-v1' if name.startswith('dot') else 'xpiececostgrad-v1')
        with load(origin/'receipts',name) as old,load(R,name) as cur:
            assert set(cur.files)==reference|{f'score{s}' for s in STEPS}
            assert set(refs[name])==reference
            for k in reference:
                a,b=old[k],cur[k]
                assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
                assert hashlib.sha256(a.tobytes()).hexdigest()==refs[name][k]
                if k.startswith('dev'):
                    assert a.shape==(6,) and np.isfinite(a).all() and .5<=a[0]<=2
    print('All 45 training, temperature and accounting checks passed before score access.')


def observations(rare):
    result={}
    for arm in ARMS:
        runs=[]
        for seed in range(9):
            with load(R,filename(9*ARMS.index(arm)+seed)) as d:
                v=np.stack([d[f'score{s}'] for s in STEPS])
            assert v.shape==(7,533,14) and np.isfinite(v).all()
            for i,j,k in [(1,3,7),(0,1,8),(1,10,12),(3,11,13)]:
                close(v[...,i],v[...,j]+v[...,k])
            assert (v[...,7]>=-1e-10).all() and (v[...,3]>=0).all()
            assert v[...,3].max()<=np.log(2046)+1e-11
            assert (v[...,4]>=v[...,2]-1e-11).all() and v[...,4].max()<=1
            assert (v[...,4]+1e-11>=np.exp(-v[...,3])).all()
            for i in (2,5,6,9):
                x=v[...,i]
                assert x.min()>=0 and x.max()<=1
                close(150*x,np.rint(150*x))
            assert (v[0,:,5:7]==0).all()
            close(v[...,9],np.broadcast_to(rare,(7,533)))
            if arm in 'NAB':
                np.testing.assert_array_equal(v[0],result['C'][seed,0])
            runs.append(v)
        result[arm]=np.stack(runs)
    return result


def intervals(delta,months):
    # Shape: starts, meetings, endpoints. Build government-specific month sums.
    assert delta.shape==(9,533,8)
    rng=np.random.Generator(np.random.PCG64(49402))
    si=rng.integers(0,9,(N,9))
    mi=rng.integers(0,104,(N,104))
    counts=np.column_stack([np.bincount(m,minlength=104) for m in months])
    while True:
        missing=np.zeros(N,dtype=bool)
        for city in range(2):
            missing|=~(counts[:,city]>0)[mi].any(1)
        if not missing.any():break
        mi[missing]=rng.integers(0,104,(missing.sum(),104))
    out=np.zeros((N,8))
    for city,(data,m) in enumerate(zip(np.split(delta,[257],axis=1),months)):
        totals=np.zeros((104,9,8))
        np.add.at(totals,m,data.transpose(1,0,2))
        for j in range(0,N,4000):
            q=slice(j,j+4000)
            mc=np.zeros((len(mi[q]),104))
            np.add.at(mc,(np.arange(len(mc))[:,None],mi[q]),1)
            denom=mc@counts[:,city]
            sc=np.zeros((len(mc),9))
            np.add.at(sc,(np.arange(len(mc))[:,None],si[q]),1)
            vals=(mc@totals.reshape(104,-1)).reshape(-1,9,8)
            out[q]+=np.einsum('ij,ijk->ik',sc,vals)/(18*denom[:,None])
    for i in [0,17,17371,N-1]:
        direct=[]
        for data,m in zip(np.split(delta,[257],axis=1),months):
            rows=np.concatenate([np.flatnonzero(m==month) for month in mi[i]])
            direct.append(data[si[i]][:,rows].mean((0,1)))
        close(out[i],np.mean(direct,0))
    out.sort(axis=0)
    def quantile(p):
        h=p*(N-1)
        i=int(h)
        return out[i]+(h-i)*(out[i+1]-out[i])
    return quantile(.025/8),quantile(1-.025/8)


def summaries(scores):
    labels='raw cal accuracy logrank mrr topchange rankchange slack offset rare rare_cal rare_rank common_cal common_rank'.split()
    def rows(name):
        with (H/name).open() as f: records=list(csv.DictReader(f))
        table={(r['city'],r['arm'],int(r['step']),int(r.get('seed','0'))):r for r in records}
        assert len(table)==len(records)
        return table
    totals,starts=rows('scores.csv'),rows('starts.csv')
    assert len(totals)==105 and len(starts)==945
    for arm,data in scores.items():
        for city,idx in [('Seattle',0),('Long Beach',1),('Equal city',2)]:
            w=np.zeros(533)
            if idx!=1:w[:257]=1./257
            if idx!=0:w[257:]=1./276
            w/=w.sum()
            means=np.einsum('ijmk,m->ijk',data,w)
            for j,step in enumerate(STEPS):
                row=totals.pop((city,arm,step,0))
                avg=means[:,j].mean(0)
                close([float(row[k]) for k in labels],avg)
                np.testing.assert_allclose(float(row['ppl']),np.exp(avg[1]),rtol=1e-11)
                for h in range(9):
                    item=starts.pop((city,arm,step,46101+h))
                    close([float(item['cal']),float(item['logrank'])],means[h,j,[1,3]])
    assert not totals and not starts
    print('Verified 105 score summaries and 945 start rows.')


def main():
    months,rare=frozen()
    precheck()
    scores=observations(rare)
    summaries(scores)
    delta=np.stack([scores[a][:,-1,:,k]-scores[b][:,-1,:,k] for a,b in PAIRS for k in (1,3)],axis=-1)
    lo,hi=intervals(delta,months)
    by_city=np.stack([x.mean(1) for x in np.split(delta,[257],axis=1)])
    by_seed=by_city.mean(0)
    cities=by_city.mean(1)
    with (H/'tests.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==8 and {r['metric'] for r in rows}==set(NAMES)
    decisions=[]
    for i,key in enumerate(NAMES):
        row,=[r for r in rows if r['metric']==key]
        close([float(row[k]) for k in ('estimate','lo','hi')],[by_seed[:,i].mean(),lo[i],hi[i]])
        close([float(row['seattle']),float(row['longbeach'])],cities[:,i])
        wins=int((by_seed[:,i]<0).sum())
        assert wins==int(row['wins'])
        pos=hi[i]<0 and wins>=8 and np.all(cities[:,i]<0)
        neg=lo[i]>0 and (by_seed[:,i]>0).sum()>=8 and np.all(cities[:,i]>0)
        decision='win' if pos else 'loss' if neg else 'unresolved'
        assert decision==row['decision'],(key,decision)
        decisions.append(decision)
    print('Verified score geometry and eight adjusted intervals across 200000 paired draws.')
    for p,a,b in zip(PAIRS,decisions[::2],decisions[1::2]):
        print(p,a if a==b else 'unresolved')


if __name__=='__main__':main()
