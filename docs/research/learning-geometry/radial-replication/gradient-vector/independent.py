"""Independent, read-only verification of the key-gradient vector archives and paired decisions."""
import ast
import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

BASE = HERE.parent/'xpiecerank-v1'
BOOKS = HERE.parent/'xpiecerankfresh-v1'
TEXT = ('wire','reviews','xsum','arxiv','c4')
SPEECH = ('denver','king','alameda')
GRAD = HERE.parent/'xpiececostgrad-v1'
ARMS = 'IDMRB'
STEPS = (0,32,128,512,1024,1536,2048)
METRICS = 'raw cal acc logrank mrr topchange rankchange slack offset rare rare_cal rare_logrank common_cal common_logrank'.split()
PAIRS = ('DM','IM','DB','ID','MB','IR','BR')
N = 180000


def checksum(path,expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, path


def manifest(file):
    return {line.split()[1]:line.split()[0] for line in file.read_text().splitlines()}


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-11)


def archive(folder):
    assert __debug__
    r=folder/'receipts'
    assert all((folder/name).is_file() for name in ['scores.csv','tests.csv','sources.csv'])
    assert (folder/'RUN.sha256').read_bytes()==(r/'RUN.sha256').read_bytes()
    run=manifest(folder/'RUN.sha256')
    shared=manifest(folder/'shared.sha256')
    for key,digest in run.items():
        if key in shared:
            assert shared[key]==digest
        else:
            checksum(folder/key,digest)
    for root in (BASE/'intake',BOOKS):
        for key,digest in manifest(root/'SEAL.sha256').items():
            if key.endswith('.npy'):
                checksum(root/key,digest)
                if key in run:
                    assert run[key]==digest
    jobs=(r/'base.jobs').read_text().splitlines()
    entries=[row.split('|') for row in (r/'base.accounting').read_text().splitlines()]
    receipts={e[0]:e for e in entries}
    assert len(jobs)==len(entries)==len(receipts)
    seen=[]
    for job in jobs:
        jid,acct,task=job.split(' ',2)
        row=receipts.pop(jid)
        assert row[1:3]==['COMPLETED','0:0'] and 'gres/gpu:l4=1' in row[-1]
        if acct!=row[3]:
            assert f'{jid} PENDING {row[3]} ' in (folder/'reassignment.log').read_text()
        ids=ast.literal_eval(task)
        seen.extend(ids)
        expected=[f'radial-{46101+i%9}-{ARMS[i//9]}.npz complete' for i in ids]
        assert (r/f'slurm-{jid}.out').read_text().splitlines()==expected
    assert sorted(seen)==list(range(36)) and len(list(r.glob('*.npz')))==36


def load(folder,key):
    p=folder/'receipts'/key
    checksum(p,manifest(Path(str(p)+'.sha256'))[key])
    return np.load(p,allow_pickle=False)


def layouts():
    months=[np.load(BASE/'intake'/f'{key}-month.npy') for key in SPEECH]
    calendar=np.unique(np.concatenate(months))
    assert len(calendar)==104
    book=np.load(BOOKS/'openstax-book.npy')
    chapter=np.load(BOOKS/'openstax-chapter.npy')
    assert len(np.unique(chapter))==152 and np.array_equal(book,chapter//1000)
    yield 'text', [np.arange(8)+8*i for i in range(5)], [np.arange(8)]*5
    yield 'speech', np.split(np.arange(40,656),[365,477]), [np.searchsorted(calendar,m) for m in months]
    yield 'books', [np.flatnonzero(book==i)+656 for i in range(7)], [np.unique(chapter[book==i],return_inverse=True)[1] for i in range(7)]


def intervals(seed,panel,labels,diffs):
    rng=np.random.Generator(np.random.PCG64(seed))
    def sample(n,size=N):
        return rng.multinomial(n,np.full(n,1/n),size).astype(np.int16)
    sw=sample(9)
    if panel=='speech':
        shared=sample(104)
        while True:
            bad=np.logical_or.reduce([shared[:,ix].max(1)==0 for ix in labels])
            if not bad.any():
                break
            shared[bad]=sample(104,int(bad.sum()))
        groups=[shared]*3
    else:
        groups=[sample(len(np.unique(ix))) for ix in labels]
    mixed=[d.reshape(len(d),126) for d in diffs]
    out=np.empty((N,14))
    for start in range(0,N,2000):
        cut=slice(start,start+2000)
        accum=np.zeros((len(sw[cut]),126))
        for ix,w,d in zip(labels,groups,mixed):
            coefficients=w[cut][:,ix].astype(float)
            coefficients/=coefficients.sum(1,keepdims=True)
            accum+=coefficients@d
        out[cut]=(accum.reshape(-1,9,14)*sw[cut,:,None]).sum(1)/(9*len(labels))
    out.sort(axis=0)
    def point(p):
        z=(N-1)*p
        return out[int(z)]+(z-int(z))*(out[int(z)+1]-out[int(z)])
    return point(0.025/42),point(1-0.025/42)


def rare_rates():
    p=HERE.parent/'xpiececontext-v1'/'freq.npy'
    checksum(p,manifest(HERE/'RUN.sha256')['freq.npy'])
    freq=np.load(p)
    assert freq.shape==(2046,) and freq.sum()==32768*150
    targets=np.concatenate([np.load(HERE/(tag+'.npy'))[:,1:] for tag in (*SPEECH,'openstax')])
    assert targets.shape==(1496,150) and targets.min()>=0 and targets.max()<2046
    return (freq[targets]<10).mean(1)


def reference(seed,arch):
    name=f'{arch}-{seed}-C.npz'
    z=np.full((7,1536,14),np.nan)
    with load(BASE,name) as txt, load(BASE/'transfer',name) as speech, load(BOOKS,name) as books:
        ref={k:txt[k] for k in txt if not k.startswith('score')}
        for key,val in ref.items():
            for d in (speech,books):
                np.testing.assert_array_equal(d[key],val)
        for i,j in enumerate(STEPS):
            k=f'score{j}'
            z[i,:40,:9]=txt[k].reshape(40,9)
            z[i,40:656,:9]=speech[k]
            z[i,656:]=books[k]
    assert np.isfinite(z[:,:,:9]).all() and np.isfinite(z[:,656:]).all()
    return z,ref


def check_windows(v,rare):
    assert v.shape==(7,2776,14) and np.isfinite(v).all()
    assert np.all(v[...,7]>=-1e-10) and np.all(v[...,3]<=np.log(2046)+1e-11)
    for total,a,b in ((0,1,8),(1,3,7),(1,10,12),(3,11,13)):
        close(v[...,total]-v[...,a],v[...,b])
    for k in (2,5,6,9):
        x=v[...,k]
        assert x.min()>=0 and x.max()<=1
        close(x*150,np.rint(x*150))
    assert np.all(v[0,:,5:7]==0)
    assert np.all(v[...,4]+1e-11>=v[...,2]) and np.all(v[...,4]<=1)
    assert np.all(v[...,9]==v[0,:,9])
    close(v[0,1280:,9],rare)
    for k in (5,6):
        assert np.all(np.abs(np.diff(v[...,2],axis=0))<=v[1:,:,k]+1e-11)


def check_geometry(g,arm):
    assert g.shape==(2048,10) and np.isfinite(g).all()
    assert (g[:,:2]>=0).all() and np.max(abs(g[:,2]))<=1.000001
    assert (g[:,3:]>=0).all() and (g[:,3:8]<=1.000001).all()
    assert g[:,8].max()<1e-4
    if arm=='I':
        assert np.all(g[:,8:]==0)
    # Each update has 32 sequences, 150 keys per sequence and 3 heads.
    counts=g[:,5:8].astype(float)*14400
    np.testing.assert_allclose(counts,np.rint(counts),atol=.002,rtol=0)
    # Cauchy-Schwarz applied separately to radial and tangential projections.
    sx,sy=g[:,3:5].astype(float).T
    tx,ty=1.-g[:,5:7].astype(float).T-[sx,sy]
    assert np.minimum(tx,ty).min()>=-1e-6
    bound=np.sqrt(sx*sy)+np.sqrt(np.maximum(tx,0)*np.maximum(ty,0))
    assert np.all(np.abs(g[:,2])<=bound+2e-6)
    return np.rint(counts).sum(0).astype(int),g[:,8:].max(0)


def extract(seed,rare):
    c,ref=reference(seed,'radial')
    with load(GRAD,f'radial-{seed}-C.npz') as original:
        for k in ref:
            np.testing.assert_array_equal(ref[k],original[k])
        native=np.stack([original[f'score{j}'] for j in STEPS])
    runs=[]
    diagnostics=[]
    for arm in ARMS:
        with load(GRAD if arm=='B' else HERE,f'radial-{seed}-{arm}.npz') as d:
            keys=set(ref)|{f'score{j}' for j in STEPS}
            if arm!='B':
                keys.add('geometry')
                g=d['geometry']
                diagnostics.append(check_geometry(g,arm))
                if arm=='I':
                    initial_geometry=g[0,:8].copy()
                else:
                    np.testing.assert_array_equal(g[0,:8],initial_geometry)
            assert set(d.files)==keys
            for k in (ref if arm=='I' else ('init','head','dev0')):
                np.testing.assert_array_equal(d[k],ref[k])
            assert d['trace'].shape==(7,) and d['trace'][0]==ref['trace'][0]
            assert (d['trace'][1]==ref['trace'][1])==(arm=='I')
            assert d['rows'].shape==(2048,7) and np.isfinite(d['rows']).all()
            np.testing.assert_array_equal(d['rows'][0,:3],ref['rows'][0,:3])
            for j in STEPS:
                dev=d[f'dev{j}']
                assert dev.shape==(6,) and np.isfinite(dev).all()
                assert .5<=dev[0]<=2 and dev[2]<=dev[1]+2e-6
            v=np.stack([d[f'score{j}'] for j in STEPS])
            check_windows(v,rare)
            np.testing.assert_array_equal(v[0],native[0])
            blocks=v[:,:1280].reshape(7,40,32,14).mean(2)
            if arm=='I':
                np.testing.assert_array_equal(v,native)
                np.testing.assert_array_equal(v[:,1280:1896,:9],c[:,40:656,:9])
                np.testing.assert_array_equal(v[:,1896:],c[:,656:])
                close(blocks[...,:9],c[:,:40,:9])
            runs.append(np.concatenate((blocks,v[:,1280:]),axis=1))
    return np.stack(runs),native[0,:,9],diagnostics


def table(name,fields,count):
    with (HERE/(name+'.csv')).open() as handle:
        rows=list(csv.DictReader(handle))
    records={tuple(row[f] for f in fields.split()):row for row in rows}
    assert len(records)==len(rows)==count
    return records


def verify():
    archive(HERE)
    rare=rare_rates()
    runs,rates,diagnostics=zip(*(extract(s,rare) for s in range(46101,46110)))
    assert np.all(np.stack(rates)==rates[0])
    data=dict(zip(ARMS,np.stack(runs,axis=1)))
    print('Verified 36 runs, identity replay against C, B controls, initial equality and window identities.')
    for arm,records in zip(ARMS[:-1],zip(*diagnostics)):
        zeros,errors=zip(*records)
        print(arm,'zero x/y/k counts',np.sum(zeros,axis=0),'max relative and absolute norm errors',np.max(errors,axis=0))
    scores=table('scores','panel arm step',105)
    sources=table('sources','panel arm step source',525)
    tests=table('tests','panel first second metric',42)
    decisions={pair:[] for pair in PAIRS}
    keys=[(pair,k) for pair in PAIRS for k in (1,3)]
    for index,(panel,parts,labels) in enumerate(layouts()):
        for arm,z in data.items():
            by_source=np.stack([z[:,:,ix,:].mean((0,2)) for ix in parts])
            for t,step in enumerate(STEPS):
                key=panel,arm,str(step)
                for h,source in enumerate(by_source):
                    row=sources.pop(key+(str(h),))
                    close(source[t,[1,3]],[float(row['cal']),float(row['logrank'])])
                avg=by_source[:,t].mean(0)
                row=scores.pop(key)
                np.testing.assert_allclose(np.exp(avg[1]),float(row['ppl']),rtol=1e-12,atol=1e-11)
                for k,metric in enumerate(METRICS):
                    close(avg[k],float(row[metric]))
        # Reconstruct final endpoints from raw loss minus offset, then subtract rank slack.
        endpoint={a:z[:,-1,:,0]-z[:,-1,:,8] for a,z in data.items()}
        def value(a,k):
            return endpoint[a] if k==1 else endpoint[a]-data[a][:,-1,:,7]
        diffs=np.stack([(value(a,k)-value(b,k)).T for (a,b),k in keys],axis=2)
        split=[diffs[ix] for ix in parts]
        by_seed=np.mean([d.mean(0) for d in split],axis=0)
        lo,hi=intervals(49181+index,panel,labels,split)
        for j,(pair,k) in enumerate(keys):
            row=tests.pop((panel,*pair,METRICS[k]))
            v=by_seed[:,j]
            close([v.mean(),lo[j],hi[j]],[float(row[f]) for f in ('estimate','lo','hi')])
            assert int(row['wins'])==sum(v<0)
            verdict='unresolved'
            if hi[j]<0 and sum(v<0)>=8:
                verdict='win'
            if lo[j]>0 and sum(v>0)>=8:
                verdict='loss'
            assert verdict==row['decision']
            decisions[pair].append(verdict)
    assert not scores and not tests and not sources
    print('Verified 105 trajectories, 525 source rows and 42 estimates, intervals and decisions.')
    joint={}
    for pair,v in decisions.items():
        assert len(v)==6
        joint[pair]=v[0] if len(set(v))==1 else 'unresolved'
        print(pair,'joint decision',joint[pair])
    direction=joint['DM']==joint['IM']==joint['DB']=='win'
    length=joint['DM']=='loss' and joint['ID']==joint['MB']=='win'
    print('Priority', 'full direction' if direction else 'full length' if length else 'unresolved')


if __name__=='__main__':
    verify()
