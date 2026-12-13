"""Independent, read-only verification of the key-cost archives and paired decisions."""
import ast
import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent/'xpiececostsplit-v1b'
BASE = HERE.parent/'xpiecerank-v1'
BOOKS = HERE.parent/'xpiecerankfresh-v1'
TEXT = ('wire','reviews','xsum','arxiv','c4')
SPEECH = ('denver','king','alameda')
ARCH = ('dot','radial')
ARMS = ('native','aligned','rotated','first','second')
SIZES = dict(zip((*TEXT,*SPEECH,'openstax'), [256]*5+[365,112,139,880]))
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
    assert all((folder/name).is_file() for name in ['scores.csv','tests.csv'])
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
        expected=[f'{ARCH[i//9]}-{46101+i%9}-C.npz complete' for i in ids]
        assert (r/f'slurm-{jid}.out').read_text().splitlines()==expected
    assert sorted(seen)==list(range(18)) and len(list(r.glob('*.npz')))==18


def load(folder,key):
    p=folder/'receipts'/key
    checksum(p,manifest(Path(str(p)+'.sha256'))[key])
    return np.load(p,allow_pickle=False)


def extract(folder,name):
    klcheck=folder==HERE
    with load(folder,name) as data, load(BASE,name) as text, load(BASE/'transfer',name) as speech, load(BOOKS,name) as books:
        for ref in (text,speech,books):
            np.testing.assert_array_equal(ref['trace'],data['trace'])
            assert data['beta']==ref['dev2048'][0]
        for block in range(2):
            sv=data[f'sv{block}']
            assert sv.shape==(3,65) and (np.diff(sv,axis=1)<=0).all()
            assert (sv[:,-1]>sv[:,0]*1e-10).all()
            assert np.isfinite(data[f'coef{block}']).all()
        if klcheck:
            bound=data['maxerr']
            assert bound.shape==(2,) and np.isfinite(bound).all() and (bound>=0).all()
            with load(PRIMARY,name) as original:
                assert set(data.files)==set(original.files)|{'maxerr'}
                for k in original.files:
                    keep=[0,1,3,4]
                    if k in SIZES or k.endswith('_stats'):
                        np.testing.assert_array_equal(data[k][:,keep],original[k][:,keep])
                    else:
                        np.testing.assert_array_equal(data[k],original[k])
        else:
            bound=np.zeros(2)
        bag={}
        max_average=0.
        for panel,n in SIZES.items():
            x=data[panel]
            stats=data[panel+'_stats']
            assert x.shape==(n,5,3) and stats.shape==(n,5,2,3,4)
            assert np.isfinite(x).all() and np.isfinite(stats).all()
            assert np.all(x[:,:,0]>=x[:,:,1]-1e-11)
            k=stats[...,0]
            assert np.all(k[:,0]==0) and k.min()>-1e-9
            assert np.all(k[:,3,1]==0) and np.all(k[:,4,0]==0)
            close(k[:,3,0],k[:,1,0])
            if klcheck:
                # Per-row checks occur on GPU; the archive retains layer maxima and
                # query-averaged divergence per window, head, block, intervention.
                err=np.abs(k[:,2]-k[:,1])
                assert np.all(err<=bound[None,:,None]+1e-11)
                assert np.all(err<=1e-5*(1+k[:,1])+1e-11)
                max_average=max(max_average,err.max())
            bag[panel]=np.dstack([x,k.mean((2,3)),stats[...,2].mean((2,3))])
        for ref,obs in ((text,np.stack([bag[p][:,0,:3].reshape(8,32,3).mean(1) for p in TEXT])),
                        (speech,np.concatenate([bag[p][:,0,:3] for p in SPEECH])),
                        (books,bag['openstax'][:,0,:3])):
            close(obs,ref['score2048'][...,[1,3,2]])
        return np.concatenate(list(bag.values())),bound,max_average


def layouts():
    months=[np.load(BASE/'intake'/f'{key}-month.npy') for key in SPEECH]
    calendar=np.unique(np.concatenate(months))
    assert len(calendar)==104
    book=np.load(BOOKS/'openstax-book.npy')
    chapter=np.load(BOOKS/'openstax-chapter.npy')
    assert len(np.unique(chapter))==152 and np.array_equal(book,chapter//1000)
    yield 'text', [np.arange(256)+256*i for i in range(5)], [np.arange(256)//32]*5
    yield 'speech', np.split(np.arange(1280,1896),[365,477]), [np.searchsorted(calendar,m) for m in months]
    yield 'books', [np.flatnonzero(book==i)+1896 for i in range(7)], [np.unique(chapter[book==i],return_inverse=True)[1] for i in range(7)]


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
    mixed=[d.reshape(len(d),72) for d in diffs]
    out=np.empty((N,8))
    for start in range(0,N,2000):
        cut=slice(start,start+2000)
        accum=np.zeros((len(sw[cut]),72))
        for ix,w,d in zip(labels,groups,mixed):
            coefficients=w[cut][:,ix].astype(float)
            coefficients/=coefficients.sum(1,keepdims=True)
            accum+=coefficients@d
        out[cut]=(accum.reshape(-1,9,8)*sw[cut,:,None]).sum(1)/(9*len(labels))
    out.sort(axis=0)
    def point(p):
        z=(N-1)*p
        return out[int(z)]+(z-int(z))*(out[int(z)+1]-out[int(z)])
    return point(0.025/24),point(1-0.025/24)


def table(path,fields,count):
    with path.open() as handle:
        records={tuple(row[f] for f in fields):row for row in csv.DictReader(handle)}
    assert len(records)==count
    return records


def verify(folder,seed):
    archive(folder)
    scores=table(folder/'scores.csv',['panel','arch','arm'],30)
    tests=table(folder/'tests.csv',['panel','arch','reference','metric'],24)
    loaded=[extract(folder,f'{a}-{s}-C.npz') for a in ARCH for s in range(46101,46110)]
    data=np.stack([r[0] for r in loaded]).reshape(2,9,2776,5,5)
    if folder==HERE:
        print('Reported maximum row KL discrepancies by block:',np.max([r[1] for r in loaded],axis=0))
        print('Largest absolute discrepancy in stored query means:',max(r[2] for r in loaded))
    passes={a:[] for a in ARCH}
    keys=[(i,k,col) for k in (0,2) for col in range(2) for i in range(2)]
    for index,(panel,parts,labels) in enumerate(layouts()):
        mean=sum(data[:,:,ix].mean(2) for ix in parts)/len(parts)
        for i,arch in enumerate(ARCH):
            for j,mode in enumerate(ARMS):
                values=mean[i,:,j].mean(0)
                values[-1]=np.sqrt(values[-1])
                row=scores.pop((panel,arch,mode))
                close(values,[float(row[k]) for k in ('cal','rank','acc','localKL','rms')])
        diffs=np.stack([(data[i,:,:,1,col]-data[i,:,:,k,col]).T for i,k,col in keys],axis=2)
        split=[diffs[ix] for ix in parts]
        per_seed=np.mean([x.mean(0) for x in split],axis=0)
        lo,hi=intervals(seed+index,panel,labels,split)
        for j,(i,k,col) in enumerate(keys):
            a=ARCH[i]
            row=tests.pop((panel,a,ARMS[k],('cal','logrank')[col]))
            v=per_seed[:,j]
            close([v.mean(),lo[j],hi[j]],[float(row[key]) for key in ('estimate','lo','hi')])
            assert int(row['positive'])==sum(v>0)
            ok=(hi[j]<0 and sum(v<0)>=8) if a=='dot' else (lo[j]>0 and sum(v>0)>=8)
            assert str(ok)==row['passes']
            passes[a].append(ok)
    assert not scores and not tests
    print(folder.name,'verified all 30 summaries and 24 estimates, intervals and decisions.')
    for a,v in passes.items():
        assert len(v)==12
        print(a,'all comparisons passed:',all(v))


if __name__=='__main__':
    verify(PRIMARY,49151)
    verify(HERE,49161)
