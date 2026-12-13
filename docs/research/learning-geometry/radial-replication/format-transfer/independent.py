"""Independent CPU audit of replay anchors, splits, group offsets and 34 decisions."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import ast,csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'xpiecefrequency-v1'
RAW=ROOT/'receipts'
MODELS=('dot','radial')
SOURCES=('books','manuals','reports')
ARMS='LCU'
SEEDS=range(46101,46110)
TAIL=.025/34
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def checked(path):
    h,name=Path(str(path)+'.sha256').read_text().split()
    assert digest(path)==h and Path(name).name==path.name
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def locate(name):
    for base in [ROOT,OLD,ROOT.parent/"xpiecemarginal-v1",ROOT.parent/'xpieceoutside-v1',ROOT.parent/'xradial-scale-v1',ROOT.parent/'xpiecelearn-v1']:
        if (base/name).is_file():
            return base/name
    raise FileNotFoundError(name)

def inputs():
    assert digest(ROOT/'SEAL.sha256')=='53053b001bd33bd1d017b64dba8fbeabe166a3b79a726c8b1833bd6be1e5eab3'
    assert digest(OLD/'RUN.sha256')=='c088a65c3c202adbdd7d7f98520ee2f1ea97a6af7da4a1021227b3af72fa6546'
    for line in (ROOT/'SEAL.sha256').read_text().splitlines():
        h,name=line.split()
        assert digest(ROOT/name)==h,name
    baseline={name:h for h,name in map(str.split,(OLD/'RUN.sha256').read_text().splitlines())}
    for name,h in baseline.items():
        if name.endswith('.npy'):
            assert digest(locate(name))==h,name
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
    vocab=json.loads((ROOT.parent/'xbyte-neural-v1'/'stream.json').read_text())['model']['vocab']
    ids={i-2:bytes(ord(c)-256 for c in s) for s,i in vocab.items() if i>=2}
    flags=np.array([(ids[i]==b'@',10 in ids[i],len(ids[i])==1) for i in range(2046)])
    np.testing.assert_array_equal(flags,load('flags'))
    np.testing.assert_array_equal(flags[:,2],load('single'))
    sham=np.zeros(len(freq))
    sham[np.random.Generator(np.random.PCG64(48617)).choice(len(freq),208,replace=False)]=1
    slope=1-np.log1p(freq)/np.log1p(freq.max())
    features=np.stack([rare,sham,slope],axis=1)
    prevalence=features[load('dev')[:,1:]].mean((0,1))
    lens=np.array([len(ids[i]) for i in range(2046)])
    table=np.column_stack((np.ones_like(freq),lens,rare,flags[:,1],features))
    with np.load(ROOT/'views.npz',allow_pickle=False) as d:
        packed=dict(d)
    np.testing.assert_array_equal(lens,packed['width'])
    table_flags=[]
    for i in range(len(ids)):
        piece=ids[i]
        table_flags.append([piece.rstrip(bytes([32,9,13,10])).isalpha(),piece.isalpha()])
    np.testing.assert_array_equal(table_flags,packed['table'])
    layout=np.zeros((3,2,2,32,7))
    for p,name in enumerate(SOURCES):
        docs=json.loads((ROOT/(name+'.private')).read_bytes())
        assert len(docs)==1024
        for j in range(2):
            arrays=[r[2+j] for r in docs]
            np.testing.assert_array_equal([len(x) for x in arrays],packed[f'n{p}{j}'])
            np.testing.assert_array_equal(np.concatenate(arrays),packed[f'x{p}{j}'])
        for i,(_,_,a,b) in enumerate(docs):
            assert a[0]==b[0] and min(len(a),len(b))>=151
            for j,w in enumerate([a,b]):
                t=table[w[1:]]
                layout[p,j,0,i//32]+=t[:150].sum(0)
                layout[p,j,1,i//32]+=t.sum(0)
    np.testing.assert_array_equal(layout[0,0],layout[0,1])
    assert np.all(layout[:,:,0,:,0]==4800)
    print('Verified input seals, development feature means and target, byte, rare and newline counts.')
    return layout,prevalence

def jobs():
    assert (RAW/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    jobs=(RAW/'base.jobs').read_text().splitlines()
    assert 6<=len(jobs)<=8 and all(k in (ROOT/'launch.log').read_text() for k in jobs)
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

def biascheck(diag,prevalence):
    assert diag.shape==(4,) and np.isfinite(diag).all()
    d,p,before,after=diag
    assert abs(p-prevalence)<1e-11 and abs(d)<=10 and 0<before<1 and 0<after<1
    assert d*(after-before)>=-1e-12
    if abs(d)<10-1e-9:
        assert abs(after-p)<1e-11
    else:
        assert d*(p-after)>=-1e-10
    return d

def check_result(x,layout,bias):
    assert x.shape==(3,2,2,32,4,10) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[0,0],x[0,1])
    assert np.all(x[..., [0,1,4,6]]==layout[...,None,:4])
    assert x.min()>=-1e-7
    n,_,loss,correct,nr,rl,nl,ll,event,within=np.moveaxis(x,-1,0)
    assert np.all(correct==correct.round()) and np.all(correct<=n)
    assert np.all((n-correct)*np.log(2)<=loss+1e-6)
    np.testing.assert_allclose(loss,event+within,atol=1e-6,rtol=1e-10)
    np.testing.assert_allclose(within[...,0],within[...,1],atol=1e-6,rtol=1e-10)
    for num,part in ((nr,rl),(nl,ll)):
        assert np.all(part<=loss+1e-6) and np.all(part[num==0]==0)
    # A bounded shift on a feature in [0,1] bounds every log-partition change.
    shifted=loss[...,1:]-loss[...,:1]+bias*layout[...,4:]
    assert np.all(shifted>=n[...,:1]*np.minimum(bias,0)-1e-6)
    assert np.all(shifted<=n[...,:1]*np.maximum(bias,0)+1e-6)
    # Raising rare mass only helps rare targets, lowering it only helps common targets.
    d=bias[0]
    delta=rl[...,1]-rl[...,0]
    assert np.all(delta*d<=1e-6) and np.all((loss[...,1]-loss[...,0]-delta)*d>=-1e-6)
    assert np.all(x[:,:,1]>=x[:,:,0]-1e-6)

def training(layout,prevalence):
    file_set={f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,ARMS)}
    assert {p.name for p in RAW.glob('*.npz')}==file_set
    data={}
    starts={}
    for m,s,a in product(MODELS,SEEDS,ARMS):
        name=f'{m}-{s}-{a}.npz'
        r=checked(RAW/name)
        ref=checked(OLD/'receipts'/name)
        assert len(ref)==67 and set(r)==set(ref)|{'result','offsets'}
        for key in ref:
            np.testing.assert_array_equal(r[key],ref[key])
        init=(r['init'].item(),r['head'].item(),r['trace'][0])
        assert starts.setdefault(s,init)==init
        v=r['offsets']
        assert v.shape==(3,4)
        np.testing.assert_allclose(v[0],ref['bias2048'],rtol=0,atol=1e-10)
        for row,p in zip(v,prevalence):
            biascheck(row,p)
        check_result(r['result'],layout,v[:,0])
        data.setdefault((m,a),[]).append(r['result'])
    assert len(set(starts.values()))==9
    print('Verified all 54 exact replay anchors, 162 offset diagnostics and 54 transfer arrays including book identity and rare conditional invariance.')
    return {k:np.stack(v) for k,v in data.items()}

def draws(delta,nbytes,starts,blocks):
    total=np.einsum('ij,jk,ik->i',starts,delta,blocks,optimize=True)
    den=(blocks@nbytes)*starts.sum(1)
    return total/(den*np.log(2))

def interval(x):
    x.sort()
    def at(q):
        i=q*(len(x)-1)
        j=int(i)
        return x[j]+(i-j)*(x[j+1]-x[j])
    return at(TAIL),at(1-TAIL)

def score(data):
    rows=list(csv.DictReader((ROOT/'tests.csv').open()))
    tests={(r['model'],r['source'],r['control']):r for r in rows}
    assert len(tests)==len(rows)==34
    rng=np.random.default_rng(48618)
    sample=lambda n:rng.multinomial(n,[1/n]*n,120000)
    starts=sample(9)
    decisions={}
    for i,p in enumerate(SOURCES):
        blocks=sample(32)
        for m in MODELS:
            c=data[m,'C'][:,i,:,1]
            nbytes=c[0,0,:,0,1]
            gain=c[:,:,:,0,2]-c[:,:,:,1,2]
            baseline=c[:,0,:,1,2]
            controls=dict(CB=gain[:,0],CS=c[:,0,:,2,2]-baseline,CF=c[:,0,:,3,2]-baseline,
                          LR=data[m,'L'][:,i,0,1,:,1,2]-baseline,UR=data[m,'U'][:,i,0,1,:,1,2]-baseline)
            if i:controls['interaction']=gain[:,0]-gain[:,1]
            for code,delta in controls.items():
                row=tests[m,p,code]
                lo,hi=interval(draws(delta,nbytes,starts,blocks))
                est=delta.sum()/(len(delta)*nbytes.sum()*np.log(2))
                np.testing.assert_allclose([float(row[k]) for k in ('estimate','lo','hi')],
                                           [est,lo,hi],atol=1e-12,rtol=1e-11,err_msg=str(row))
                wins=int(np.count_nonzero(delta.sum(axis=1)>0))
                passed=bool(lo>0 and wins>=8)
                assert int(row['wins'])==wins and str(passed)==row['passed'],row
                decisions.setdefault(code,[]).append(passed)
    print('Verified 34 crossed intervals, favorable seed counts, paired byte denominators and decisions.')
    for k,v in decisions.items():
        assert len(v)==(4 if k=='interaction' else 6)
        print(k,sum(v),'of',len(v),'pass')
    print('Broad rare-intercept transfer',all(decisions['CB']+decisions['CS']))

def fixture():
    rng=np.random.default_rng(48619)
    z=rng.normal(size=(9,32))
    counts=rng.integers(10,1000,size=32)
    s=rng.multinomial(9,[1/9]*9,128)
    b=rng.multinomial(32,[1/32]*32,128)
    direct=[]
    for i,j in zip(s,b):
        ii,jj=np.repeat(np.arange(9),i),np.repeat(np.arange(32),j)
        direct.append(z[ii[:,None],jj].sum()/len(ii)/counts[jj].sum()/np.log(2))
    np.testing.assert_allclose(draws(z,counts,s,b),direct)
    np.testing.assert_allclose(interval(draws(z,counts,s,b)),np.quantile(direct,[TAIL,1-TAIL]))
    print('Explicit paired ratio resampling passed.')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    fixture()
    args=inputs()
    if '--inputs-only' not in sys.argv:
        jobs()
        data=training(*args)
        if '--receipts-only' not in sys.argv:
            score(data)
