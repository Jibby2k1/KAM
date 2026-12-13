"""Independent CPU audit of replay anchors, splits, rare event readouts and 144 decisions."""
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
SOURCES=('wire','reviews','xsum','arxiv','c4','books','manuals','reports','external')
HEADS='BRAPHDX'
PAIRS=('HR','HA','HP','HD','XH','XR','AR','PR')
ARMS='C'
SEEDS=range(46101,46110)
TAIL=.025/144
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
    assert digest(FORMAT/'SEAL.sha256')=='53053b001bd33bd1d017b64dba8fbeabe166a3b79a726c8b1833bd6be1e5eab3'
    assert digest(OLD/'RUN.sha256')=='c088a65c3c202adbdd7d7f98520ee2f1ea97a6af7da4a1021227b3af72fa6546'
    for line in (FORMAT/'SEAL.sha256').read_text().splitlines():
        h,name=line.split()
        assert digest(FORMAT/name)==h,name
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
    assert digest(FORMAT/'RUN.sha256')=='c6372dc1310644457636304142676413bbf865fb5fdc81381862bc47499c8902'
    assert digest(ROOT/'views.npz')==digest(FORMAT/'views.npz')
    assert digest(ROOT/'external.npy')=='16bd0e2d8b02d7f4c448ca396b131ae703ff028affcc5c9971aff07a7ca0ae5e'
    assert digest(ROOT/'fit.npy')=='f4a1fb1137f9200bb17b61cbefd65165ea3dcc806d6f5f1e178cc10d4b48268a'
    assert digest(ROOT/'valid.npy')=='e511f07cc82c5f1f366c1031ad0471a7737fedce8d046473faa1c5c66c7402bb'
    for src in ['news','med']:
        a=np.load(ROOT.parent/'xradial-scale-v1'/(src+'held.npy'))
        for stem,w,h in [('fit',16896,2048),('valid',18944,1024)]:
            j=0 if src=='news' else h
            np.testing.assert_array_equal(a[w:w+h],load(stem)[j:j+h])
    lens=np.array([len(ids[i]) for i in range(2046)])
    table=np.column_stack((np.ones_like(freq),lens,rare))
    with np.load(ROOT/'views.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(lens,d['width'])
    layout={}
    for i,name in enumerate(SOURCES):
        if 5<=i<=7:
            docs=json.loads((FORMAT/(name+'.private')).read_bytes())
            assert len(docs)==1024
            rows=[r[2] for r in docs]
        else:
            rows=load(name)
            assert rows.shape==((512 if i==8 else 1024 if i<2 else 1536),151)
        layout[name]=np.stack([table[w[1:]].sum(0) for w in rows]).reshape(-1,32,3).sum(1)
    print('Verified input seals, archived fit and validation slices, full and prefix target counts, byte widths and rare counts.')
    return layout,rare[load('dev')[:,1:]].mean()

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

def check_ctx(x,layout,bias):
    assert x.shape==(len(layout),len(HEADS),12) and np.isfinite(x).all()
    assert np.all(x[:,:,[0,1,4]]==layout[:,None,:])
    n,_,loss,correct,nr,rl,event,within,mass,brier,sat,shift=np.moveaxis(x,-1,0)
    assert x[:,:,:11].min()>=-1e-6
    for a in correct,sat:
        assert np.all(a==a.round()) and np.all(a<=n)
    assert np.all((n-correct)*np.log(2)<=loss+1e-6)
    assert np.all(rl<=loss+1e-6) and np.all(rl[nr==0]==0)
    np.testing.assert_allclose(loss,event+within,atol=1e-6,rtol=1e-10)
    np.testing.assert_allclose(within,np.repeat(within[:,:1],7,axis=1),atol=1e-6,rtol=1e-10)
    assert np.all(mass<=n+1e-6) and np.all(brier<=n+1e-6)
    assert np.all(brier+1e-6>=(mass-nr)**2/n)
    assert np.all(event+1e-6>=brier*2)
    assert np.all(np.abs(shift)<=45*n+1e-5)
    assert not np.any(sat[:,:2]) and not np.any(shift[:,0])
    np.testing.assert_allclose(shift[:,1],n[:,1]*bias,rtol=1e-6,atol=1e-6)
    assert np.all(mass[:,1]>=mass[:,0]-1e-6)
    assert np.all(rl[:,1]<=rl[:,0]+1e-6)
    assert np.all((loss-rl)[:,1]>=(loss-rl)[:,0]-1e-6)
    increment=event[:,1]-event[:,0]
    for j in [0,1]:
        tangent=bias*(mass[:,j]-nr[:,j])
        assert np.all((increment-tangent)*(1-2*j)>=-1e-6)
    return loss

def training(layout,prevalence):
    names={f'{m}-{s}-C.npz' for m,s in product(MODELS,SEEDS)}
    assert {p.name for p in RAW.glob('*.npz')}==names
    data={};starts={}
    max_diff=0.
    for m,s in product(MODELS,SEEDS):
        name=f'{m}-{s}-C.npz'
        r=checked(RAW/name)
        ref=checked(OLD/'receipts'/name)
        transfer=checked(FORMAT/'receipts'/name)
        assert len(ref)==67 and set(ref)<=set(r)
        for key in ref:
            np.testing.assert_array_equal(r[key],ref[key])
            np.testing.assert_array_equal(transfer[key],ref[key])
        init=(r['init'].item(),r['head'].item(),r['trace'][0])
        assert starts.setdefault(s,init)==init
        diagnostics(r)
        bias,dev,pre,post=ref['bias2048']
        assert 0<bias<10 and abs(prevalence-dev)<1e-12 and abs(post-dev)<1e-10
        for i,p in enumerate(SOURCES):
            x=r[f'ctx{i}']
            loss=check_ctx(x,layout[p],bias)
            if i<5:
                old=ref[f'freq2048_{i}'][:,1:,0]
                new_idx=[0,2,3,4,6,7,8]
                saved=np.stack([old[:,:,0],old[:,:,1],old[:,:,6],ref[f'freq2048_{i}'][:,1:,-1,0],old[:,:,4],old[:,:,5],old[:,:,10]],-1)
                np.testing.assert_allclose(x[:,:2,5],ref[f'freq2048_{i}'][:,1:,-1,1],atol=1e-5,rtol=1e-7)
            elif i<8:
                saved=transfer['result'][i-5,0,1,:,:2][:,:,[0,1,2,3,4,5,8,9]]
                new_idx=[0,1,2,3,4,5,6,7]
            else:saved=None
            if saved is not None:
                actual=x[:,:2,new_idx]
                np.testing.assert_allclose(actual,saved,atol=1e-5,rtol=1e-7)
                max_diff=max(max_diff,np.abs(actual-saved).max())
            data.setdefault((m,p),[]).append(loss)
    assert len(set(starts.values()))==9
    print('Verified 18 replay anchors (67 arrays each), B and R cross-study agreement and all binary/within identities. Max archived aggregate discrepancy',max_diff)
    return {k:np.stack(v) for k,v in data.items()},layout
def diagnostics(r):
    sel,valid,bias=[r[k] for k in ('selection','validation','biases')]
    assert sel.shape==(15,6) and valid.shape==(7,4) and bias.shape==(7,)
    assert all(np.isfinite(x).all() for x in (sel,valid,bias))
    assert np.min(sel[:,:5])>=0 and np.max(sel[:,1])<2e-6
    assert valid.min()>=0 and valid[:,1::2].max()<=1
    np.testing.assert_allclose(valid[0,1::2],valid[1,1::2],rtol=0,atol=1e-12)
    assert bias[0]==0 and abs(bias[1]-r['bias2048'][0])<1e-7 and np.max(np.abs(bias))<=30
    width=np.load(ROOT/'shape.npy').shape[1]
    for arm,q,j,size in zip('APHDX',sel.reshape(5,3,6),range(2,7),[1,2*width+1,193,193,193]):
        weights=r['weights'+arm]
        assert weights.shape==(3*size+1,) and np.isfinite(weights).all()
        assert weights[size:size*2].min()>=.05-1e-8
        np.testing.assert_array_equal(q[:,0],[.01,.001,.0001])
        best=q[q[:,3].argmin()]
        np.testing.assert_allclose(best[3],valid[j,::2].mean(),rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(best[4:],(np.linalg.norm(weights[-size:]),weights[2*size]),rtol=1e-10,atol=1e-12)
        assert np.all(q[:,2]+1e-10>=q[:,0]*.5*q[:,4]**2)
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

def score(data,layout):
    rows=list(csv.DictReader((ROOT/'tests.csv').open()))
    tests={(r['model'],r['source'],r['first']+r['second']):r for r in rows}
    assert len(tests)==len(rows)==144
    rng=np.random.default_rng(48641)
    sample=lambda n:rng.multinomial(n,[1/n]*n,180000)
    starts=sample(9)
    decisions={}
    for p in SOURCES:
        nbytes=layout[p][:,1]
        blocks=sample(len(nbytes))
        for m in MODELS:
            losses=data[m,p]
            for code in PAIRS:
                row=tests[m,p,code]
                a,b=map(HEADS.index,code)
                delta=losses[:,:,b]-losses[:,:,a]
                lo,hi=interval(draws(delta,nbytes,starts,blocks))
                est=delta.sum()/(len(delta)*nbytes.sum()*np.log(2))
                np.testing.assert_allclose([float(row[n]) for n in ('estimate','lo','hi')],
                                           [est,lo,hi],atol=1e-12,rtol=1e-11,err_msg=str(row))
                wins=int(np.count_nonzero(delta.sum(axis=1)>0))
                passed=bool(lo>0 and wins>=8)
                assert int(row['wins'])==wins and str(passed)==row['passed'],row
                decisions[m,p,code]=int(passed)-int(hi<0 and wins<=1)
    print('Verified 144 crossed intervals, favorable seed counts, byte denominators and decisions.')
    for m in MODELS:
        for arm,pairs in [('H',PAIRS[:4]),('X',PAIRS[4:6])]:
            passes=[decisions[m,p,c]>0 for p,c in product(SOURCES[5:],pairs)]
            harm=[p for p in SOURCES[:2] if decisions[m,p,arm+'R']<0]
            print(m,arm,sum(passes),'of',len(passes),'pass. Low-exposure harm',harm,'Qualifies',all(passes) and not harm)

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
            score(*data)
