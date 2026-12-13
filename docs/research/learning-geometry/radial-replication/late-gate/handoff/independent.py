"""Independent receipt, branch, and statistical audit after analysis.py --score."""
from pathlib import Path
import itertools, csv, hashlib, re, math
import numpy as np

ROOT=Path(__file__).resolve().parent
NEW=ROOT/'receipts'
OLD=ROOT.parent/'xpiecegate-v1'/'receipts'
SEEDS=range(46101,46110)
ARCH=('dot','radial')
PANELS=('XSum','arXiv')
STEPS=(1024,2048)
ARMS='QWDHR'
BLOCK=4800
PAIRS={'W-Q':{'Q':1,'W':-1},'W-R':{'R':1,'W':-1},'W-B':{'B':1,'W':-1},
       'H-D':{'D':1,'H':-1},'D-Q':{'Q':1,'D':-1},'H-W':{'W':1,'H':-1},
       'interaction':{'Q':1,'W':-1,'D':-1,'H':1},'Htrue-L':{'L':1,'Htrue':-1}}

def checked(path):
    assert Path(str(path)+'.sha256').read_text().split()==[hashlib.sha256(path.read_bytes()).hexdigest(),path.name],path
    with np.load(path,allow_pickle=False) as src:
        r=dict(src)
    for k in ('init','head'):
        assert r[k].shape==() and re.fullmatch('[0-9a-f]{64}',r[k].item())
    assert r['trace'].shape==(7,) and len(set(r['trace']))==7
    assert all(re.fullmatch('[0-9a-f]{64}',h) for h in r['trace'])
    vals=r['rows']
    assert vals.shape==(2048,7) and np.isfinite(vals).all()
    assert np.all(vals[:,[0,1,4,5]]>0) and np.max(abs(vals[:,3]))<1.00001
    np.testing.assert_allclose(vals[:,6],.1,atol=0,rtol=1e-5)
    assert np.all((vals[:,2]>=0)&(vals[:,2]<=1))
    arm=path.stem[-1]
    if arm!='B':assert 0<float(r['offset_norm'])<np.inf
    for step,p in itertools.product(STEPS,range(2)):
        v=r[f'p{step}_{p}']
        assert v.shape==(64,{'B':4,'L':5}.get(arm,6)) and np.isfinite(v).all() and v.min()>=0
        hits=v[:,[1,3]]
        assert (hits<=BLOCK).all() and (hits==np.rint(hits)).all()
    return r

def audit():
    expected={f'{d}-{s}-{a}.npz' for d,s,a in itertools.product(ARCH,SEEDS,ARMS)}
    assert {p.name for p in NEW.glob('*.npz')}==expected
    initial={};result={}
    for d,s in itertools.product(ARCH,SEEDS):
        old={a:checked(OLD/f'{d}-{s}-{a}.npz') for a in 'BLQ'}
        z={a:checked(NEW/f'{d}-{s}-{a}.npz') for a in ARMS}
        assert set(old['Q'])==set(z['Q'])-{'boundary','track'}
        for k in old['Q']:np.testing.assert_array_equal(old['Q'][k],z['Q'][k])
        identity=(old['B']['init'].item(),old['B']['head'].item(),old['L']['trace'][0])
        assert initial.setdefault(s,identity)==identity
        assert old['L']['init']==identity[0] and old['L']['head']==identity[1]
        for a,r in z.items():
            assert (r['init'].item(),r['head'].item(),r['trace'][0])==identity
            assert r['boundary'].shape==() and re.fullmatch('[a-f0-9]{64}',r['boundary'].item())
            np.testing.assert_array_equal(r['rows'][0],old['B']['rows'][0])
            tr=r['track']
            assert tr.shape==(2048,4) and np.isfinite(tr).all() and tr.min()>=0
            assert tr[0,0]==0 and tr[:,1:3].max()<=1
            np.testing.assert_array_equal(tr[0,:3],z['Q']['track'][0,:3])
        for left,right in itertools.combinations(ARMS,2):
            a,b=z[left],z[right]
            shared=any(left in pair and right in pair for pair in ('QD','WH'))
            assert (a['boundary'].item()==b['boundary'].item())==shared
            for k,end in [('rows',256),('track',256),('trace',3)]:
                assert np.array_equal(a[k][:end],b[k][:end])==shared,(d,s,left,right,k)
            assert np.all(a['trace'][3:]!=b['trace'][3:]),(d,s,left,right)
        for a,r in {**old,**z}.items():result[d,s,a]=r
    assert all(len(set(col))==9 for col in zip(*initial.values()))
    print('Verified 90 fits, 54 archived files, 18 exact Q replays and 36 shared decoder/probe histories through update 256. Adam moments are not included in the boundary hash.')
    return result

def table(name,columns,count):
    with (ROOT/name).open(newline='') as f:rows=list(csv.DictReader(f))
    lookup={tuple(r[k] for k in columns):r for r in rows}
    assert len(rows)==len(lookup)==count
    return lookup

def check(row,tol=1e-11,**values):
    assert row.keys()==values.keys(),row.keys()^values.keys()
    for k,v in values.items():
        if isinstance(v,(bool,int,str)):assert str(v)==row[k],(k,v,row)
        else:np.testing.assert_allclose(float(row[k]),v,rtol=tol,atol=1e-12,err_msg=f'{k} {row}')

def trajectories(data):
    rows=table('trajectory.csv',('model','arm','through'),1280)
    for d,a in itertools.product(ARCH,ARMS):
        v=np.stack([np.column_stack((data[d,s,a]['track'],data[d,s,a]['rows'][:,2])) for s in SEEDS])
        avg=v.astype(np.float64).reshape(9,128,16,5).mean(axis=(0,2))
        for i,(offset,p,b,g,acc) in enumerate(avg):
            step=16*(i+1)
            # The source uses a float32 reduction over 144 training summaries.
            check(rows[d,a,str(step)],tol=4e-6,model=d,arm=a,through=step,offset=offset,
                  prob=p,brier=b,grad=g,accuracy=acc)
    print('Verified 1280 pre-update training summaries against double-precision reductions.')

def scores(data):
    rows=table('scores.csv',('model','arm','source','step'),56)
    outputs={}
    for d,a,step,p in itertools.product(ARCH,ARMS+'BL',STEPS,range(2)):
        src=PANELS[p]
        raw=np.stack([data[d,s,a][f'p{step}_{p}'] for s in SEEDS])
        v=raw.sum(axis=(0,1))/(9*64*BLOCK)
        check(rows[d,a,src,str(step)],model=d,arm=a,source=src,step=step,nll=v[0],ppl=math.exp(v[0]),
              accuracy=v[1],marker=v[3],zero=v[4] if a!='B' else '',true=v[5] if a in ARMS else '')
        if step==2048:
            outputs[d,src,a]=raw[:,:,0]
            if a=='H':outputs[d,src,'Htrue']=raw[:,:,5]
    print('Verified all 56 score rows including predicted, disabled and true-bit evaluations where recorded.')
    return outputs

def interval(net,starts,blocks):
    draws=np.zeros(len(starts))
    for i in range(9):draws+=starts[:,i]*(blocks@net[i])
    return np.percentile(draws/(9*64*BLOCK),[2.5/32,100-2.5/32])

def effects(scores):
    rows=table('tests.csv',('model','source','contrast'),32)
    rng=np.random.default_rng(48331)
    starts=rng.multinomial(9,[1/9]*9,60000).astype(float)
    common=[]
    for src in PANELS:
        blocks=rng.multinomial(64,[1/64]*64,60000).astype(float)
        for d,label in itertools.product(ARCH,PAIRS):
            net=sum(sign*scores[d,src,k] for k,sign in PAIRS[label].items())
            lo,hi=interval(net,starts,blocks)
            wins=int((net.sum(axis=1)>0).sum())
            passed=bool(wins>=8 and lo>0)
            check(rows[d,src,label],model=d,source=src,contrast=label,saving=net.mean()/BLOCK,
                  wins=wins,lo=lo,hi=hi,passed=passed)
            if label in ('W-Q','W-R','W-B'):common.append(passed)
    assert len(common)==12
    print('Verified all 32 paired savings, interval limits, wins, and decisions.')
    print('Common early benefit',all(common),'with',sum(common),'of 12 required primary comparisons passing.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    verified=audit()
    trajectories(verified)
    effects(scores(verified))
