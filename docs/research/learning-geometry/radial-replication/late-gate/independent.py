"""Independent gate receipt and contrast audit. Run after analysis.py --score."""
from pathlib import Path
import csv
import hashlib
import itertools
import math
import re
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'xpieceaux-v1'/'receipts'
NEW=ROOT/'receipts'
MODELS=('dot','radial')
SOURCES=('XSum','arXiv')
STEPS=(1024,2048)
SEEDS=tuple(range(46101,46110))
LATE='LCSPEQ'
ALL='BFT'+LATE
BLOCK=32*150
TARGETS=9*64*BLOCK
PAIRS={'L':'BCS','P':'BCSE','Q':'PTBE'}
CORE={'trace','init','head','rows'}|{f'p{step}_{idx}' for step in STEPS for idx in range(2)}

def reference(name,columns,count):
    with (ROOT/name).open(newline='') as f:
        rows=list(csv.DictReader(f))
    lookup={tuple(r[c] for c in columns):r for r in rows}
    assert len(rows)==len(lookup)==count,name
    return lookup

def compare(row,**expected):
    assert row.keys()==expected.keys(),row.keys()^expected.keys()
    for key,v in expected.items():
        if isinstance(v,(str,bool,int)):
            assert row[key]==str(v),(row,key,v)
        else:
            np.testing.assert_allclose(float(row[key]),v,rtol=1e-11,atol=1e-12,err_msg=f'{key} {row}')

def read(path,arm):
    assert Path(str(path)+'.sha256').read_text().split()==[hashlib.sha256(path.read_bytes()).hexdigest(),path.name],path
    with np.load(path,allow_pickle=False) as f:
        r=dict(f)
    assert set(r)==(CORE|({'offset_norm'} if arm in LATE else set())),path
    if arm in LATE:
        assert r['offset_norm'].shape==() and math.isfinite(float(r['offset_norm'])) and r['offset_norm']>0,path
    assert r['trace'].shape==(7,) and len(set(r['trace']))==7
    assert r['init'].shape==r['head'].shape==()
    assert (r['init'].item()==r['trace'][0])==(arm in 'BT')
    for h in [r['init'].item(),r['head'].item(),*r['trace']]:
        assert re.fullmatch('[a-f0-9]{64}',h),path
    t=r['rows']
    assert t.shape==(2048,7) and np.isfinite(t).all()
    assert (t[:,[0,1,4,5]]>0).all() and abs(t[:,3]).max()<=1.00001
    assert t[:,2].min()>=0 and t[:,2].max()<=1
    np.testing.assert_allclose(t[:,2]*BLOCK,np.rint(t[:,2]*BLOCK),rtol=0,atol=.0005)
    np.testing.assert_allclose(t[:,6],.1,rtol=1e-5,atol=0)
    width=6 if arm in 'PQ' else 5 if arm in LATE else 4
    for step,p in itertools.product(STEPS,range(2)):
        v=r[f'p{step}_{p}']
        assert v.shape==(64,width) and np.isfinite(v).all() and v.min()>=0
        counts=v[:,[1,3]]
        assert (counts<=BLOCK).all() and (counts==np.rint(counts)).all()
    return r

def replay():
    expected={f'{d}-{s}-{a}.npz' for d,s,a in itertools.product(MODELS,SEEDS,'B'+LATE)}
    assert {p.name for p in NEW.glob('*.npz')}==expected
    assert (NEW/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    for line in (ROOT/'RUN.sha256').read_text().splitlines():
        sha,filename=line.split()
        if filename.endswith(('.py','.md','.sbatch')):
            assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==sha,filename
    init={};initial_flag={};seen=set();panels={}
    for d,s in itertools.product(MODELS,SEEDS):
        archived=read(OLD/f'{d}-{s}-B.npz','B')
        for a in ALL:
            receipt=read((OLD if a in 'FT' else NEW)/f'{d}-{s}-{a}.npz',a)
            if a=='B':
                for k in CORE:np.testing.assert_array_equal(receipt[k],archived[k])
            pair=receipt['init'].item(),receipt['head'].item()
            assert init.setdefault(s,pair)==pair
            if a in LATE+'F':
                assert initial_flag.setdefault(s,receipt['trace'][0])==receipt['trace'][0]
            for h in receipt['trace'][1:]:
                assert h not in seen,(d,a,s,h)
                seen.add(h)
            # Training label differs only in E. All first language gradients at the interface match.
            fields=[0,4] if a=='E' else list(range(7))
            np.testing.assert_array_equal(receipt['rows'][0,fields],archived['rows'][0,fields])
            for step,j in itertools.product(STEPS,range(2)):
                panels.setdefault((d,SOURCES[j],step,a),[]).append(receipt[f'p{step}_{j}'])
    assert all(len(set(col))==9 for col in zip(*init.values()))
    print('PASS 126 new files and 54 original files; 18 exact baseline replays, initial decoder, readout, gradient and score checks.')
    return {k:np.stack(v) for k,v in panels.items()}

def scores(panels):
    reported=reference('scores.csv',['model','source','step','arm'],72)
    for (d,p,j,a),raw in panels.items():
        v=raw.sum(axis=(0,1))/TARGETS
        compare(reported[d,p,str(j),a],model=d,source=p,step=j,arm=a,nll=v[0],
                ppl=math.exp(v[0]),accuracy=v[1],probe_nll=v[2],probe_accuracy=v[3],
                zero=v[4] if a in LATE else '',true=v[5] if a in 'PQ' else '')
    print('PASS 72 score rows including 48 zero interventions and 16 true-bit substitutions.')

def interval(matrix,starts,blocks):
    # Resample blocks within each paired start, then weight their means by start multiplicity.
    values=np.zeros(len(starts))
    for i in range(9):
        values += starts[:,i]*(blocks@matrix[i])
    values /= (9*64*BLOCK)
    return np.percentile(values,[2.5/44,100-2.5/44])

def effects(panels):
    reported=reference('tests.csv',['model','source','candidate','control'],44)
    rng=np.random.default_rng(48315)
    starts=rng.multinomial(9,[1/9]*9,60000).astype(float)
    passed={a:[] for a in PAIRS}
    for p in SOURCES:
        blocks=rng.multinomial(64,[1/64]*64,60000).astype(float)
        for d,a in itertools.product(MODELS,PAIRS):
            for b in PAIRS[a]:
                net=panels[d,p,2048,b][:,:,0]-panels[d,p,2048,a][:,:,0]
                lo,hi=interval(net,starts,blocks)
                wins=int(np.count_nonzero(net.sum(axis=1)>0))
                ok=bool(wins>=8 and lo>0)
                compare(reported[d,p,a,b],model=d,source=p,candidate=a,control=b,
                        saving=net.sum()/TARGETS,wins=wins,lo=lo,hi=hi,passed=ok)
                passed[a].append(ok)
    print('PASS 44 paired means, start counts, two-sided Bonferroni intervals and gates.')
    for a,b in PAIRS.items():
        assert len(passed[a])==len(b)*4
        print(a,sum(passed[a]),'of',len(passed[a]),'shared',all(passed[a]))
    if not all(passed['L']):
        print('Late access did not clear the common gate. Timing attribution requires independent replication.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    data=replay()
    scores(data)
    effects(data)
