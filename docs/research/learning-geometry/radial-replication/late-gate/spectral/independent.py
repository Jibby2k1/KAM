"""Run after verify.py and analysis.py. Rebuild masks and paired effects without importing study code."""
import csv
import hashlib
import itertools
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SEEDS=tuple(range(46101,46110))
MODELS=('dot','radial')
SOURCES=('XSum','arXiv')
PAIRS=('pair','strict')
FIELDS=set('c marker fd erase_kl remove accuracy_change'.split()) | {
    rule+'_'+suffix for rule in PAIRS
    for suffix in 'lo f hi f1 f2 kl1 kl2 loss1 loss2 acc1 acc2'.split()}

def table(name,keys,n):
    with (ROOT/name).open(newline='') as f:
        rows=list(csv.DictReader(f))
    bykey={tuple(row[k] for k in keys):row for row in rows}
    assert len(bykey)==len(rows)==n,(name,len(rows))
    return bykey

def verify_row(row,expected):
    assert row.keys()==expected.keys(),(row.keys() ^ expected.keys())
    for k,x in expected.items():
        if isinstance(x,(str,bool,int,np.integer,np.bool_)):
            assert row[k]==str(x),(row,k,x)
        else:
            np.testing.assert_allclose(float(row[k]),x,rtol=1e-11,atol=1e-10,equal_nan=True,err_msg=k)

def load(p):
    assert Path(str(p)+'.sha256').read_text().split()==[hashlib.sha256(p.read_bytes()).hexdigest(),p.name],p
    return np.load(p,allow_pickle=False)

def qualify(current,prior):
    assert np.isin(current['marker'],[0,1]).all()
    np.testing.assert_array_equal(current['marker'],prior['marker'])
    ce=np.abs(current['c']-prior['coord'])
    le=np.abs(current['remove']-prior['remove'])
    assert ce.max()<1e-5 and le.max()<=.001 and le.mean()<=1e-5
    f=current['pair_f']
    np.testing.assert_array_equal(f,current['strict_f'])
    assert min(f.min(),current['erase_kl'].min())>0
    fp=np.abs(current['fd']/f-1)
    fo=np.abs(prior['f']/f-1)
    assert np.median(fp)<.01 and np.median(fo)<.01
    assert np.all(current['strict_lo']>=current['pair_lo']-1e-9)
    assert np.all(current['strict_hi']<=current['pair_hi']+1e-9)
    hits=np.stack([current[k] for k in ['accuracy_change','pair_acc1','pair_acc2','strict_acc1','strict_acc2']])
    assert np.isin(hits,[-1,0,1]).all() and np.ptp(hits,axis=0).max()<=1
    for r in PAIRS:
        v=lambda key:current[r+'_'+key]
        lo,hi=v('lo'),v('hi')
        assert np.all(lo<=hi)
        observed=np.mean([v('f1'),v('f2')],axis=0)
        np.testing.assert_allclose(observed,np.maximum(lo,np.minimum(hi,f)),rtol=1e-7,atol=1e-8)
        if r=='strict':
            np.testing.assert_allclose(v('f1'),v('f2'),rtol=1e-7,atol=1e-8)
        local=~((f<lo)|(f>hi))
        ratio=np.mean([v('kl1'),v('kl2')],axis=0)/current['erase_kl']
        mask=local&~((ratio<.8)|(ratio>1.25))
        info=dict(n=len(mask),local=int(local.sum()),eligible=int(mask.sum()),
                  marker=int(current['marker'].sum()),eligible_marker=int(current['marker']@mask),
                  max_coord_error=max(ce),max_loss_error=max(le),mean_loss_error=le.mean(),
                  median_fd_error=np.median(fp),max_fd_error=max(fp),max_orig_error=max(fo))
        yield r,mask,local,info

def reconstruct():
    report=table('eligibility.csv',['model','arm','seed','panel','rule'],216)
    archive={}
    marker={}
    for d,s,a in itertools.product(MODELS,SEEDS,'BFT'):
        filename=f'{d}-{s}-{a}.npz'
        with load(ROOT/'receipts'/filename) as z,load(ROOT.parent/'xpiecefisher-v1'/'receipts'/filename) as old:
            assert z['rows'].shape==(2048,7) and z['trace'].shape==(7,)
            for k in ['init','head','trace','rows']:
                np.testing.assert_array_equal(z[k],old[k])
            keys=z['fields'].tolist()
            assert len(keys)==len(FIELDS) and set(keys)==FIELDS
            for p,src in enumerate(SOURCES):
                matrix=z['site'+str(p)]
                assert matrix.shape==(128,len(FIELDS)) and np.isfinite(matrix).all()
                current={field:matrix[:,i] for i,field in enumerate(keys)}
                original=old[f'd2048_{p}']
                assert original.shape[:2]==(512,2)
                prior={field:original[np.arange(128)*4,0,i] for i,field in enumerate(old['fields'])}
                np.testing.assert_array_equal(marker.setdefault(src,current['marker']),current['marker'])
                for rule,mask,local,info in qualify(current,prior):
                    expected=dict(model=d,arm=a,seed=s,panel=p,rule=rule,**info)
                    verify_row(report[d,a,str(s),str(p),rule],expected)
                    current[rule+'_eligible']=mask
                    current[rule+'_local']=local
                archive[d,a,s,src]=current
    print('PASS 54 checksummed fit pairs, 108 position samples and 216 eligibility summaries.')
    return archive

def paired(y,mask,starts,positions):
    # Evaluate a per-start ratio from independently gathered block columns.
    # Match the documented implementation for any draw with an empty start.
    ok=np.ones(len(starts),bool)
    res=np.zeros(len(starts))
    for j,(values,include) in enumerate(zip(y,mask)):
        ix=np.flatnonzero(include)
        freq=np.bincount(ix//4,minlength=32)
        sums=np.bincount(ix//4,weights=values[ix],minlength=32)
        n=positions@freq
        ok &= n>0
        res += (positions@sums)*starts[:,j]/np.maximum(1,n)
    limits=np.percentile(res[ok]/9,[2.5,97.5]) if ok.mean()>=.99 else (np.nan,np.nan)
    return limits[0],limits[1],int((~ok).sum())

def mean_selected(values,mask):
    return np.array([v[m].mean() if m.any() else np.nan for v,m in zip(values,mask)])

def compare(archive):
    report=table('metrics.csv',['model','source','arm','rule'],48)
    rng=np.random.default_rng(48301)
    starts=rng.multinomial(9,[1/9]*9,size=20000)
    positions=rng.multinomial(32,[1/32]*32,size=20000)
    checks=[]
    print('Primary diagnostic. Coverage, raw removal kept / excluded, excess [interval], wins, cell gate. Millinats.')
    for d,src,a in itertools.product(MODELS,SOURCES,'BFT'):
        def gather(field,arm=a):
            return np.stack([archive[d,arm,s,src][field] for s in SEEDS])
        remove=gather('remove')*1000
        marker=gather('marker').astype(bool)
        for rule in ['primary','local','strict','common']:
            opt='strict' if rule=='strict' else 'pair'
            if rule=='common':
                keep=np.all([gather('pair_eligible',arm) for arm in 'BFT'],axis=0)
            elif rule=='local':
                keep=gather('pair_local')
            else:
                keep=gather(opt+'_eligible')
            sham=np.mean([gather(opt+'_loss1'),gather(opt+'_loss2')],axis=0)*1000
            residual=remove-sham
            seed_effect=mean_selected(residual,keep)
            minimum=int(np.min(np.count_nonzero(keep,axis=1)))
            wins=int(np.sum(seed_effect>0))
            lo,hi,bad=paired(residual,keep,starts,positions)
            passed=bool(minimum>=64 and wins>=8 and lo>0)
            kept=mean_selected(remove,keep).mean()
            effect=seed_effect.mean()
            row=dict(model=d,source=src,arm=a,rule=rule,n=int(keep.sum()),min_n=minimum,
                     coverage=keep.mean(),coverage_active=keep[marker].mean(),coverage_inactive=keep[~marker].mean(),
                     raw=remove.mean(),removal=kept,sham=mean_selected(sham,keep).mean(),
                     effect=effect,lo=lo,hi=hi,wins=wins,pass_cell=passed)
            verify_row(report[d,src,a,rule],row)
            if bad:print('Empty bootstrap draws',d,src,a,rule,bad)
            if rule=='primary':
                missing=mean_selected(remove,~keep)
                excluded=missing[np.isfinite(missing)]
                rejected=excluded.mean() if excluded.size else float('nan')
                print(f'{d} {src} {a} {keep.mean():.3%} {kept:+.5f} / {rejected:+.5f} ({len(excluded)} starts), '
                      f'{effect:+.5f} [{lo:+.5f},{hi:+.5f}] {wins}/9 {passed}')
                if a=='T':checks.append(passed)
    assert len(checks)==4
    print('PASS 48 effect and interval summaries. Shared T criterion',all(checks))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    compare(reconstruct())
