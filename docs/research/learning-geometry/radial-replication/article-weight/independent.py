"""Independent audit of replay keys, stored summaries and crossed comparisons."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import csv
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'xpiecesmooth-v1'
MODELS = ('dot','radial')
ARMS = 'LF'
SOURCES = dict(wire=32,reviews=32,xsum=48,arxiv=48,c4=48)
SEEDS = range(46101,46110)
AGAINST = ('sham','half','refit','original')
POSITIONS = (1,16,32,64,128,150)


def read(path):
    digest,name = Path(str(path)+'.sha256').read_text().split()
    assert Path(name).name == path.name and sha256(path.read_bytes()).hexdigest() == digest, path
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def synthetic():
    # Rescale likelihoods by a common factor per token and use direct products.
    # Neither production log-sums nor its filtering loop is needed here.
    import mixture
    import record
    import torch
    rng=np.random.default_rng(10413)
    c,n=rng.uniform(.002,.99,size=(2,64,150))
    c[:,30:33]*=1e-14
    n[:,90:92]*=1e-14
    c[5]=n[5]
    grid=np.arange(11)/10
    raw=(c[:,:,None]*(1-grid)+n[:,:,None]*grid)
    scale=np.maximum(c,n)
    scaled=raw/scale[:,:,None]
    cumulative=np.cumprod(scaled,axis=1)
    evidence=cumulative.mean(axis=-1)
    init=np.ones((len(c),1))
    delayed=np.hstack([init,evidence[:,:-1]])
    true=-np.log(scale*evidence/delayed)
    weight=np.hstack([init*.5,(cumulative[:,:-1]*grid).mean(axis=-1)/delayed[:,1:]])
    donor=np.arange(len(c))
    donor=donor//32*32+(donor-1)%32
    sham=-np.log(c+(n-c)*weight[donor])
    oracle=(-np.log(raw)).sum(1).min(1)
    observed=mixture.evaluate(c,n)
    for x,y in zip(observed,(true,sham,weight,oracle)):
        np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-11)
    for t in POSITIONS:
        trial=c.copy()
        trial[:,t-1:]=.04
        a,b,w,_=mixture.evaluate(trial,n)
        np.testing.assert_array_equal(w[:,:t],observed[2][:,:t])
        np.testing.assert_array_equal(a[:,:t-1],observed[0][:,:t-1])
        np.testing.assert_array_equal(b[:,:t-1],observed[1][:,:t-1])
    trial=n.copy()
    trial[31]=.2
    a,b,w,_=mixture.evaluate(c,trial)
    np.testing.assert_array_equal(w[np.arange(len(c))!=31],observed[2][np.arange(len(c))!=31])
    np.testing.assert_array_equal(b[32:],observed[1][32:])
    arr=np.column_stack([np.full(c.size,.27),n.ravel(),c.ravel()])
    block,path=record.record(torch.tensor(arr),torch.tensor([.33,.61],dtype=torch.double))
    loss=lambda a:-np.log((1-a)*c+a*n)
    per_article=np.column_stack([v.mean(axis=1) for v in [true,sham,loss(.5),loss(.61),loss(.33)]]+[oracle/150])
    np.testing.assert_allclose(block,per_article.reshape(2,32,6).mean(1),atol=1e-11,rtol=0)
    per_step=np.stack([weight,weight**2,true,sham,loss(.5)],axis=-1)
    np.testing.assert_allclose(path,per_step.reshape(2,32,150,5).mean(1),atol=1e-10,rtol=0)
    for k in (32,48):
        d=rng.normal(size=(9,k))
        s=rng.multinomial(9,[1/9]*9,80)
        b=rng.multinomial(k,[1/k]*k,80)
        direct=[d[np.repeat(np.arange(9),i)[:,None],np.repeat(np.arange(k),j)].mean()
                for i,j in zip(s,b)]
        np.testing.assert_allclose(interval(d,s,b),np.quantile(direct,[.025/80,1-.025/80]))
    print('Synthetic direct products, oracle, prefixes, donor boundaries, column ordering and explicit bootstrap passed.')


def replay():
    raw=ROOT/'receipts'
    assert (ROOT/'RUN.sha256').read_bytes()==(raw/'RUN.sha256').read_bytes()
    for line in (ROOT/'RUN.sha256').read_text().splitlines():
        digest,name=line.split()
        if name.startswith(('newsfit','medfit')):
            base=ROOT.parent/('xpiecelearn-v1' if '-span' in name else 'xradial-scale-v1')
        elif name.startswith(('xsum','arxiv','c4')) and name.endswith('.npy'):
            base=ROOT.parent/'xpieceoutside-v1'
        else:
            base=ROOT
        assert sha256((base/name).read_bytes()).hexdigest()==digest,name
    names={f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,ARMS)}
    assert {p.name for p in raw.glob('*.npz')}==names
    expected={'trace','init','head','rows','coef'}|{f'{p}{i}' for i in range(5) for p in ('bins','cross','panel')}
    added={f'{p}{i}' for i in range(5) for p in ('pre','path')}
    result={}
    for m,s,a in product(MODELS,SEEDS,ARMS):
        name=f'{m}-{s}-{a}.npz'
        current,prior=read(raw/name),read(OLD/'receipts'/name)
        assert set(prior)==expected and set(current)==expected|added
        for key,arr in prior.items():
            assert arr.dtype==current[key].dtype
            np.testing.assert_array_equal(arr,current[key],err_msg=name+' '+key)
        assert prior['rows'].shape==(2048,7) and prior['trace'].shape==(7,)
        coef=prior['coef']
        assert coef.shape==(15,) and np.isfinite(coef).all()
        assert np.all((0<=coef[:2])&(coef[:2]<=1)) and np.min(coef[6:10])>0
        result[m,s,a]=current
    print('Verified 36 exact training replays, dev coefficients, and all 180 archived panels, crosses and bins.')
    return result


def summaries(fits):
    output={}
    for (m,s,a),row in fits.items():
        for i,(p,n) in enumerate(SOURCES.items()):
            block=row[f'pre{i}']
            path=row[f'path{i}']
            panel=row[f'panel{i}']
            cross=row[f'cross{i}']
            assert block.shape==(n,6) and path.shape==(n,150,5)
            assert panel.shape==(n,7) and cross.shape==(n,5)
            assert np.isfinite(path).all() and np.isfinite(block).all()
            assert block.min()>=0 and path.min()>=0
            # All fixed weights must use doubled escape smoothing.
            fixed=np.column_stack([cross[:,4],panel[:,6],cross[:,0]])
            np.testing.assert_allclose(block[:,2:5],fixed,atol=1e-11,rtol=0)
            np.testing.assert_allclose(path[:,:,2:].mean(axis=1),block[:,:3],atol=1e-11,rtol=0)
            np.testing.assert_allclose(path[:,0,:2],np.tile([.5,.25],(n,1)),atol=1e-12,rtol=0)
            np.testing.assert_allclose(path[:,0,2:4],path[:,0,4:5].repeat(2,axis=1),atol=1e-11,rtol=0)
            mean,square=path[:,:,0],path[:,:,1]
            assert np.all(mean<=1+1e-12) and np.all(square<=mean+1e-12)
            assert np.all(square>=mean**2-1e-12)
            # Extremal shares after a prefix are attained when all evidence favors one endpoint.
            likelihood=(np.arange(11)/10.)[:,None]**np.arange(150)[None,:]
            upper=((np.arange(11)/10.)@likelihood)/likelihood.sum(axis=0)
            assert np.all(mean<=upper+1e-11) and np.all(mean>=1-upper-1e-11)
            assert np.all(np.cumsum(path[:,:,2]-path[:,:,4],axis=1)<=math.log(11)+1e-9)
            bayes=block[:,0]
            oracle=block[:,5]
            assert np.all(oracle<=np.minimum.reduce([panel[:,1],panel[:,2],block[:,2]])+1e-11)
            assert np.all(oracle<=bayes+1e-11) and np.all(150*(bayes-oracle)<=math.log(11)+1e-9)
            # Half is a grid expert. Continuous dev optima are not necessarily grid experts.
            np.testing.assert_allclose((block[:,2]-oracle)-(bayes-oracle),block[:,2]-bayes,atol=1e-12)
            output.setdefault((m,a,p),[]).append((block,path))
    print('Verified double-table anchors, per-position moments, uniform resets, prefix and oracle bounds for all blocks.')
    return {key:tuple(np.stack(column) for column in zip(*items)) for key,items in output.items()}


def interval(d,starts,blocks):
    values=np.einsum('ij,jk,ik->i',starts,d,blocks,optimize=True)/(9*d.shape[1])
    values.sort()
    def percentile(q):
        pos=q*(len(values)-1)
        i=int(pos)
        return values[i]+(pos-i)*(values[i+1]-values[i])
    return percentile(.025/80),percentile(1-.025/80)


def table(filename,keys,n):
    with (ROOT/filename).open(newline='') as stream:
        lines=list(csv.DictReader(stream))
    out={tuple(row[k] for k in keys):row for row in lines}
    assert len(lines)==n==len(out)
    return out


def check_csv(data):
    keys=('model','arm','source')
    scores=table('scores.csv',keys,20)
    paths=table('paths.csv',keys+('position',),3000)
    for key,(block,path) in data.items():
        row=scores[key]
        names=['bayes',*AGAINST,'oracle']
        means=block.reshape(-1,6).mean(axis=0)
        for name,x in zip(names,means):
            np.testing.assert_allclose([float(row[name]),float(row[name+'_ppl'])],
                                       [x,math.exp(x)],rtol=1e-11,atol=1e-12)
        by_article=block.reshape(-1,6)
        opt=by_article[:,2]-by_article[:,5]
        regret=by_article[:,0]-by_article[:,5]
        net=opt-regret
        np.testing.assert_allclose([float(row[name]) for name in ('opportunity','cost','net')],
                                   [opt.mean(),regret.mean(),net.mean()],rtol=1e-11,atol=1e-12)
        trajectory=path.reshape(-1,150,5).mean(axis=0)
        cumulative=0.
        for position,(share,second,bayes,sham,half) in enumerate(trajectory,1):
            record=paths[(*key,str(position))]
            cumulative+=half-bayes
            np.testing.assert_allclose([float(record[name]) for name in ('share','bayes','sham','half','saving_to_date')],
                                       [share,bayes,sham,half,cumulative],rtol=1e-11,atol=1e-12)
            sd=float(record['sd'])
            assert sd>=0
            np.testing.assert_allclose(sd**2+share**2,second,atol=1e-12,rtol=0)
        np.testing.assert_allclose(cumulative,150*net.mean(),atol=1e-10,rtol=0)
    print('Verified 20 score rows, perplexity, opportunity and regret and all 3000 trajectory rows.')


def tests(data):
    rows=table('tests.csv',('model','arm','source','against'),80)
    rng=np.random.default_rng(48603)
    sample=lambda n:rng.multinomial(n,[1/n]*n,100000).astype(float)
    sw=sample(9)
    bw={p:sample(n) for p,n in SOURCES.items()}
    passed={}
    for (m,a,p),(block,path) in data.items():
        for col,label in enumerate(AGAINST,1):
            row=rows[m,a,p,label]
            diff=block[:,:,col]-block[:,:,0]
            lo,hi=interval(diff,sw,bw[p])
            wins=int(np.count_nonzero(diff.sum(axis=1)>0))
            decision=bool(lo>0 and wins>=8)
            np.testing.assert_allclose([float(row[k]) for k in ('saving','lo','hi')],
                                       [diff.mean(),lo,hi],rtol=1e-11,atol=1e-12,err_msg=str(row))
            assert int(row['wins'])==wins and row['passed']==str(decision),row
            passed.setdefault((m,a),[]).append(decision)
    print('Verified all 80 signed savings, crossed intervals, favorable starts and gates.')
    for pair,values in passed.items():
        print(*pair,sum(values),'of 20. Qualifies',all(values))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    synthetic()
    data=summaries(replay())
    check_csv(data)
    tests(data)
