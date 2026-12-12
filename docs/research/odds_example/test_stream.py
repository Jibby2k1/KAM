"""Generated probability streams through the grouped scorer and paired reducer."""
from math import exp,isfinite
from random import Random
from statistics import mean
from types import SimpleNamespace
import json

import numpy as np
import torch
from products import ARMS, MODELS, DIRECT, INCREMENT, SEEDS, train
from token_law import prepare, forecasts, score, prefix_hash
from test_distributions import tape

BATCH=8
IGNORE=-1

def pair_batch(group,device):
    rows=torch.tensor(group if isinstance(group[0],list) else [r['key'] for r in group])
    labels=(rows[:,None]+torch.arange(16)[None,:])%5+2
    return (rows,None,labels,labels,labels),None

def capture(inputs,host):
    steps=(inputs[0][:,None]*16+torch.arange(16)).flatten()
    k=torch.arange(5)[None,:]
    support=(steps[:,None]+k)%3!=0
    a=torch.sin((steps[:,None]+2)*k).double().softmax(1)
    b=torch.cos((steps[:,None]+2)*k).double().softmax(1)
    i,j=support.nonzero(as_tuple=True)
    return SimpleNamespace(host=np.repeat(host,16),support=support,row=i,token=j,mass=(a*support).sum(1),
            stock_in=(b*support).sum(1),stock_out=(b*~support).sum(1),
            native_dist=a,stock_dist=b,corrected=a[i,j],
            features=torch.zeros(len(i),6))

@torch.no_grad()
def process(panel_data,device,collect,theta,params=None):
    rows,groups=panel_data
    n=len(groups)
    counts={k:np.zeros(n,dtype=np.int64) for k in ('all','hit','miss')}
    losses={k:{arm:np.zeros(n) for arm in ARMS} for k in ('token','event','brier','hit','miss')}
    calibration=np.zeros((len(ARMS),10,3))
    clipping={k:{'count':0,'maximum':0.} for k in MODELS}
    sign_stats={k:dict(count=0,hits=0,predicted=0.,score=0.,sham_sum=0.,
                       contrast=0.,product_over_additive=0.,both_over_additive=0.)
                for k in ('positive','negative','zero')}
    refit_error=0.
    batches=[]
    checks=0
    normerr=0.
    gainerr=0.
    for start in range(0,len(rows),BATCH):
        group=rows[start:start+BATCH]
        (sx,sp,sy,lx,ly),_=pair_batch(group,device)
        host=np.asarray([groups[r['group']] for r in group])
        r=prefix_hash(lx,ly!=IGNORE)
        def infer(placeholder):
            def mask(t):
                return torch.where(t==IGNORE,t,torch.full_like(t,placeholder))
            panel=collect((sx,sp,mask(sy),lx,mask(ly)),host)
            data=prepare(panel,theta)
            result=forecasts(data,params,r) if params is not None else None
            return panel.host,data,result
        idx,data,result=infer(2)
        if start==0:
            idx2,data2,result2=infer(3)
            assert np.array_equal(idx2,idx)
            for key in ('x','z','valid','hit_possible','support','conditional','totals'):
                assert torch.equal(data2[key],data[key]),key
            if result is not None:
                assert torch.equal(result2[0],result[0]) and torch.equal(result2[1],result[1])
            checks=len(idx)
            del data2,result2
        normerr=max(normerr,data['normalization'])
        labels=sy[sy!=IGNORE]-2
        assert torch.equal(labels,ly[ly!=IGNORE]-2)
        if result is None:
            hit=data['support'].gather(1,labels[:,None]).flatten()
            valid=data['valid']
            batches.append((data['z'][valid].cpu().numpy(),data['x'][valid].cpu().numpy(),
                hit[valid].cpu().numpy(),r[valid.cpu().numpy()]))
        else:
            hit,token,event,brier,err=score(data,result,labels)
            normerr=max(normerr,result[2])
            gainerr=max(gainerr,err)
            losses_np={k:t.cpu().numpy() for k,t in [('token',token),('event',event),('brier',brier)]}
            probabilities=result[0].cpu().numpy()
        positive=hit.cpu().numpy()
        eligible=data['valid'].cpu().numpy()
        z=data['z'].cpu().numpy()
        prob=torch.sigmoid(data['z']).cpu().numpy()
        residual=positive-prob
        diff=data['x'][:,0].cpu().numpy()-z
        for tag,mask in [('positive',z>0),('negative',z<0),('zero',z==0)]:
            take=mask&eligible
            v=sign_stats[tag]
            v['count']+=int(take.sum())
            v['hits']+=int(positive[take].sum())
            v['predicted']+=float(prob[take].sum())
            v['score']+=float(residual[take].sum())
            v['sham_sum']+=float(r[take].sum())
            v['contrast']+=float((residual[take]*diff[take]).sum())
            if result is not None:
                for arm in ('product','both'):
                    values=losses_np['token']
                    change=values[ARMS.index('additive'),take]-values[ARMS.index(arm),take]
                    v[arm+'_over_additive']+=float(change.sum())
        if result is not None:
            refit_error=max(refit_error,float(result[5][eligible].max(initial=0.)))
            for arm,shift in result[4].items():
                magnitude=np.abs(shift[eligible])
                clipping[arm]['count']+=int((magnitude>8.).sum())
                clipping[arm]['maximum']=max(clipping[arm]['maximum'],float(magnitude.max(initial=0.)))
        for key,mask in (('all',np.ones_like(positive)),('hit',positive),('miss',~positive)):
            counts[key]+=np.bincount(idx[mask],minlength=n)
        if result is not None:
            for j,arm in enumerate(ARMS):
                for key,cols in losses_np.items():
                    losses[key][arm]+=np.bincount(idx,weights=cols[j],minlength=n)
                for key,mask in (('hit',positive),('miss',~positive)):
                    losses[key][arm]+=np.bincount(idx[mask],weights=losses_np['token'][j,mask],minlength=n)
                bins=np.minimum((10*probabilities[j]).astype(int),9)
                for k,w in enumerate((None,probabilities[j],positive.astype(float))):
                    calibration[j,:,k]+=np.bincount(bins,weights=w,minlength=10)
        del data,result
    assert checks>0 and min(counts['all'])>0 and max(normerr,gainerr)<1.e-10
    basics=dict(groups=n,targets=int(counts['all'].sum()),hits=int(counts['hit'].sum()),
                placeholder_rows=checks,normalization=normerr,identity=gainerr)
    basics['signs']=sign_stats
    if params is None:
        for row in sign_stats.values():
            row.pop('product_over_additive')
            row.pop('both_over_additive')
        return tuple(np.concatenate(col,axis=0) for col in zip(*batches)),basics
    return dict(**basics,clipping=clipping,refit_error=refit_error,counts={k:v.tolist() for k,v in counts.items()},
                losses={k:{a:v.tolist() for a,v in d.items()} for k,d in losses.items()},
                calibration={a:calibration[j].tolist() for j,a in enumerate(ARMS)})


def summarize(runs,role):
    n=runs[0]['counts']['all']
    total=sum(n)
    assert all(r['counts']==runs[0]['counts'] for r in runs)
    assert all(r['targets']==total and r['groups']==len(n) and r['placeholder_rows']>0 for r in runs)
    assert min(n)>0 and max(max(r['identity'],r['normalization']) for r in runs)<1e-10
    for r in runs:
        c=r['counts']
        assert all(p==a+b for p,a,b in zip(n,c['hit'],c['miss']))
        assert sum(c['hit'])==r['hits']
        for arm in ARMS:
            assert all(len(r['losses'][k][arm])==len(n) and all(isfinite(u) and u>=0
                       for u in r['losses'][k][arm]) for k in ('token','event','brier','hit','miss'))
            for j,num in enumerate(n):
                v=r['losses']
                assert abs(v['token'][arm][j]-v['hit'][arm][j]-v['miss'][arm][j])<1e-10*num
                assert abs((v['token'][arm][j]-v['token']['combined'][j])
                           -(v['event'][arm][j]-v['event']['combined'][j]))<1e-10*num
            bins=r['calibration'][arm]
            assert len(bins)==10 and sum(b[0] for b in bins)==total and sum(b[2] for b in bins)==r['hits']
            assert all(0<=b[2]<=b[0] and j*b[0]/10-1e-7<=b[1]<=(j+1)*b[0]/10+1e-7
                       for j,b in enumerate(bins))
    def level(arm,key):
        return mean(sum(r['losses'][key][arm]) for r in runs)/total
    levels={}
    for arm in ARMS:
        stats={k:level(arm,k) for k in ('token','event','brier','hit','miss')}
        stats['ppl']=exp(stats['token'])
        stats['pooled_deciles']=[[sum(r['calibration'][arm][j][q] for r in runs)
                                 for q in range(3)] for j in range(10)]
        stats['ece10']=sum(abs(p-y) for _,p,y in stats['pooled_deciles'])/(len(runs)*total)
        levels[arm]=stats
    rng=Random(91371)
    draws=[rng.choices(range(len(n)),k=len(n)) for _ in range(4000)]
    den=[sum(n[j] for j in row) for row in draws]
    def contrast(primary,arm,controls=()):
        delta=[[u-v for u,v in zip(r['losses']['token'][arm],r['losses']['token'][primary])] for r in runs]
        vals=[mean(v) for v in zip(*delta)]
        point=sum(vals)/total
        seed={s:sum(row)/total for s,row in zip(SEEDS,delta)}
        samples=sorted(sum(vals[j] for j in row)/d for row,d in zip(draws,den))
        interval=[samples[99],samples[3899]]
        threshold=.005 if arm=='combined' else .001
        stats={k:levels[arm][k]-levels[primary][k] for k in ('hit','miss','event','brier')}
        assert abs(stats['hit']+stats['miss']-point)<1e-10 and abs(stats['event']-point)<1e-10
        out=dict(mean=point,interval=interval,by_seed=seed,**stats)
        if arm in controls and role!='diagnostic':
            out.update(margin=threshold,passes=min(seed.values())>=threshold and interval[0]>0)
        return out
    direct={k:contrast('product',k,DIRECT) for k in DIRECT}
    both={k:contrast('both',k,INCREMENT) for k in (*INCREMENT,'product')}
    diagnostics={a+'__'+b:contrast(a,b) for a,b in (
        ('additive','combined'),('smooth','additive'),('product','smooth'),
        ('product_clip','additive_clip'),('both_clip','additive_clip'),
        ('product_clip','product'),('additive_clip','additive'),('both_clip','both'),
        ('spline14_clip','spline14'))}
    signs={}
    clip={}
    for seed,r in zip(SEEDS,runs):
        assert r['refit_error']<1e-8
        signs[seed]=r['signs']
        clip[seed]=r['clipping']
        for entry in r['signs'].values():
            assert abs(entry['score']-(entry['hits']-entry['predicted']))<1e-7
        for arm in ('product','both'):
            gain=sum(q[arm+'_over_additive'] for q in r['signs'].values())/total
            ref=sum(r['losses']['token']['additive'])-sum(r['losses']['token'][arm])
            assert abs(gain-ref/total)<1e-10
    return dict(unit='host' if role=='diagnostic' else 'publication_date',groups=len(n),
        targets=total,hits=runs[0]['hits'],levels=levels,product_over=direct,both_over=both,
        diagnostics=diagnostics,signs=signs,clipping=clip,
        max_refit=max(r['refit_error'] for r in runs),
        max_normalization=max(r['normalization'] for r in runs),max_identity=max(r['identity'] for r in runs))


def test():
    torch.set_num_threads(1)
    theta=torch.zeros(6,dtype=torch.double)
    rng=np.random.default_rng(104021)
    data=([{'key':i,'group':i%13} for i in range(107)],dict(enumerate(range(13))))
    rows,basics=process(data,'cpu',capture,theta)
    assert len(rows[0])==basics['targets']==107*16
    records=[]
    for _ in range(3):
        p=train(tape(8192,128,rng),tape(4096,64,rng))
        records.append(process(data,'cpu',capture,theta,json.loads(json.dumps(p))))
    result=summarize(records,'apnic')
    assert result['targets']==basics['targets'] and result['groups']==13
    print('Generated streaming and paired reducer fixture passed',result['targets'])

if __name__=='__main__':
    test()
