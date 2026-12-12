"""Masked gate inputs, training and retrospective fixed-parameter controls."""
import numpy as np
from scipy.special import expit
import matched_gate as fit

REGIMES=('learned','base','stock','vote','peak','blank','entropy','tv','linear')
PRIMARY=('vote','stock','base','peak','blank')
COLS=[11,12]
OTHERS=[10,13]
DIRECTIONS=('v_entropy','v_tv','stock_entropy','stock_tv','base_entropy','base_tv','maximum','collision')

def inputs(t,cues):
    n=len(t['z'])
    assert cues.shape==(n,8) and np.isfinite(cues).all()
    x=t['x']
    v,s,b,pe=np.split(cues,4,axis=1)
    w=np.divide(t['a0'],t['s'],out=np.zeros(n),where=t['s']>0)
    np.testing.assert_allclose(s[:,1],w*v[:,1],atol=1.e-10,rtol=0)
    linear=(1-w)*x[:,2]+w*v[:,0]
    assert np.min(s[:,0]-linear)>-1.e-10
    ans={'learned':x[:,3:5], 'base':b, 'stock':s, 'vote':v, 'peak':pe,
         'blank':np.zeros((n,2)), 'entropy':np.column_stack((v[:,0],x[:,4])),
         'tv':np.column_stack((x[:,3],v[:,1])), 'linear':np.column_stack((linear,s[:,1]))}
    assert tuple(ans)==REGIMES
    return ans

def substitute(t,pair):
    x=t['x'].copy()
    x[:,3:5]=pair
    return dict(t,x=x)

def signature(kind):
    names={'learned':('learned_entropy','conditional_tv'),'vote':DIRECTIONS[:2],
           'stock':DIRECTIONS[2:4], 'base':DIRECTIONS[4:6], 'peak':DIRECTIONS[6:8],
           'entropy':('v_entropy','conditional_tv'),'tv':('learned_entropy','v_tv'),
           'blank':('zero','zero'),'linear':('linear_entropy','stock_tv')}
    return [*fit.FEATURES[:3],*names[kind],fit.FEATURES[-1]]

def train_one(kind,t,c,p,q):
    a,b=substitute(t,p),substitute(c,q)
    params=fit.train(a,b)
    X=fit._design(a,params['stats'])[a['valid']]
    vals=np.linalg.svd(X,compute_uv=False)
    return dict(kind=kind,descriptors=signature(kind),rank=int(sum(vals>vals[0]*1.e-10)),
                relative_singular=(vals/vals[0]).tolist(),params=params)

def design(kind,t,pair,record):
    assert kind==record['kind'] and signature(kind)==record['descriptors']
    return fit._design(substitute(t,pair),record['params']['stats'])

def swaps(t,bank,bundle):
    x=design('learned',t,bank['learned'],bundle['learned'])
    ix=np.arange(len(x));ok=t['valid']
    out={}
    def change(name,j,z):
        new=x.copy()
        new[:,j]=z
        out[name]=new
    for kind in ('vote','base','stock','entropy','tv'):
        z=fit._design(substitute(t,bank[kind]),bundle['learned']['params']['stats'])
        mask=sorted(set(range(14))-set(COLS))
        np.testing.assert_array_equal(z[:,mask],x[:,mask])
        out['fixed_'+kind]=z
        new=design(kind,t,bank[kind],bundle[kind])
        np.testing.assert_array_equal(new[:,mask],x[:,mask])
        out['rescaled_'+kind]=new
    for name,j in (('remove',COLS),('remove_entropy',[11]),('remove_tv',[12])):
        change(name,j,0.)
    # Equal standardized radius for a label-free random direction in the cue plane.
    rng=np.random.default_rng(731951)
    delta=out['fixed_vote'][:,COLS]-x[:,COLS]
    angle=rng.uniform(0,2*np.pi,len(x))
    rand=np.column_stack((np.cos(angle),np.sin(angle)))*np.linalg.norm(delta,axis=1)[:,None]
    for sign,key in ((1,'rotate_plus'),(-1,'rotate_minus')):
        change(key,COLS,x[:,COLS]+sign*rand)
        np.testing.assert_allclose(np.linalg.norm(out[key]-x,axis=1),np.linalg.norm(delta,axis=1),atol=1e-12)
    # Within-group, within-support-size cycle. Same donors and included rows for the sham.
    size=np.floor(np.log2(np.rint(np.exp(t['x'][:,1])))).astype(int)
    bins=np.stack((t['host'],size),axis=1)
    perm=ix.copy()
    order=ix[ok]
    order=order[np.lexsort((rng.random(ok.sum()),size[ok],t['host'][ok]))]
    for idx in np.split(order,np.where(np.any(np.diff(bins[order],axis=0),axis=1))[0]+1):
        if len(idx)>1:perm[idx]=np.roll(idx,1)
    np.testing.assert_array_equal(bins,bins[perm])
    np.testing.assert_array_equal(np.sort(perm),ix)
    a=x[perm][:,COLS]-x[:,COLS]
    b=x[perm][:,OTHERS]-x[:,OTHERS]
    r,s=[np.linalg.norm(z,axis=1) for z in (a,b)]
    use=ok&(r>0)&(s>0)
    change('permute',COLS,x[:,COLS]+a*use[:,None])
    change('sham',OTHERS,x[:,OTHERS]+b*np.divide(r,s,out=np.zeros_like(r),where=use)[:,None])
    np.testing.assert_allclose(np.linalg.norm(out['permute']-x,axis=1),np.linalg.norm(out['sham']-x,axis=1),atol=1.e-12)
    return out,dict(eligible=int(ok.sum()),donors=int((perm!=ix).sum()),matched=int(use.sum()))

def predictions(t,bundle,cues):
    bank=inputs(t,cues)
    mods={}
    def add(arm,kind,x,head):
        out=fit._observation(t,x,arm,head)
        offset=fit._lines(t,arm)[0]
        gate=expit(np.where(t['valid'],offset,0)+head['strength']*np.clip(x@head['beta'],-fit.CAP,fit.CAP))
        out['gate']=np.where(t['valid'],gate,0.)
        mods[arm+'.'+kind]=out
    for kind in REGIMES:
        entry=bundle[kind]
        x=design(kind,t,bank[kind],entry)
        for arm,head in entry['params']['heads'].items():
            add(arm,kind,x,head)
    controls,coverage=swaps(t,bank,bundle)
    for name,x in controls.items():
        add('raw',name,x,bundle['learned']['params']['heads']['raw'])
    refs=fit.predict(t,bundle['learned']['params'])
    for arm in ('native','stock','combined'):
        mods['raw.'+arm+'_ref']=refs[arm]
    return mods,coverage

def group_scores(t,models,mask=None):
    valid,hit=t['valid'],t['hit']
    choose=np.ones(len(hit),bool) if mask is None else mask
    ids=t['host'][choose]
    def total(v):
        return np.bincount(ids,weights=v[choose]).tolist()
    counts={k:list(map(int,total(v))) for k,v in (('all',np.ones(len(hit))),('hit',hit),
        ('miss',~hit),('valid',valid))}
    assert min(counts['all'])>0
    all_scores={}
    for name,out in models.items():
        base=models[name.split('.')[0]+'.learned']
        p,m=out['prob'],out['mass']
        evt=np.where(hit,m,1.-m)
        assert np.isfinite(p).all() and np.min(p)>0 and np.min(evt)>0
        assert np.all(p<=evt+2.e-12) and np.all(evt<=1.+2.e-12)
        log=-np.log(p)
        parts=dict(token=log,hit=hit*log,miss=(~hit)*log,event=-np.log(evt),
                   conditional=-np.log(p/evt),brier=(m-hit)**2,mass=m,mass_shift=abs(m-base['mass']))
        if 'gate' in out:
            parts.update(gate=out['gate'],shift=abs(out['gate']-base['gate']))
        all_scores[name]={k:total(v) for k,v in parts.items()}
    a,b=all_scores['raw.rotate_plus'],all_scores['raw.rotate_minus']
    all_scores['raw.rotate']={k:((np.array(v)+np.array(b[k]))*.5).tolist() for k,v in a.items()}
    return dict(counts=counts,scores=all_scores)
