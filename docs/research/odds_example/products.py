"""Compare additive logits with a signed odds feature and matched shams."""
import numpy as np
from solver import fit,sigmoid,nll,STRENGTHS,RIDGE
SEEDS=(1101,1102,1103)
FEATURES=('native_odds','log_width','native_entropy','learned_entropy','conditional_tv','outside_entropy')
ROLES=('diagnostic','apnic','datacite')
DIRECT=('combined','additive','sham','spline14','product_flip')
INCREMENT=('combined','additive','both_sham','spline15','both_flip')
MODELS=('intercept','affine','spline8','spline14','spline15','additive','product','smooth','sham','both','both_sham')
CLIPPED=('additive','product','both','spline14')
ARMS=('combined',*MODELS,'product_flip','both_flip',*(k+'_clip' for k in CLIPPED))

KNOTS=(-3.,-1.5,-.5,.5,1.5,3.,-5.,-2.25,-1.,1.,2.25,5.,0.)

def raw(z,x,r,center):
    diff=x[:,0]-z
    return np.column_stack((z,np.maximum(z[:,None]-KNOTS,0.),x,
                            np.sign(z)*diff,np.tanh(z)*diff,(r-center)*diff))

def standard(z,x,r,stats):
    data=raw(z,x,r,stats['hash_mean'])
    normalized=(data-stats['mean'])/stats['scale']
    d=np.column_stack((np.ones(len(z)),normalized))
    # Inference reversal holds the original standardization fixed.
    flipped=(-data[:,20]-stats['mean'][20])/stats['scale'][20]
    return d,flipped

def columns(arm):
    dims={'intercept':1,'affine':2,'spline8':8,'spline14':14,'spline15':15}
    if arm in dims:return list(range(dims[arm]))
    move={'additive':15,'both':15,'both_sham':15,'product':21,'smooth':22,'sham':23}[arm]
    extra={'both':[21],'both_sham':[23]}.get(arm,[])
    return [*range(8),move,*range(16,21),*extra]

def select(z,change,y):
    scores=[float(nll(z+a*change,y).mean()) for a in STRENGTHS]
    return dict(strength=STRENGTHS[int(np.argmin(scores))],calibration_risks=scores)

def clip_trace(x):
    return dict(count=int((np.abs(x)>8).sum()),maximum=float(np.max(np.abs(x))))

def train(fit_rows,cal_rows):
    z,x,y,r=fit_rows
    zc,xc,yc,rc=cal_rows
    assert x.shape==(len(z),len(FEATURES)) and set(np.unique(r))=={-1.,1.}
    center=float(r.mean())
    base=raw(z,x,r,center)
    stats=dict(mean=base.mean(0).tolist(),scale=base.std(0).clip(min=1e-6).tolist(),hash_mean=center)
    design,_=standard(z,x,r,stats)
    cal,_=standard(zc,xc,rc,stats)
    heads={}
    for arm in MODELS:
        idx=columns(arm)
        d=design[:,idx]
        h=cal[:,idx]
        beta=fit(z,d,y)
        null=fit(z,d,sigmoid(z))
        grad=d.T@(sigmoid(z+d@beta)-y)/len(y)+RIDGE*beta
        null_error=float(np.max(np.abs(null)))
        grad_error=float(np.max(np.abs(grad)))
        assert null_error<1e-9 and grad_error<1.01e-10
        change=h@beta
        scale=np.array([1.,*stats['scale']])[idx]
        mu=np.array([0.,*stats['mean']])[idx]
        unscaled=beta/scale
        unscaled[0]-=mu@unscaled
        head=dict(beta=beta.tolist(),raw=unscaled.tolist(),null=null_error,gradient=grad_error,
                  dimensions=len(idx),indices=idx,fit_clip=clip_trace(d@beta),
                  calibration_clip=clip_trace(change),**select(zc,change,yc))
        if arm in CLIPPED:
            head['clipped']=select(zc,np.clip(change,-8.,8.),yc)
        if arm=='product':
            flip=np.ones(len(idx))
            flip[idx.index(21)]=-1.
            opposite=fit(z,d*flip,y)
            error=max(float(np.max(np.abs((X*flip)@opposite-X@beta))) for X in (d,h))
            assert error<1e-8
            head['refit']=dict(beta=opposite.tolist(),maximum_error=error)
        heads[arm]=head
    return dict(stats=stats,heads=heads,knots=KNOTS,features=FEATURES,
                fit_eligible=len(z),cal_eligible=len(zc),grid=STRENGTHS)

def predict(z,x,r,params):
    d,flipped=standard(z,x,r,params['stats'])
    result={'combined':z}
    shifts={}
    for arm in MODELS:
        value=params['heads'][arm]
        beta=value['beta']
        idx=columns(arm)
        delta=d[:,idx]@beta
        result[arm]=z+value['strength']*delta
        shifts[arm]=delta
        if arm in CLIPPED:
            result[arm+'_clip']=z+value['clipped']['strength']*np.clip(delta,-8.,8.)
        if arm in ('product','both'):
            reverse=delta+(flipped-d[:,21])*beta[idx.index(21)]
            result[arm+'_flip']=z+value['strength']*reverse
        if arm=='product':
            flipped_refit=d[:,idx].copy()
            flipped_refit[:,idx.index(21)]*=-1.
            check=flipped_refit@value['refit']['beta']
            refit_error=np.abs(check-delta)
            assert np.max(refit_error)<1e-8
    assert set(result)==set(ARMS)
    return result,shifts,refit_error
