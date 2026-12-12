"""Fit, select and apply residuals with the stock log odds as offset."""
import numpy as np
from solver import fit, sigmoid, nll, STRENGTHS
SEEDS=(1101,1102,1103)
SHAMS=tuple(f'shuffle{i}' for i in range(4))
CONTROL=('combined','intercept','affine','spline8','spline14',*SHAMS)
PRIMARY='geometry'
ARMS=(*CONTROL,PRIMARY,'odds_only','without_odds')
FEATURES=('native_odds','log_width','native_entropy','learned_entropy','conditional_tv','outside_entropy')
ROLES=('diagnostic','apnic','datacite')

KNOTS=(-3.,-1.5,-.5,.5,1.5,3.,-5.,-2.25,-1.,1.,2.25,5.)

def shuffle(x,z,host,seed):
    # A different host in the same mass bin supplies the entire feature block.
    bins=np.minimum((sigmoid(z)*20).astype(int),19)
    rng=np.random.default_rng(seed)
    donor=np.arange(len(z))
    for b in range(20):
        draws=rng.permutation(np.flatnonzero(bins==b))
        if not len(draws):
            continue
        order=draws[np.argsort(host[draws],kind='stable')]
        maximum=np.unique(host[draws],return_counts=True)[1].max()
        if 2*maximum<=len(order):
            donor[order]=np.roll(order,maximum)
    active=donor!=np.arange(len(z))
    assert np.array_equal(np.sort(donor),np.arange(len(z)))
    assert np.array_equal(bins[donor],bins) and np.all(host[donor[active]]!=host[active])
    assert active.mean()>=.98
    return x[donor],int(active.sum())

def raw(z,x):
    return np.column_stack((z,np.maximum(z[:,None]-KNOTS,0.),x))

def standard(z,x,stats):
    r=(raw(z,x)-stats['mean'])/stats['scale']
    return np.column_stack((np.ones(len(r)),r))

def columns(d,arm):
    if arm=='intercept':return d[:,:1]
    if arm=='affine':return d[:,:2]
    if arm=='spline8':return d[:,:8]
    if arm=='spline14':return d[:,:14]
    if arm=='odds_only':return np.column_stack((d[:,:8],d[:,14]))
    if arm=='without_odds':return np.column_stack((d[:,:8],d[:,15:]))
    assert arm=='geometry' or arm in SHAMS
    return np.column_stack((d[:,:8],d[:,14:]))

def train(fit_rows,cal_rows):
    z,x,y,host=fit_rows
    zc,xc,yc,_=cal_rows
    assert x.shape==(len(z),len(FEATURES))
    base=raw(z,x)
    stats={'mean':base.mean(0).tolist(),'scale':base.std(0).clip(min=1e-6).tolist()}
    design=standard(z,x,stats)
    cal=standard(zc,xc,stats)
    heads={}
    for arm in ARMS:
        if arm=='combined':continue
        d=columns(design,arm)
        assigned=0
        if arm in SHAMS:
            shuf,assigned=shuffle(x,z,host,18091+SHAMS.index(arm))
            d=columns(standard(z,shuf,stats),arm)
        beta=fit(z,d,y)
        change=np.clip(columns(cal,arm)@beta,-8.,8.)
        risks=[float(nll(zc+a*change,yc).mean()) for a in STRENGTHS]
        multiplier=STRENGTHS[int(np.argmin(risks))]
        heads[arm]=dict(beta=beta.tolist(),strength=multiplier,assigned=assigned,
            calibration_risks=risks,dimensions=len(beta))
    return dict(stats=stats,heads=heads,knots=KNOTS,features=FEATURES,
                fit_eligible=len(z),cal_eligible=len(zc),grid=STRENGTHS)

def predict(z,x,params):
    # No batch normalization, partition-dependent donor or unobserved word enters.
    d=standard(z,x,params['stats'])
    result={'combined':z}
    for arm,value in params['heads'].items():
        delta=np.clip(columns(d,arm)@value['beta'],-8.,8.)
        result[arm]=z+value['strength']*delta
    assert set(result)==set(ARMS)
    return result
