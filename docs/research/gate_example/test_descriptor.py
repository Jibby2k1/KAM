"""A generated four-word task. No empirical data are read."""
import numpy as np
from scipy.special import xlogy
from test_fit import make
import descriptor as d

def synth(n,offset):
    t=make(n,offset)
    f,g=t['x'][:,1],t['x'][:,2]
    u=1/(1+np.exp(-2*f)); c=1/(1+np.exp(-2*g))
    h=1/(1+np.exp(-2*(f+g)))
    H=lambda p:-xlogy(p,p)-xlogy(1-p,1-p)
    w=t['a0']/t['s']
    stock=(1-w)*u+w*c
    base=(u+stock)*.5
    t['x']=np.column_stack((t['x'][:,0],np.full(n,np.log(2)),H(u),H(h),abs(h-u),H(t['x'][:,5])))
    cues=np.column_stack((H(c),abs(c-u),H(stock),abs(stock-u),H(base),abs(base-u),
                          np.maximum(c,1-c),c**2+(1-c)**2))
    return t,cues

def test():
    t,p=synth(3500,0)
    c,q=synth(1300,50)
    inputs,cal=d.inputs(t,p),d.inputs(c,q)
    bank={k:d.train_one(k,t,c,inputs[k],cal[k]) for k in d.REGIMES}
    a,z=synth(1450,0)
    models,coverage=d.predictions(a,bank,z)
    scores=d.group_scores(a,models)
    assert sum(scores['counts']['all'])==len(z)
    assert coverage['matched']==len(z)
    # Recompute raw forecasts directly, changing the learned outside representation.
    from scipy.special import expit, logit
    for kind in d.REGIMES:
        m=bank[kind]['params']
        pair=d.inputs(a,z)[kind]
        zeta=np.array(m['knots'][:6])
        X=np.column_stack([a['z'],np.maximum(a['z'][:,None]-zeta,0.),a['x'][:,:3],pair,a['x'][:,5]])
        cols=np.r_[0:7,13:19]
        std=(X-np.array(m['stats']['mean'])[cols])/np.array(m['stats']['scale'])[cols]
        raw=m['heads']['raw']
        eta=logit(a['a0'])+raw['strength']*np.clip(raw['beta'][0]+std@raw['beta'][1:],-8,8)
        prob=expit(-eta)*a['p']+expit(eta)*a['copy']
        np.testing.assert_allclose(models['raw.'+kind]['prob'],prob,atol=2e-13,rtol=0.)
    changed=dict(a,x=a['x'].copy())
    changed['x'][:,3:5]+=np.random.default_rng(231).normal(size=(len(z),2))
    other,_=d.predictions(changed,bank,z)
    for k in ['base','stock','vote','blank','peak','linear']:
        np.testing.assert_array_equal(other['raw.'+k]['prob'],models['raw.'+k]['prob'])
    assert not np.allclose(other['raw.learned']['prob'],models['raw.learned']['prob'])
    try:d.design('vote',a,z[:,:2],bank['learned'])
    except AssertionError: pass
    else: raise AssertionError("feature identity guard failed")
    for k,m in scores['scores'].items():
        np.testing.assert_allclose(m['token'],np.add(m['hit'],m['miss']),atol=1e-11)
        np.testing.assert_allclose(m['token'],np.add(m['event'],m['conditional']),atol=1e-11)
    print(len(models),'forecasts checked',coverage,'9 descriptor fits, 180 starts')

if __name__=='__main__':
    test()
