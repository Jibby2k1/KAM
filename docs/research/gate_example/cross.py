"""Exchange fitted copy shares and normalized memory laws on paired rows."""
import numpy as np
from scipy.special import expit, logit
import matched_gate as fit

FIELDS = ('token','event','conditional','hit','miss','hit_event','miss_event','hit_cond','miss_cond')

def close(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)

def evaluate(rows, params):
    """Return per-row scores."""
    r = fit._read(rows)
    x = fit._design(r, params['stats'])
    ok, hit = r['valid'], r['hit']
    ref = fit.predict(r, params)
    base = logit(np.where(ok, r['a0'], .5))
    def gate(name):
        head = params['heads'][name]
        return base + head['strength'] * np.clip(x @ head['beta'], -fit.CAP, fit.CAP)
    A, B = gate('convex'), gate('raw')
    out, path = {}, {}
    p, h, c = r['p'], r['h'], r['copy']
    for g, t in [('A', A), ('B', B), ('O', base), ('M', .5*(A+B))]:
        a, u = expit(t), expit(-t)
        mass = np.where(ok, r['b'] + (1-r['b'])*a, r['s'])
        event = np.where(ok, np.where(hit, mass, expit(-r['x'][:,0])*u), 1.)
        assert (event>0).all() and (event<=1+2e-12).all()
        path['share_'+g] = ok*a
        path['mass_'+g] = mass
        for j, d in [('h', h), ('c', c), ('m', .5*(h+c))]:
            if j=='m' and g not in ('A','B'):continue
            prob = np.where(ok, u*p + a*d, r['stock'])
            assert (prob>0).all() and (prob<=event+2e-12).all()
            arm = {'Ah':'convex','Bc':'raw','Oc':'stock'}.get(g+j)
            if arm:
                close(mass, ref[arm]['mass'], 2e-12)
                close(np.log(prob), np.log(ref[arm]['prob']))
            L, E, C = -np.log(prob), -np.log(event), -np.log(prob/event)
            close(L,E+C)
            out[g+j] = dict(token=L,event=E,conditional=C,hit=L*hit,miss=L*~hit,
                            hit_event=E*hit,miss_event=E*~hit,hit_cond=C*hit,miss_cond=C*~hit)
    path['share_change'] = path['share_B']-path['share_A']
    path['absolute_share_change'] = abs(path['share_change'])
    for g in ('A','B','O','M'):
        close(out[g+'h']['event'],out[g+'c']['event'])
        close(out[g+'h']['miss'],out[g+'c']['miss'])
    for name in out:close(out[name]['miss_cond'],out['Ah']['miss_cond'])
    for g in ('A','B'):
        delta = out[g+'h']['token']-out[g+'c']['token']
        path[g+'_slope_h'] = np.expm1(delta)
        path[g+'_slope_c'] = -np.expm1(-delta)
        path[g+'_jensen'] = .5*(out[g+'h']['token']+out[g+'c']['token'])-out[g+'m']['token']
        assert (path[g+'_jensen']>=-1e-11).all()
        assert (path[g+'_slope_h']>=delta-1e-11).all() and (path[g+'_slope_c']<=delta+1e-11).all()
    assert all(np.isfinite(v).all() for v in path.values())
    return out,path

def contrasts(losses):
    """All signs are log-score gains from switching convex toward raw."""
    L = {a:{k:np.asarray(v) for k,v in score.items()} for a,score in losses.items()}
    def diff(a,b):
        return {k:L[a][k]-L[b][k] for k in FIELDS}
    gains = {name:diff(a,b) for name,a,b in (
        ('total','Ah','Bc'),('gate_first','Ah','Bh'),('component_second','Bh','Bc'),
        ('component_first','Ah','Ac'),('gate_second','Ac','Bc'),('stock_component','Oh','Oc'),
        ('gate_h_to_mid','Ah','Mh'),('gate_c_to_mid','Ac','Mc'),
        ('gate_mid_to_h','Mh','Bh'),('gate_mid_to_c','Mc','Bc'),
        ('component_A_to_mid','Ah','Am'),('component_B_to_mid','Bh','Bm'),
        ('mid_over_raw_A','Ac','Am'),('mid_over_raw_B','Bc','Bm'))}
    for name in ('gate','component'):
        gains[name] = {k:.5*(gains[name+'_first'][k]+gains[name+'_second'][k]) for k in FIELDS}
    gains['interaction'] = {k:gains['gate_second'][k]-gains['gate_first'][k] for k in FIELDS}
    for k in FIELDS:
        close(gains['total'][k],gains['gate'][k]+gains['component'][k],1e-8)
        close(gains['interaction'][k],gains['component_second'][k]-gains['component_first'][k],1e-8)
    return gains

def grouped(rows, losses, stats, use):
    ids = np.asarray(rows['host'])
    assert ids.dtype.kind in 'iu' and ids.ndim==1
    hosts, ids = np.unique(ids[use],return_inverse=True)
    ids = ids.reshape(-1)
    n = len(hosts)
    def sums(values):
        return np.bincount(ids,weights=values[use],minlength=n)
    hit=rows['hit'].astype(bool)
    counts={k:sums(v).astype(int).tolist() for k,v in (
        ('all',np.ones_like(use)),('hit',hit),('miss',~hit),('valid',rows['valid']))}
    assert min(counts['all'])>0
    levels={arm:{k:sums(v).tolist() for k,v in d.items()} for arm,d in losses.items()}
    gains=contrasts(levels)
    return dict(hosts=hosts.tolist(),counts=counts,losses=levels,stats={k:sums(v).tolist() for k,v in stats.items()},
                gains={a:{k:v.tolist() for k,v in d.items()} for a,d in gains.items()})
