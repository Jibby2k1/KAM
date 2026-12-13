"""Exploratory chord interpolation. No fitting to half-step observations."""
import csv, hashlib, itertools, sys
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Do not disable checks')
root = Path(__file__).resolve().parent
src = root.parents[1] / 'reciprocal-edits'
print(sys.version, np.__version__)
def read(file, expected):
    path = src / (file + '.csv')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == expected
    print(digest, path.name)
    with path.open() as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (root / (name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def check(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)

def gross(x):
    return abs(x).sum(axis=1).mean()
def cancel(x):
    assert gross(x)>1e-10
    return 1-abs(x.sum(axis=1)).mean()/gross(x)
def opposition(x):
    return ((x.min(axis=1)<-1e-10)&(x.max(axis=1)>1e-10)).mean()

cells = read('cells','e7ed20b296b5edcf03a98677cf0ae0baa16e5f1863655e3997a81761c27529f3')
summ = read('summary','3e86589e81e21eee90dd61b805fd1bcf1b38cfe87dd2ad18a5f79237c845cf71')
settings = read('settings','7cc002ddaa19ea3ccddf2e1385cdc50f2e69562dba2a650af6432f2d2bdd0c61')
grid = list(itertools.product(['192','384'],['dot','radial']))
fits = list(itertools.product(grid,range(6),range(4)))
data = {}
for r in cells:
    assert int(r['seed']) == 50111+int(r['start'])
    data[r['map'],float(r['step']),((r['width'],r['arch']),int(r['start']),int(r['order']))] = r
assert len(cells)==len(data)==576 and len(summ)==24 and len(settings)==132
for r in summ:
    g = r['width'],r['arch']
    rows = [data[r['map'],float(r['step']),f] for f in fits if f[0]==g]
    for key in list(r)[4:]:
        check(np.mean([float(rr[key]) for rr in rows]),float(r[key]))
lookup = {(r["width"],r["arch"],r["map"],r["step"],r["metric"]):float(r["estimate"]) for r in settings}
assert len(lookup) == 132
for (w,a,m,t,k),v in lookup.items():
    if m == 'difference':
        check(v,lookup[w,a,'aligned',t,k]-lookup[w,a,'conjugate',t,k])
base = None
out, terms, detail = [], [], []
for m in ['aligned','conjugate']:
    def arr(t,key):
        a = np.array([[float(data[m,t,f][h+'_'+key]) for h in ['cc','cs']] for f in fits])
        assert np.isfinite(a).all()
        return a
    if base is None:
        base = arr(1,'base')
    slope = -arr(1,'derivative')
    for t in [1,-1,.5]:
        check(base,arr(t,'base'))
        check(slope,-arr(t,'derivative'))
        check(t*slope,arr(t,'linear'))
        check(base-arr(t,'loss'),arr(t,'gain'))
    plus, minus = arr(1,'gain'),arr(-1,'gain')
    even = (plus+minus)/2
    odd = (plus-minus)/2-slope
    check(plus,slope+odd+even)
    check(minus,-slope-odd+even)
    linear, quad = slope/2,slope/2+even/4
    half = arr(.5,'gain')
    for i,((w,a),s,o) in enumerate(fits):
        row = dict(map=m,width=w,arch=a,seed=s+50111,order=o)
        for name,x in dict(slope=slope,odd=odd,even=even,plus=plus,minus=minus,
                           linear_half=linear,quad_half=quad,observed_half=half).items():
            row.update({h+'_'+name:x[i,j] for j,h in enumerate(['cc','cs'])})
        detail.append(row)
    for g in [('all','all')]+grid:
        ix = np.array([f[0]==g or g[0]=='all' for f in fits])
        s,o,e,p,h,l,q = (x[ix] for x in [slope,odd,even,plus,half,linear,quad])
        for r in settings:
            if (r['width'],r['arch'])!=g or r['map']!=m: continue
            t = r['step']
            x = {'slope':s,'1':p,'-1':minus[ix],'0.5':h}[t]
            test = dict(cancellation=cancel(x),opposition=opposition(x))
            if t!='slope': test['fidelity']=1-gross(x-float(t)*s)/gross(x)
            check(test[r['metric']],float(r['estimate']))
        key = dict(map=m,width=g[0],arch=g[1],n=len(s))
        cs,co,ce,cp = map(cancel,[s,s+o,s+e,p])
        do = (co-cs+cp-ce)/2
        de = (ce-cs+cp-co)/2
        check(do+de,cp-cs)
        row = dict(**key, C_s=cs,C_so=co,C_se=ce,C_full=cp,odd_delta=do,even_delta=de,
                   mean_joint_half=h.sum(1).mean(),mean_joint_full=p.sum(1).mean(),
                   half_higher=int((h.sum(1)>p.sum(1)).sum()),C_half=cancel(h),half_opp=opposition(h),half_gross=gross(h),
                   even_negative=int((e<0).sum()),quad_better_pairs=int((abs(h-l).sum(1)>abs(h-q).sum(1)).sum()),
                   quad_better_recipients=int((abs(h-l)>abs(h-q)).sum()),mae_reduction=1-gross(h-q)/gross(h-l))
        for name,x in [('linear',l),('quad',q)]:
            err = x-h
            for stat,val in dict(mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),bias=err.mean(),
                                 fidelity=1-gross(err)/gross(h),joint_mae=abs(err.sum(1)).mean(),
                                 cancellation=cancel(x),opposition=opposition(x)).items():
                row[name+'_'+stat] = val
        out.append(row)
        assert (p!=0).all() and (p.sum(1)!=0).all()
        for name,x in [('slope',s),('odd',o),('even',e),('full',p)]:
            ga = (np.sign(p)*x).sum(1).mean()
            ja = (np.sign(p.sum(1))*x.sum(1)).mean()
            terms.append(dict(**key,term=name,cc=x[:,0].mean(),cs=x[:,1].mean(),joint=x.sum(1).mean(),
                              gross=gross(x),abs_joint=abs(x.sum(1)).mean(),gross_contribution=ga,
                              abs_joint_contribution=ja,cancellation_contribution=(ga-ja)/gross(p)))
        for field in ['gross_contribution','abs_joint_contribution','joint','cancellation_contribution']:
            check(sum(r[field] for r in terms[-4:-1]),terms[-1][field])
        check(terms[-1]['cancellation_contribution'],cp)
        if g[0]=='all': print(row)
write('summary',out)
write('terms',terms)
write('fits',detail)
print('PASS grid, slopes, origins, measured gains, source means and settings, endpoint and cancellation identities')
