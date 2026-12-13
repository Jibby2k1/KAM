"""Post hoc audit of the paired bootstrap by exhaustive multiplicity counts."""
import numpy as np,csv,math,itertools
from stats import PANELS,METRICS,save

def enumerate_weights(n):
    counts=np.array([np.bincount(x,minlength=n) for x in itertools.combinations_with_replacement(range(n),n)])
    ways=np.array([math.factorial(n)//math.prod(math.factorial(int(x)) for x in row) for row in counts])
    assert ways.sum()==n**n
    return counts,ways

def law(x):
    s,a=enumerate_weights(6)
    o,b=enumerate_weights(4)
    w=np.outer(a,b).ravel()
    y=(s@x@o.T).ravel()/24
    assert len(y)==16170 and sum(w)==11943936
    mu=np.average(y,weights=w)
    np.testing.assert_allclose(mu,x.mean(),atol=1e-14)
    sd=np.sqrt(np.average((y-mu)**2,weights=w))
    # Crossed resampling weights the interaction by both sample counts.
    u=x.mean(1)-mu
    v=x.mean(0)-mu
    z=x-u[:,None]-v[None,:]-mu
    components=np.array([(u*u).mean()/6,(v*v).mean()/4,(z*z).mean()/24])
    np.testing.assert_allclose(components.sum(),sd**2,rtol=1e-12,atol=1e-24)
    ix=y.argsort()
    q=y[ix][np.searchsorted(w[ix].cumsum(),sum(w)*np.array([.025/4,1-.025/4]))]
    return q,sd,components
def main():
    rows=[r for r in csv.DictReader(open('cells.csv')) if int(r['step'])==2048]
    tests=list(csv.DictReader(open('tests.csv')))
    assert len(rows)==96
    out=[]
    for panel,metric in itertools.product(PANELS,METRICS):
        x=np.zeros((6,4))
        for r in rows:
            if r['panel']==panel:
                x[int(r['seed'])-49201,int(r['order'])]+=float(r[metric])*(1 if r['arch']=='dot' else -1)
        q,sd,c=law(x)
        t=next(t for t in tests if t['panel']==panel and t['metric']==metric)
        assert abs(x.mean()-float(t['estimate']))<1e-12
        out.append(dict(panel=panel,metric=metric,lo=q[0],hi=q[1],sd=sd,
                        seed_variance=c[0],order_variance=c[1],interaction_variance=c[2],
                        sign_agreement=bool(np.all(np.sign(q)==np.sign([float(t['lo']),float(t['hi'])])))))
    save('exact',out)
if __name__=='__main__':main()
