"""Post hoc audit of the paired bootstrap by exhaustive multiplicity counts."""
import numpy as np,csv,math,itertools
from replay import gate,name,read,Path
PANELS=("grants","meetings")
METRICS=("cal","logrank")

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
 gate()
 # Independent direct access and mean calculations, with no reliance on the main reshape.
 v=np.zeros((2,2,3,2,6,4))
 r=Path('receipts')
 for i in range(144):
  path=r/name(i)
  arch,seed,order,arm=path.stem.split('-')
  with read(path) as d:
   y=d['score2048'][:,[1,3]]
   v[:,:,'IEL'.index(arm),['dot','radial'].index(arch),int(seed)-49201,int(order)]=np.stack([
        y[:1024].mean(0),.5*(y[1024:1281].mean(0)+y[1281:].mean(0))])
 shifts=v[:,:,1:]-v[:,:,:1]
 diff=shifts[:,:,:,0]-shifts[:,:,:,1]
 x=diff[:,:,0]**2-diff[:,:,1]**2
 tests=list(csv.DictReader(open('tests.csv')))
 records=list(csv.DictReader(open('shifts.csv')))
 g=np.random.Generator(np.random.PCG64(49303))
 s=g.integers(6,size=(200000,6));o=g.integers(4,size=(200000,4))
 out=[]
 for h,panel in enumerate(PANELS):
  for k,metric in enumerate(METRICS):
   z=x[h,k]
   draws=z[s[:,:,None],o[:,None,:]].mean((1,2))
   t=next(t for t in tests if t['panel']==panel and t['metric']==metric)
   np.testing.assert_allclose([z.mean(),*np.quantile(draws,[.00625,.99375])],
       [float(t[q]) for q in ('estimate','lo','hi')],rtol=0,atol=1e-13)
   for a,arm in enumerate(['E','L']):
    row=next(b for b in records if b['panel']==panel and b['metric']==metric and b['arm']==arm and int(b['step'])==2048)
    d,r=shifts[h,k,a]
    np.testing.assert_allclose([np.sqrt(((d-r)**2).mean()),np.abs(d).mean(),np.abs(r).mean(),-2*(d*r).mean()],
         [float(row[q]) for q in ('gap_rms','dot_abs','radial_abs','cancellation')],rtol=0,atol=1e-12)
   q,sd,c=law(z)
   out.append(dict(panel=panel,metric=metric,lo=q[0],hi=q[1],sd=sd,
        sign_agreement=bool(np.all(np.sign(q)==np.sign([float(t['lo']),float(t['hi'])])))))
 with open('exact.csv','w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
 print('Verified all four contrasts, bootstrap endpoints, absolute changes, cancellation and RMS values.')
if __name__=='__main__':main()
