from count_ref import *
from scipy.optimize import brentq
result={}
for k in 'WF':
 size=np.load(path(k,'joss'))['size'][:,1].sum()
 for q in ['dot','radial']:
  rows=[]
  for i in range(8711,8714):
   label=k+str(i)
   src=np.load('receipts/res'+label+'.npz')
   aux=np.load('receipts/scalar'+label+'.npz')
   actual=src[q+'learnjoss'][:,0].sum()
   row={}
   for arm in ['raw','fixed','learn']:
    key=q+arm
    p,v,g=aux[key].T
    d=np.exp(-p)*v-1
    def slope(m):return (d/(1+m*d)).sum()
    assert min(d)==-1 and slope(.999999999)<0
    best=brentq(slope,0,.999999999,xtol=1e-14) if slope(0)>0 else 0.
    gap=max(-best*slope(best),(1-best)*slope(best))
    assert gap<1e-6
    cost=src[key+'joss'][:,1].sum()-np.log1p(best*d).sum()
    predicted=np.log1p(d/(1+np.exp(-g))).sum()
    np.testing.assert_allclose(predicted,src[key+'joss'][:,2].sum(),atol=1e-8,rtol=0)
    row[arm]=[best,(cost-actual)/size/np.log(2),gap]
   rows.append(row)
  result[k+q]=rows
  print(k+q,[(arm,np.round(np.array([r[arm] for r in rows])[:,:2].mean(0),6).tolist()) for arm in row])
Path('oracle.json').write_text(json.dumps(result,indent=2))
