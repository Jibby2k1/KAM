from decomposition import *
from numpy.polynomial import Polynomial as P
factors=[];poly={};curves=[]
for arch in ['dot','radial']:
 for j,s in enumerate(['XSum','arXiv']):
  for arm in 'BFT':
   f=f'{arch}-48107-{arm}.npz.pt{j}'
   with np.load(f+'white.npz') as v,np.load(f+'raw.npz') as r:
    H=v['pooled'];G=r['pooled'];w=r['vec'];u=v['vec'];L=v['L']
   C=L@L.T
   np.testing.assert_allclose(H,L.T@G@L,atol=1e-10)
   np.testing.assert_allclose(L@u,C@w/np.sqrt(w@C@w),atol=1e-10)
   raw_in_white=np.linalg.solve(L,w)
   np.testing.assert_allclose(raw_in_white@H@raw_in_white,w@G@w,atol=1e-10)
   C=C*192/C.trace()
   d=C@w;unit=d/np.linalg.norm(d)
   turn=(unit@G@unit)/(w@G@w)
   length=d@d/(w@d)
   ref=G.trace()/np.sum(C*G.T)
   ratio=m[arch,s,'white',arm]['ratio']/m[arch,s,'raw',arm]['ratio']
   np.testing.assert_allclose(turn*length*ref,ratio)
   factors.append(dict(model=arch,source=s,arm=arm,angle=np.degrees(np.arccos(w@unit)),direction=turn,length_sq=length,reference=ref,ratio=ratio))
   v=d-w
   N=192*P([w@G@w,2*v@G@w,v@G@v])
   D=P([1.,w@v])*P([G.trace(),np.sum(G*C.T)-G.trace()])
   poly[arm]=(N,D)
   for t in np.linspace(0,1,101):
    curves.append(dict(model=arch,source=s,arm=arm,t=t,ratio=N(t)/D(t)))
   for metric,t in [('raw',0.),('white',1.)]:np.testing.assert_allclose(N(t)/D(t),m[arch,s,metric,arm]['ratio'])
  for a,b in [('T','B'),('T','F'),('F','B')]:
   n,d=poly[a];q,r=poly[b]
   roots=(n*r-d*q).roots()
   live=[x.real for x in roots if abs(x.imag)<1e-8 and 0<=x.real<=1]
   for t in live:np.testing.assert_allclose(n(t)/d(t),q(t)/r(t))
   print(arch,s,a,b,live)
  U,V=[next(k for k in factors if k['model']==arch and k['source']==s and k['arm']==a) for a in ['B','T']]
  print('B to T log change',[(k,round(np.log(V[k]/U[k]),3)) for k in ('direction','length_sq','reference','ratio')])
write('factors',factors);write('curves',curves)
