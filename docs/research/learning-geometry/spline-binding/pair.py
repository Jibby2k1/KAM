from test import *
a,b=t.meshgrid(t.arange(10,101),t.arange(10,101),indexing='ij')
x=a.flatten()[:,None]*t.tensor([[1.,1.,-1.,-1.]])/100
y=b.flatten()[:,None]*t.tensor([[1.,-1.,1.,-1.]])/100
grid=t.stack([x,y,t.ones_like(x)],-1).reshape(-1,3)
sign=(x*y).sign().flatten()
held,labels=fixture('binding',True)
base=t.tensor([[1.,1.,0.],[1.,-1.,0.]])
def apply(w,z,mode):
 if mode=='one':return logits(w,z,'bend')
 if mode=='identity':return (t.tensor([[1.,-1.]])@(base@z.T).abs()).expand(10,-1)
 h=w[:,5:].reshape(10,2,3)
 if mode=='fixed':h=h.detach()
 return w[:,:3]@z.T+(w[:,3:5,None]*(h@z.T).abs()).sum(1)
def train(mode,wide):
 z,l=fixture('binding',False)
 if wide:z[:,:2]=z[:,:2].sign()*(.1+.9*(z[:,:2].abs()-.5)/.32)
 n=9 if mode=='one' else 11
 w=t.stack([t.randn(n,generator=t.Generator().manual_seed(8120+i)) for i in range(10)])*.15
 if mode in ['fixed','complement']:w[:,5:]=base.flatten()
 w.requires_grad_()
 if mode!='identity':
  opt=t.optim.Adam([w],lr=.05)
  for j in range(300):
   opt.zero_grad()
   t.nn.functional.softplus(-l*apply(w,z,mode)).mean(1).sum().backward()
   opt.step()
 with t.no_grad():
  rows=[]
  for u,tgt in [(held,labels),(grid,sign)]:
   ok=(apply(w,u,mode)*tgt>0).reshape(10,-1,4).all(-1).double()
   rows.append(ok.mean(1))
   if u is grid:rows.append(ok[:,(a-b).abs().flatten()>=60].mean(1))
  if mode=='identity':assert all(t.all(v==1) for v in rows)
  if mode=='one' and not wide:np.testing.assert_array_equal(w.numpy(),np.load('weights.npz')['binding_bend'])
  for i in range(10):out.writerow([wide,mode,i,*[float(v[i]) for v in rows]])
  print(wide,mode,[(round(float(np.median(v.numpy())),4),int((v>=.95).sum())) for v in rows])
  return w.numpy()
with open('pairs.csv','w') as f:
 out=csv.writer(f);out.writerow('broad mode seed outer grid separated'.split())
 np.savez('pairs.npz',**{str(w)+k:train(k,w) for w in (False,True) for k in ['identity','fixed','complement','random','one']})
