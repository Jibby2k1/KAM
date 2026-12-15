import torch as t,csv,numpy as np
t.set_num_threads(1);t.set_default_dtype(t.float64)
def fixture(name,held):
 n=128 if held else 64
 g=t.Generator().manual_seed(371+held)
 a,b=t.rand(2,n,1,generator=g)*(.17 if held else .32)+(.83 if held else .5)
 sign=t.tensor([[1.,1.,-1.,-1.]])
 side=t.tensor([[1.,-1.,1.,-1.]])
 if name=='outer':x,y,label=sign*a*(.55+.45*side),b*sign,side
 else:x,y,label=sign*a,b*side,sign*side
 stack=t.stack([x,y,t.ones_like(x)],-1).reshape(-1,3)
 return stack,label.expand_as(x).flatten()
def logits(w,z,mode,it=301,edit=''):
 x,y=z[:,:2].T
 def lin(u):return u@z.T
 a=lin(w[:,:3])
 if mode=='affine':return a
 add=a+w[:,3:5]@z[:,:2].abs().T
 if mode=='additive':return add
 if mode=='bend':return a+w[:,5:6]*lin(w[:,6:9]).abs()
 p=w[:,5:6]*(x*y)
 if mode=='product':return a+p
 if mode=='joint':return add+p
 if mode=='staged':return add if it<150 else add.detach()+p
 v=lin(w[:,3:6])
 g=lin(w[:,6:9]).sigmoid()
 if mode=='half':return .5*(a+v)
 if edit=='hard':g=(g>.5).double()
 if edit=='rotate':
  ix=t.randperm(len(x),generator=t.Generator().manual_seed(8492))
  g=g[:,ix].roll(1,1)[:,ix.argsort()]
 if edit=='gate':return g
 return .5*(a+v)+(g-.5)*(a-v)
def run(task,mode):
 z,l=fixture(task,False);u,y=fixture(task,True)
 w=t.stack([t.randn(9,generator=t.Generator().manual_seed(8120+i)) for i in range(10)])*.15
 if mode=='staged':w[:,5]=0
 if mode in ['symmetric','equalExperts']:w[:,3:6]=w[:,:3]
 if mode=='symmetric':w[:,6:]=0
 w.requires_grad_()
 opt=t.optim.Adam([w],lr=.05)
 for j in range(300):
  opt.zero_grad()
  r=logits(w,z,mode,j)
  t.nn.functional.softplus(-l*r).mean(1).sum().backward()
  opt.step()
 if mode=='symmetric':assert t.equal(w[:,0:3],w[:,3:6])
 for edit in (['','hard','rotate'] if mode=='experts' else ['']):
  r=logits(w.detach(),u,mode,edit=edit)
  hit=(r*y>0)
  strict=hit.reshape(10,-1,4).all(-1).double().mean(1)
  acc=hit.double().mean(1)
  loss=t.nn.functional.softplus(-y*r).mean(1)
  if task=='binding' and mode in ['affine','additive','half','symmetric']:assert strict.max()==0
  for i in range(10):detail.writerow([task,mode,edit or 'native',i,float(loss[i]),float(acc[i]),float(strict[i])])
  summary.writerow([task,mode,edit or 'native',*[float(np.median(a.numpy())) for a in [loss,acc,strict]],int((strict>=.95).sum())])
  if not edit:state[task+'_'+mode]=w.detach().numpy()
if __name__=='__main__':
 state={}
 with open('seeds.csv','w') as p,open('summary.csv','w') as q:
  detail=csv.writer(p);summary=csv.writer(q)
  detail.writerow('task mode edit start loss accuracy strict'.split())
  summary.writerow('task mode edit loss accuracy strict successful'.split())
  for task in ['outer','binding']:
   for mode in 'affine additive bend product joint staged half symmetric equalExperts experts'.split():run(task,mode)
 np.savez('weights.npz',**state)
