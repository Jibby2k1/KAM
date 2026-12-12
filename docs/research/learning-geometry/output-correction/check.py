import evaluate as e,study
from evaluate import *
t.set_num_threads(1);t.manual_seed(543)
e.dev=study.dev='cpu'
h=t.arange(2046)%256;H=F.one_hot(h,256).float();r=f32(meta['hist'])
z=t.randn(100,2046);y=t.randint(2046,(100,))
a=t.rand(100)*.2
s=stats(z,y,h,H,a,r,True,True)
for i in range(100):
 p=z[i].double().softmax(-1)
 mass=t.stack([p[h==j].sum() for j in range(256)])
 for j,(w,prior) in enumerate([(0,r),(1/41,r),(a[i].item(),r),(a[i].item(),r.roll(73))]):
  mix=(1-w)*mass+w*prior.double();q=p/mass[h]*mix[h]
  assert abs(s[i,j,0].item()+q[y[i]].log().item())<3e-6
  assert int(q.argmax()==y[i])==s[i,j,2]
  assert abs(s[i,j,3].item()-1/(1+(q>q[y[i]]).sum().item()))<1e-6
print('400 probability, rank, and mass checks passed')
