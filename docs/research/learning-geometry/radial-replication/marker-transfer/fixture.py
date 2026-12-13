from run import *
t.set_num_threads(1)
for arch in ('dot','radial'):
 for j in (255,256):
  res={}
  for a in 'BLSTUM':
   m=make(192,arch,46101,'cpu')
   if a not in 'BU':m.flag=t.nn.Parameter(t.zeros(192))
   probe=t.nn.Linear(192,1)
   w=t.randint(0,2046,(64,11));bit=t.rand(64,10)>.5
   data=(w,bit,bit.roll(1,0),bit)
   scored=evaluate_arm(m,probe,data,a)
   step=backward(m,probe,data,a,j)
   res[a]=(scored[:,:4],step,digest([p.grad for p in m.parameters() if p is not getattr(m,'flag',None)]))
  for a,b in [('B','L'),('B','S'),('B','T'),('U','M')]:
   for k in (0,1):t.testing.assert_close(res[a][k],res[b][k],rtol=0,atol=0)
   assert (res[a][2]==res[b][2])==(b!='T' or j<256)
  assert res['U'][2]!=res['B'][2]
  print(arch,j,'exact')
