from run import *
t.set_num_threads(1)
for arch in ('dot','radial'):
 for j in (255,256):
  result={}
  for a in 'LHETO':
   m=make(192,arch,46101,'cpu')
   m.flag=t.nn.Parameter(t.zeros(192));probe=t.nn.Linear(192,1)
   w=t.randint(0,2046,(4,16));bit=t.rand(4,15)>.5
   track=[];diag=[]
   row=backward(m,probe,(w,bit,None,None),a,j,track,diag)
   r=diag[0]
   assert t.isfinite(r).all() and abs(float(r[3]-r[4]-r[7]))<1e-5
   if a=='O':assert max(abs(float(r[1])),abs(float(r[2])))<1e-5
   result[a]=digest([p.grad for p in m.parameters()])
  assert result['L']==result['T' if j==255 else 'E']
  assert result['H']==result['E' if j==255 else 'T']
  assert len(set(result.values()))==3
  print(arch,j,'passed')
