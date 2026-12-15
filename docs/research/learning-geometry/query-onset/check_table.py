import csv,numpy as np
def rows(name):return list(csv.DictReader(open(name+'.csv')))
def get(d,c):return np.array([float(d[k]) for k in c.split()])
g=rows('gates');m=rows('means');dr=rows('drift')
assert len(g)==176 and len(m)==224 and len(dr)==24
for r in m:np.testing.assert_allclose(np.exp(float(r['NLL'])),float(r['PPL']),atol=1e-11)
for p in ['wire','bill','abstract','kube']:
 for a in 'OP':
  d={r['method']:float(r['NLL']) for r in m if r['panel']==p and r['arm']==a}
  z={r['test']:r for r in g if r['panel']==p and r['arm']==a}
  for k in z:
   if '-' in k:
    l,b=k.split('-')
    np.testing.assert_allclose((d[l]-d[b])*1000,float(z[k]['delta_mnat']),atol=1e-9)
  for s in ['1','8','32','128','512']:
   full,no,aff,res=[d[v+s] for v in ['native','remove','A','R']]
   t,b,c=[float(z[k+s]['delta_mnat']) for k in ['total','affine','residual']]
   np.testing.assert_allclose([t,b+c,b-c],np.array([no-full,no-full,res-aff])*1000,atol=1e-9)
  for r in z.values():
   lo,hi,num,sign=get(r,'low high positive sign')
   assert not sign or sign==1 and lo>0 and num>=13 or sign==-1 and hi<0 and num<=3
  print(p,a,' '.join(k+' %.3f'%float(z[k]['delta_mnat'])+{'0':'','1':'+','-1':'-'}[z[k]['sign']] for k in list(z)[:7]+list(z)[-3:]))
for t in [1,8,32,128,512]:
 print(t,' '.join(k+' '+''.join({'0':'.','1':'+','-1':'-'}[r['sign']] for r in g if r['test']==k+str(t)) for k in ['total','affine','residual']))
 print(np.mean([get(r,'probe_energy probe_moment probe_saving') for r in dr if int(r['step'])==t],axis=0))
