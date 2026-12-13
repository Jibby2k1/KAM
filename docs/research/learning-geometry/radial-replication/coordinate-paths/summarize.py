import numpy as np,csv,glob
labels=['skip','query','key','penalty','value']
rows=[];pairs=[]
for path in sorted(glob.glob('*.pt.npy')):
 arch,_,a=path.split('.')[0].split('-')
 for panel,g in zip(['XSum','arXiv'],np.load(path)):
  h=g.sum(0);f=h.sum()
  assert np.linalg.eigvalsh(h).min()>-1.e-8
  contrib=h.sum(0)/f
  np.testing.assert_allclose(contrib.sum(),1)
  r=dict(model=arch,arm=a,panel=panel,n=len(g),F=f/len(g),**dict(zip(labels,contrib)))
  r.update(attention=1-contrib[0],routing=contrib[1:4].sum(),no_norm=(f-2*h[3].sum()+h[3,3])/f,diagonal=np.trace(h)/f)
  rows.append(r)
  for i,name in enumerate(labels):
   for j,other in enumerate(labels):
    pairs.append(dict(model=arch,arm=a,panel=panel,row=name,column=other,relative=h[i,j]/f))
  print(arch,a,panel,np.round(contrib,4),round(r['routing'],4),round(r['no_norm'],4))
for name,table in [('shares',rows),('pairs',pairs)]:
 with open(name+'.csv','w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=table[0]);w.writeheader();w.writerows(table)
