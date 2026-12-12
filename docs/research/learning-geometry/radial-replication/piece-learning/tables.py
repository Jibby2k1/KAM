from analyze import *
import csv
from pathlib import Path
sums=a['sums']
counts=a['counts']
rng=np.random.default_rng(31511)
s=rng.multinomial(9,np.ones(9)/9,size=40000)
w=rng.multinomial(64,np.ones(64)/64,size=40000)
with open('conditions.csv','w') as out,open('summary.md','w') as t,open('checkpoints.csv','w') as f,open('geometry.csv','w') as g:
 writer=csv.writer(out,lineterminator='\n')
 writer.writerow(['decoder','source','step','event','targets','table','reader','preference','mean_loss','native_loss'])
 cw=csv.writer(f,lineterminator='\n')
 cw.writerow(['decoder','source','step','CC','CD','DC','DD','table_Creader','table_Dreader','reader_Ctable','reader_Dtable','table_credit','reader_credit','interaction','damage'])
 gw=csv.writer(g,lineterminator='\n')
 gw.writerow(['decoder','step','C_gram','C_role','D_gram','D_role','between_gram','between_role'])
 print('| Decoder | Source | Table | Reader | Table minus reader [adjusted interval] | Negative starts | Hybrid cost |\n|---|---|---:|---:|---:|---:|---:|',file=t)
 for h,arm in enumerate(arms):
  for j,step in enumerate(steps):
   gw.writerow([arm,step,*a['geometry'][h,:,j].mean(0).flatten()])
  persistent=np.ones(len(steps),bool)
  for k,panel in enumerate(panels):
   means=np.array([z[h,:,:,k].mean((0,2)) for z in [cc,cd,dc,dd,cc-dc,cd-dd,cc-cd,dc-dd,embedding,reader,interaction,damage]]).T
   persistent&=(means[:,0]>0)&(means[:,3]<0)
   for j,step in enumerate(steps):
    cw.writerow([arm,panel,step,*means[j]])
    val=sums[h,:,j,k].mean(0).sum(-2)
    for event,label in enumerate(['off','offset','onset','on','all']):
     n=int(counts[k].sum() if event==4 else counts[k,:,event].sum())
     loss=(val.sum(-1) if event==4 else val[...,event])/n
     for e,r in [(0,0),(0,1),(1,0),(1,1)]:
      q=loss[e,r]
      pref=(q[:,1]-q[:,0]).mean()
      if event==4:np.testing.assert_allclose(pref,means[j,2*e+r],atol=1e-10)
      writer.writerow([arm,panel,step,label,n,'CD'[e],'CD'[r],pref,q.mean(),q[e,e] if e==r else ''])
   z=means[-1]
   d=(embedding-reader)[h,:,-1,k]
   draws=np.concatenate([(np.tensordot(i,d,axes=1)*b).sum(1)/576 for i,b in zip(np.split(s,40),np.split(w,40))])
   l,u=np.quantile(draws,[.025/4,1-.025/4])
   wins=int((d.mean(1)<0).sum())
   print(f'| {arm} | {panel} | {z[8]:+.5f} | {z[9]:+.5f} | {d.mean():+.5f} [{l:+.5f}, {u:+.5f}] | {wins}/9 | {z[11]:+.5f} |',file=t)
   print(arm,panel,'table directions',z[4:6],'reader directions',z[6:8],'interaction',z[10],'reader pass',u<0 and wins>=8 and min(z[6:8])>=0 and z[11]<=.05)
  print(arm,'first sustained opposite signs',next((step for j,step in enumerate(steps) if persistent[j:].all()),None))
