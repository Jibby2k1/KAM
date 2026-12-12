import numpy as np, csv, pathlib
from pathlib import Path
arms=['F','A','M0','M1']
def read():
 def get(cell,s):
  with np.load('receipts/pair%d_%d.npz'%(cell,s)) as z:
   return np.array([[[z[f's{a}{i}{p}'] for i in (2,3)] for a in arms] for p in (0,1)])
 data=np.array([[get(c,s) for s in range(31501,31510)] for c in [0,2]])/1200
 assert data.shape==(2,9,2,4,2,2,2,64,2) and np.isfinite(data).all()
 return data
def stats(data):
 # decoder, seed, panel, training restriction, train rule, history, current, block, metric
 loss=data[...,0]
 delta=loss[...,1,:]-loss[...,0,:]
 pref=delta.mean(axis=-2)
 gap=pref[...,0,:]-pref[...,1,:]
 half=gap[:,:,:,2:].mean(axis=3)
 contrasts=np.stack([gap[:,:,:,j]-half for j in (1,0)],2)
 return gap,pref,contrasts
def interval(d):
 rng=np.random.default_rng(918221)
 chunks=[]
 for _ in range(100):
  s=rng.multinomial(9,np.full(9,1/9),1000)/9
  b=rng.multinomial(64,np.full(64,1/64),1000)/64
  chunks.append(np.einsum('ns,dsipb,nb->ndip',s,d,b,optimize=True))
 return np.quantile(np.concatenate(chunks),[.025/8,1-.025/8],axis=0)
def save(data):
 gap,pref,d=stats(data)
 ci=interval(d)
 records=[]
 for k,model in enumerate(['dot','radial']):
  for j,panel in enumerate(['XSum','arXiv']):
   for i,arm in enumerate(arms):
    x=data[k,:,j,i].mean((0,4))
    c,h=x[0,0,0],x[1,1,1]
    records.append([model,panel,arm,*pref[k,:,j,i].mean((0,2)),gap[k,:,j,i].mean(),c[0],h[0],h[0]-c[0],np.exp(c[0]),np.exp(h[0]),c[1],h[1]])
 with open('scores.csv','w') as f:
  w=csv.writer(f);w.writerow('model panel arm preference_C preference_D gap C_NLL D_NLL D_minus_C C_PPL D_PPL C_accuracy D_accuracy'.split());w.writerows(records)
 with open('intervals.csv','w') as f:
  w=csv.writer(f);w.writerow('model panel contrast mean lo hi favorable'.split())
  for k,model in enumerate(['dot','radial']):
   for j,panel in enumerate(['XSum','arXiv']):
    for i,name in enumerate(['A-M','F-M']):
     v=d[k,:,i,j].mean(-1)
     w.writerow([model,panel,name,v.mean(),*ci[:,k,i,j],int((v>0).sum())])
if __name__=='__main__':save(read())
