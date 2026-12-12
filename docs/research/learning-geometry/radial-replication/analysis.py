from pathlib import Path
import numpy as np
def collect():
 a=[]
 for p in range(2):
  rows=[]
  for i in range(9):
   file,=Path('receipts').glob(f'slurm-*_{9*p+i}.out')
   log=file.read_text().splitlines()
   assert len(log)==8 and log[0].split()[2]==log[4].split()[2]
   with np.load(f'receipts/pair{p}_{18001+i}.npz') as z:
    rows.append([[z[m+n] for n in ('128','256','512','other','edit1','edit2','edit3')] for m in ['dot','radial']])
  a.append(rows)
 a=np.array(a)
 assert np.isfinite(a).all() and a.shape==(2,9,2,7,4096)
 np.savez_compressed('blocks.npz',loss=a.reshape(2,9,2,7,64,64).mean(-1))
def report(x):
 rng=np.random.default_rng(981024)
 print('NLL',x.mean((1,4)))
 print('PPL',np.exp(x.mean((1,4))))
 diff=x[:,:,0]-x[:,:,1]
 print('savings at checkpoints and transfer',diff[:,:,:4].mean((1,3)))
 print('positive starts',(diff[:,:,:4].mean(-1)>0).sum(1))
 for j in range(2):
  v=diff[j,:,2,:]
  b=rng.integers(64,size=(20000,64))
  s=rng.integers(9,size=(20000,9))
  lb=np.quantile(v.mean(0)[b].mean(1),.0125)
  ls=np.quantile(v.mean(1)[s].mean(1),.0125)
  print(j,'mean, lower article, lower seed',v.mean(),lb,ls,'pass',min(lb,ls)>0 and v.mean()>=.001 and sum(v.mean(1)>0)>=8)
  print('seeds',v.mean(1))
 edit=x[:,:,:,4:]-x[:,:,:,2:3]
 print('edit costs',edit.mean((1,4)),'positive',(edit.mean(-1)>0).sum(1))
 print('edit interaction', (edit[:,:,:,2]-edit[:,:,:,0]-edit[:,:,:,1]).mean((1,3)))
if __name__=='__main__':
 if Path('receipts').exists():collect()
 report(np.load('blocks.npz')['loss'])
