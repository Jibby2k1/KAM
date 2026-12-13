import numpy as np,hashlib,csv
from pathlib import Path
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def save(p,rows):
 with open(p+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 arrays={k:[] for k in 'DRP'}
 for s in range(46101,46110):
  for arch in ['dot','radial']:
   p=Path('receipts')/f'{arch}-{s}-I.npz'
   with read(p) as d,read(Path('../xpiecerank-v1/receipts')/f'{arch}-{s}-C.npz') as old:
    for k in old.files:
     if k.startswith('score'):
      np.testing.assert_allclose(d[k][:1280,:9].reshape(5,8,32,9).mean(2),old[k],rtol=0,atol=1e-11)
     else:np.testing.assert_array_equal(d[k],old[k])
    z=d['effects']
    assert np.isfinite(z).all() and (z[...,0:2]>0).all() and (z[:,:,5,:,:,3]==0).all()
    if arch=='radial':
     with read(Path('../xpieceturnfisher-v1')/p) as ref:
      for key in ref.files:
       if key!='effects':np.testing.assert_array_equal(ref[key],d[key])
      np.testing.assert_allclose(z[:,1,:5,0,1,:3],ref['effects'][:,:5],atol=1e-15,rtol=1e-10)
     arrays['P'].append(z[:,1])
    arrays['D' if arch=='dot' else 'R'].append(z[:,0])
 data={k:np.stack(v) for k,v in arrays.items()}
 print('Matched training, test scores and marginal bridge')
 err=max(np.abs(v[:,:,:,1,0,0]/1e-9-1).max() for v in data.values())
 print('Maximum relative error of matched calibration KL',err)
 rows=[];tests=[];summary=[]
 ix=np.random.default_rng(49401).integers(0,9,(200000,9))
 for p,panel in enumerate(['cal','dev','text']):
  metrics={};loss={};temp={}
  for k,v in data.items():
   r=v[:,:,:,:,p]
   raw=r[:,:,0,0,0].mean(1);sham=r[:,:,1:5,0,0].mean((1,2))
   metrics[k]=np.log(raw/sham)
   loss[k]=r[:,:,0,1,2].mean(1);temp[k]=r[:,:,5,1,2].mean(1)
   for mode,vals in [('native',r[:,:,0,0]),('signs',r[:,:,1:5,0].mean(2)),('matched',r[:,:,0,1]),('matched_signs',r[:,:,1:5,1].mean(2)),('temperature',r[:,:,5,1])]:
    for i,(kl,f,nll,rank) in enumerate(vals.mean(1)):
     rows.append(dict(panel=panel,arm=k,seed=i+46101,mode=mode,kl=kl,fisher=f,nll=nll,logrank=rank))
    kl,f,nll,rank=vals.mean((0,1))
    summary.append(dict(panel=panel,arm=k,mode=mode,kl=kl,fisher=f,nll=nll,logrank=rank))
  if not p:continue
  metrics.update(RD=metrics['R']-metrics['D'],PR=metrics['P']-metrics['R'],Dloss=loss['D'],Rloss=loss['R'],RDloss=loss['R']-loss['D'],RTloss=loss['R']-temp['R'])
  for name,u in metrics.items():
   lo,hi=np.quantile(u[ix].mean(1),[.025/18,1-.025/18])
   decision='win' if lo>0 and sum(u>0)>=8 else 'loss' if hi<0 and sum(u<0)>=8 else 'unresolved'
   if err>.05 and 'loss' in name:decision='withheld'
   tests.append(dict(metric=panel+'_'+name,estimate=u.mean(),lo=lo,hi=hi,wins=sum(u>0),decision=decision))
   z=np.array([u.mean(),lo,hi])
   print(panel,name,np.round(z*1e6 if 'loss' in name else np.exp(z),4),sum(u>0),decision)
 save('tests',tests);save('scores',rows);save('means',summary)
if __name__=='__main__':main()
