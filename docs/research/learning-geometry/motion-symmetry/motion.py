from engine import *
import csv,io,zipfile,sys
def load(part):
 with zipfile.ZipFile('har.zip') as outer,zipfile.ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as z:
  def get(name):return np.loadtxt(io.BytesIO(z.read('UCI HAR Dataset/'+part+'/'+name+'_'+part+'.txt')))
  x=get('Inertial Signals/total_acc_x');ids=get('subject').astype(int)
  assert x.shape==(len(ids),128) and np.isfinite(x).all()
  idx=np.concatenate([np.flatnonzero(ids==i)[::2] for i in np.unique(ids)])
  return x[idx,:66],ids[idx]
def spans(x):
 return set(map(bytes,np.lib.stride_tricks.sliding_window_view(x,32,axis=1).reshape(-1,32)))
def encode(x,edges):return np.searchsorted(edges,np.diff(x,axis=1))
def train():
 raw,ids=load('train')
 edges=np.quantile(np.diff(raw,axis=1),np.arange(1,16)/16)
 assert np.diff(edges).min()>0
 x=encode(raw,edges)
 z=compute(x)
 P=np.stack([fit(z,k) for k in ['separate','shared']])
 H=np.full((16,16),.5)
 np.add.at(H,(x[:,:-1].flatten(),x[:,1:].flatten()),1)
 H/=H.sum(1,keepdims=True)
 np.savez('motionfit.npz',P=P,H=H,edges=edges)
 print('train',len(raw),len(np.unique(ids)),P,edges)
def test():
 bank=np.load('motionfit.npz')
 edges,P,H=[bank[k] for k in ['edges','P','H']]
 raw,ids=load('test');a,b=load('train')
 assert set(ids).isdisjoint(b)
 overlap=spans(raw)&spans(a)
 print('test',len(raw),len(np.unique(ids)),'overlap',len(overlap))
 assert not overlap
 x=encode(raw,edges);z=compute(x)
 d={}
 for i,k in enumerate(['separate','shared']):
  d[k]=np.mean([score(z,p[i]) for p in np.load('p.npy')],0)
  d['local_'+k]=score(z,P[i])
 d['never']=score(z,np.array([1,0,0]))
 ref=H[x[:,:-1],x[:,1:]]
 d['table']=-np.log(ref)
 mask=np.tri(64,k=-1,dtype=bool)&(x[:,:-1,None]==x[:,None,:-1])
 n=mask.sum(2);c=(mask&(x[:,1:,None]==x[:,None,1:])).sum(2)
 d['table_memory']=np.log(n+4)-np.log(c+4*ref)
 people=np.unique(ids)
 losses={k:np.array([v[ids==i].mean() for i in people]) for k,v in d.items()}
 with open('motion.csv','w') as f:
  w=csv.writer(f);w.writerow(['arm','nll','ppl'])
  for k,v in losses.items():
   row=[k,v.mean(),np.exp(v.mean())];print(*row);w.writerow(row)
 idx=np.random.default_rng(982).integers(len(people),size=(40000,len(people)))
 with open('motion-delta.csv','w') as f:
  w=csv.writer(f);w.writerow('arm ref gain low high min_delete max_delete'.split())
  for model,ref in [('separate','shared'),('local_separate','local_shared'),('separate','table'),('separate','table_memory')]:
   v=losses[ref]-losses[model]
   m=(v.sum()-v)/(len(v)-1)
   row=[model,ref,v.mean(),*np.quantile(v[idx].mean(1),[.025/4,1-.025/4]),m.min(),m.max()]
   print(*row);w.writerow(row)
if __name__=='__main__':{'train':train,'test':test}[sys.argv[1]]()
