from reader import *
ref=np.load('reference.npz')
mask=np.stack([ref[n][:,0]>0 for n in names])
size=np.stack([np.load('W'+n+'.npz')['size'][:,1] for n in names])
def arr(k,a):
 v=np.stack([np.load('receipts/'+k+str(i)+'.npz')[a+'512'] for i in range(8711,8714)])
 return np.stack([-np.log2(v[:,:,:,0]),v[:,:,:,1]/np.log(2)],-1)
def summarize(v,u):
 rng=np.random.default_rng(87113)
 a=v.mean(0).reshape(4,768,4).sum(-1);b=u.reshape(4,768,4).sum(-1)
 sample=[]
 for j in range(4):
  c=[]
  for i in range(24):
   ix=rng.integers(768,size=(500,768))
   c.append(a[j][ix].sum(1)/b[j][ix].sum(1))
  sample.append(np.concatenate(c))
 return dict(mean=(a.sum(1)/b.sum(1)).mean(),ci=np.quantile(np.mean(sample,axis=0),[.025,.975]).tolist())
v={k:arr(k,'dot')-arr(k,'radial') for k in 'WSF'}
res={}
for k,d in [*v.items(),('W-F',v['W']-v['F']),('S-F',v['S']-v['F'])]:
 res[k]=dict(repeat=summarize(d[:,:,:,0]*mask,mask),nonrepeat=summarize(d[:,:,:,0]*(~mask),~mask),native=summarize(d[:,:,:,1],size))
 print(k,res[k])
Path('paired.json').write_text(json.dumps(res,indent=2))
