from visible import *
def position(k):
 f=tape(k,'brown');a=np.load(k+'brownfeatures.npz')['a']
 vocab=json.load(open('word.json' if k=='W' else 'stream.json'))['model']['vocab']
 lengths=np.array([len(w) for w,i in sorted(vocab.items(),key=lambda kv:kv[1]) if i>=2])
 end=lengths[f['x']].cumsum(1)
 row,j=a[:,:2].astype(int).T
 off=end[row,j]-f['size'][row,0]
 assert min(off)>=0 and max(off)<1024
 key=row*1024+off
 assert len(np.unique(key))==len(key)
 return key,a
w,aw=position('W');f,af=position('F')
keys,iw,jf=np.intersect1d(w,f,return_indices=True)
np.testing.assert_array_equal(aw[iw,2:],af[jf,2:])
print(len(keys),len(w)-len(keys),len(f)-len(keys))
size=tape('W','brown')['size'][:,1].reshape(500,4).sum(1)
rng=np.random.default_rng(88140)
idx=rng.integers(500,size=(16000,500))
den=size[idx].sum(1)
report={'shared':len(keys),'Wonly':len(w)-len(keys),'Fonly':len(f)-len(keys)}
prior=json.load(open('summary.json'))['panels']
for q in ['dot','radial']:
 parts=[]
 for k,ids,common in [('W',w,iw),('F',f,jf)]:
  sel=np.isin(ids,keys)
  d=[]
  for j in range(8711,8714):
   r=np.load('receipts/common'+k+str(j)+'.npz')
   d.append((r[q+'union']-r[q+'explicit'])/np.log(2))
  gain=np.mean(d,0)
  assert abs(gain.sum()/size.sum()-prior[k+q]['explicit-union']['gain'])<1e-12
  parts.append([np.bincount(ids//4096,weights=gain*b,minlength=500) for b in [sel,~sel]])
 def stats(x):
  return [x.sum()/size.sum(),*np.quantile(x[idx].sum(1)/den,[.025,.975])]
 r={}
 for i,key in enumerate(['shared','exclusive']):
  a,b=parts[0][i],parts[1][i]
  r[key]=dict(W=stats(a),F=stats(b),gap=stats(a-b))
 r['total']=stats(sum(parts[0])-sum(parts[1]))
 report[q]=r
 print(q,r)
Path('shared.json').write_text(json.dumps(report,indent=2))
