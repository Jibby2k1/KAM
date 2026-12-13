import torch as t
from functional import Reader, signs, contrast
@t.no_grad()
def study(m,probe,dev,panels,patch,seed,step,radial):
 # concatenate calibration, dev and five equally weighted sources
 w,a=[t.cat([d[16:32],d[:16],*[p[i][:8] for p in panels[:5]]]) for i,d in enumerate(dev)]
 assert w.shape==(72,151)
 if step==1568:
  assert not (w[:16,None]==w[None,16:]).all(-1).any()
 reader=Reader(m,probe)
 params={k:v.detach().double() for k,v in reader.named_parameters()}
 key='m.body.0.qkv.weight'
 base=params[key].clone()
 def logits(k,sl):
  base[192:384].copy_(k)
  params[key]=base
  return t.func.functional_call(reader,params,(w[sl],a[sl]))
 def metric(x,y,p,sl):
  target=w[sl,1:]
  ids=t.arange(x.size(-1),device=x.device)
  def rank(z):
   v=z.gather(-1,target.unsqueeze(-1))
   return (1+((z>v)|((z==v)&(ids<target.unsqueeze(-1)))).sum(-1)).double().log()
  return t.cat([contrast(x,y,p,target),(rank(y)-rank(x)).mean().reshape(1)])
 edits=[]
 for pair in [patch[3]]+([patch[0]] if radial else []):
  pair=pair.double()
  mid=pair.mean(0)
  delta=pair[1]-pair[0]
  ends=[slice(0,16),slice(16,32),slice(32,72)]
  z=[logits(mid,sl) for sl in ends]
  ps=[q.softmax(-1) for q in z]
  records=[]
  for v in [delta,*list(delta*signs(seed,step,delta.device)),None]:
   def score(i,scale):
    q=z[i];sl=ends[i]
    if v is None:x,y=q*(1-scale/2),q*(1+scale/2)
    else:x,y=logits(mid-v*(scale/2),sl),logits(mid+v*(scale/2),sl)
    return metric(x,y,ps[i],sl)
   native=t.stack([score(i,1.) for i in range(3)])
   scale=(1e-9/native[0,1]).sqrt()
   if v is None:
    test=score(0,scale)
    scale=t.where(test[2]>0,-scale,scale)
   matched=t.stack([score(i,scale) for i in range(3)])
   records.append(t.stack([native,matched]))
  edits.append(t.stack(records))
 return t.stack(edits)
