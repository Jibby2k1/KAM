from component import *
@t.no_grad()
def measure(m,frame,name,temps):
 raw=[]
 for k,v in enumerate(frame):
  out=[]
  for b in v[768:].split(64):
   z=m(b[:,:-1].clamp_min(0))[0]*temps[k].item()
   out.append(F.cross_entropy(z.flatten(0,1),b[:,1:].flatten(),ignore_index=-1,reduction='none').reshape(len(b),-1))
  raw.append(t.cat(out).cpu().numpy())
 d=np.load(name+'-edit.npz')
 edits=tensor(d['x']);starts=tensor(d['start'])
 values=[]
 for j,a in enumerate(edits):
  scores=[]
  for k,v in enumerate(a):
   groups=[]
   for b,s in zip(v.split(64),starts[j].split(64)):
    z=m(b[:,:-1].clamp_min(0))[0]
    y=b[:,1:].masked_fill(t.arange(1,b.size(1),device=dev)<s[:,None],-1)
    def cost(beta):
     return F.cross_entropy((z*beta).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').reshape(len(b),-1).double().sum(-1)
    groups.append(t.stack([cost(1.),cost(temps[k].item())],-1))
   scores.append(t.cat(groups).reshape(576,4,2).sum(1).cpu().numpy())
  values.append(scores)
 return np.stack(raw),np.array(values)
