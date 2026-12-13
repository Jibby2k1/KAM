from transfer import *
from train import make
import sys
sys.path.insert(0,'../xpiecelearn-v1')
from pieces import lengths
t.set_num_threads(1);t.manual_seed(178)
d=np.load('views.npz')
flags=t.tensor(d['table'])
rare=t.tensor(np.load('freq.npy')<10)
nl=t.tensor(np.load('flags.npy')[:,1])
width=t.tensor(d['width'])
info=flags,rare,nl,width
n=np.array([151,152,155,165,198,209]+[151]*26)
x=t.randint(0,2046,(int(n.sum()),))
x[:20]=int(t.where(flags[:,1])[0][0])
off=t.randn(4,2046,dtype=t.double)
@t.no_grad()
def check(arch):
 m=make(192,arch,314,'cpu')
 m.flag=t.nn.Parameter(t.randn(192))
 p=t.nn.Linear(192,1)
 got=view(m,p,x,n,.97,off,info,batch=17)
 rows=x.split(n.tolist())
 group=[]
 for row in rows:
  w=row.unfold(0,151,1)
  a=t.tensor(lengths(w[:,:-1].numpy(),flags.numpy())>1)
  assert t.equal(masks(w[:,:-1],flags),a)
  z=forward(m,p,w,a)[1]*.97
  group.append((t.cat([z[0],z[1:,-1]]),row[1:]))
 for k in range(2):
  z,y=[t.cat([q[:150] if k==0 else q for q in z]) for z in zip(*group)]
  for j,u in enumerate(off):
   logits=z.double()+u
   loss=t.nn.functional.cross_entropy(logits,y,reduction='none')
   r=rare[y]
   pred=logits.softmax(-1)[:,rare].sum(-1)
   binary=-t.where(r,pred,1-pred).log()
   ref=[len(y),width[y].sum(),loss.sum(),(logits.argmax(1)==y).sum(),r.sum(),loss[r].sum(),nl[y].sum(),loss[nl[y]].sum(),binary.sum(),(loss-binary).sum()]
   np.testing.assert_allclose(got[k,0,j],ref,atol=.0005,rtol=1e-7)
 print(arch,'prefix, exact suffix reset, all ten metrics, both denominators and four offsets passed')
for m in ['dot','radial']:check(m)
