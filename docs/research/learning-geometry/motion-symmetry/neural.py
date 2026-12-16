from motion import load,encode,np
import sys
from decoder import Decoder,Fast,t,f
seeds=[3511,3512,3513]
arms=['plain','cyclic','mirror']
def data(part):
 raw,ids=load(part)
 return t.from_numpy(encode(raw,np.load('motionfit.npz')['edges'])),ids
def model(seed):
 t.manual_seed(seed);m=Decoder(48,16)
 for b in m.body[:2]:b.__class__=Fast
 return m
if __name__=='__main__':
 t.set_num_threads(1)
 x=data('train')[0].to('mps')
 for seed in seeds:
  gen=t.Generator().manual_seed(seed+900)
  idx=t.randint(len(x),(128,256),generator=gen).to('mps')
  r=t.randint(16,(128,256,1),generator=gen).to('mps')
  for arm in arms:
   m=model(seed).to('mps')
   opt=t.optim.AdamW(m.parameters(),lr=.002,foreach=True)
   snap={}
   def save(j):snap[j]={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
   save(0)
   for j in range(128):
    y=x.index_select(0,idx[j])
    if arm=='cyclic':y=(y+r[j])%16
    if arm=='mirror':y=t.where(r[j]<8,y,15-y)
    opt.zero_grad(set_to_none=True)
    loss=f.cross_entropy(m(y[:,:64])[0].flatten(0,1),y[:,1:].flatten())
    loss.backward();opt.step()
    if j+1 in (32,128):
     save(j+1);print(seed,arm,j+1,loss.item(),flush=True)
     assert t.isfinite(loss)
   with t.inference_mode():
    snap['ref']=m(x[:16,:64])[0].cpu()
   t.save(snap,f'{seed}-{arm}.pt')
