from pointer import *
@t.no_grad()
def evidence(net,layer,arm,head,data):
 x,v,start=data
 ans=[]
 for i in range(0,len(x),32):
  a=x[i:i+32]; y=a[:,1:]; w=v[i:i+32]
  logits,h=net(a[:,:-1].clamp_min(0))
  act=(y>=0)&(t.arange(1,a.size(1),device=a.device)>=start[i:i+32,None])&(w[:,:,0]>0)
  p=ratio(logits[act].double(),y[act],head)
  g=gate(arm,h[act],layer).double()
  ans.append(t.stack([p,w[:,:,1][act].double(),g],1).cpu().numpy())
 return np.vstack(ans)
def runpointer(k,seed):
 dev='cuda';test(dev)
 head=t.tensor(first(k),device=dev)
 order=np.random.default_rng(seed).permutation(16384)
 x,v,_=load(k,'fit',dev);x=x[order];v=v[order]
 ref=json.load(open('../xbyte-neural-v1/'+k+str(seed)+'.json'))
 data={n:load(k,n,dev) for n in panels+['joss']}
 out={};meta={}
 for q in ('dot','radial'):
  for arm in ('raw','fixed','learn'):
   key=q+arm
   net=make(q,seed,dev)
   layer=t.nn.Linear(96,1,device=dev)
   t.nn.init.zeros_(layer.weight);t.nn.init.constant_(layer.bias,math.log(3/7))
   assert digest(net.parameters())==ref['hashes'][q][0]
   params=list(net.parameters())+(list(layer.parameters()) if arm in ['learn','sham'] else [])
   opt=t.optim.AdamW(params,lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
   hist=[]
   for j in range(512):
    opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
    a=x[32*j:32*j+32];z=v[32*j:32*j+32];y=a[:,1:]
    logits,h=net(a[:,:-1].clamp_min(0))
    loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-1)
    if arm!='raw':
     active=z[:,:,0].bool()
     g=gate(arm,h[active],layer)
     p=ratio(logits[active],y[active],head)
     d=saving(p,z[:,:,2 if arm=='sham' else 1][active],g)
     loss=loss-d.sum()/(y>=0).sum()
     hist.append(t.stack([loss.detach(),g.detach().sigmoid().mean(),d.detach().mean()]))
    opt.zero_grad(set_to_none=True);loss.backward()
    t.nn.utils.clip_grad_norm_(params,1.)
    opt.step()
   if hist:out[key+'trace']=t.stack(hist).cpu().numpy()
   if arm=='raw':assert digest(net.parameters())==ref['hashes'][q][-1]
   meta[key]=digest(params)
   base='res'+k+str(seed)
   assert meta[key]==json.load(open(base+'.json'))['hashes'][key]
   prev=np.load(base+'.npz')
   np.testing.assert_array_equal(measure(net,layer,arm,head,data['joss']),prev[key+'joss'])
   out[key]=evidence(net,layer,arm,head,data['joss'])
   if arm=='raw' and k=='F':
    expected=np.load('../xbyte-neural-v1/'+k+str(seed)+'.npz')
    np.testing.assert_array_equal(evaluate(net,k,dev,True),expected[q+'512'])
    for n in panels:np.testing.assert_array_equal(measure(net,layer,arm,head,data[n]),prev[key+n])
   print(key,'exact',flush=True)
 np.savez_compressed('scalar'+k+str(seed)+'.npz',**out)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 runpointer(sys.argv[1],int(sys.argv[2]))
