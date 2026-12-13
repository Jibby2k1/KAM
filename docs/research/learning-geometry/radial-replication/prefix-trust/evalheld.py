import torch as t,numpy as np,sys
from train import make
from causal import run_causal
from decoder import digest
t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
for arg in sys.argv[1:]:
 i=int(arg);arch=['dot','radial'][i//9];seed=46101+i%9
 name=f'{arch}-{seed}-C.npz'
 m=make(192,arch,seed,'cuda')
 m.flag=t.nn.Parameter(t.zeros(192,device='cuda'))
 m.load_state_dict(t.load(name+'.pt',weights_only=True))
 with np.load(name) as d:
  assert digest(m.parameters())==d['trace'][-1]
  bag={'scale2048':d['scale2048']}
 panels=[(t.tensor(np.load('held'+str(k)+'.npy'),device='cuda',dtype=t.long),None) for k in (1,2)]
 run_causal(m,panels,panels[0],bag,name,True)
 with np.load(name) as d:
  for key in ['biases','weightsA','weightsH']:np.testing.assert_array_equal(bag[key],d[key])
 with open('held-'+name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'held complete',flush=True)
