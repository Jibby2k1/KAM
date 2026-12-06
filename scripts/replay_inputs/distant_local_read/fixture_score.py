"""Cross-check the separated reader, sham and restoration on finite tokens."""
import numpy as np

from score_distant import G, RESERVE, compute

n=3
local=np.zeros((n,24,4),np.uint16)
local[:,0]=(1,12,2,1)
local[1,1]=(2,20,2,2)
full=local.copy()
full[:,2]=(2,300,2,3)
far=np.zeros((n,6,4),np.uint16)
far[:,0]=(2,300,2,3)
far[:,1]=(4,700,1,5)
far[:,2]=(6,790,2,5)
older=np.pad(far,((0,0),(0,18),(0,0)))
y=np.array([2,2,3],np.uint16)
raw=np.array([.02,.031,.011])
tape=dict(y=y,local=local,full=full,far=far,outside512=older)
captures={k:np.log(raw) for k in ("native128","aligned128","native512")}
rows=compute(tape,captures,raw,np.arange(8))
p=rows["probabilities"]
w=np.exp(np.array([1.5, .75,1.5])-.4*np.log1p(np.array([300,700,790])/8.))
expected=(1-G)*raw[0]+G*RESERVE*w[0]/w.sum()
np.testing.assert_allclose(p["split18_6"][0],expected,atol=1e-15)
assert p["split18_6"][0]>p["local24"][0]
assert p["split_remove"][0]<p["split18_6"][0]
np.testing.assert_array_equal(p["split_decoy"],p["split18_6"])
np.testing.assert_array_equal(p["split_restored"],p["split18_6"])
print("Finite mixture, matched sham and restoration agree with independent gold coordinates.")
