"""Cross-check predictions and verify feature invariance to an edited future."""
from pathlib import Path
import sys

import numpy as np

from analyze_gate import G, ETA, readings, tape_distribution
from width_geometry import endpoints, geometry


def verify(path):
    source = np.load(path, allow_pickle=False)
    x, bank, y = (source[k][:768] for k in ("x", "bank", "y"))
    rng = np.random.default_rng(40753)
    model_logp = rng.uniform(-16, -1, size=(len(x),2))
    candidates = rng.uniform(-16,-1,size=(len(x),24))
    peak = np.full(len(x),-.4)
    z, state = geometry(x,bank,model_logp[:,0],candidates,peak)
    actual=endpoints(y,bank,state,model_logp[:,1])
    for index, width in enumerate((12,24)):
        padded=np.pad(np.stack([x[:,-1], y], axis=1),((0,0),(65,0)))
        info=tape_distribution({**{key:bank[:,:,:width,i] for i,key in
                                  enumerate(("value","second","age","depth"))}, "windows":padded})
        p = np.exp(model_logp)
        fresh, _, _, _ = readings(p,p,info,G[0],ETA[0])
        previous=tape_distribution({**{key:bank[:,:,:12,i] for i,key in
                                  enumerate(("value","second","age","depth"))}, "windows":padded})
        _, _, _, gate = readings(p,p,previous,G[0],ETA[0])
        expect=(1-gate[:,1])*fresh[:,1]+gate[:,1]*previous["hard"][:,1]
        np.testing.assert_allclose(actual[index],expect,rtol=0,atol=1e-15)
    alternate=(y+203)%50000
    alternate_p=endpoints(alternate,bank,state,-3.-np.abs(model_logp[:,1]))
    new_features,_=geometry(x,bank,model_logp[:,0],candidates,peak)
    np.testing.assert_array_equal(z,new_features)
    assert not np.array_equal(actual[0],alternate_p[0])
    inactive=(bank[:,1,12:,3]==0).all(1)
    assert inactive.any() and (~inactive).any()
    np.testing.assert_allclose(actual[0][inactive],actual[1][inactive],rtol=3e-15,atol=0)
    print(f"{path.name}: {len(y)} endpoint matches, unchanged features under future edits, {inactive.sum()} inactive ties within floating-point tolerance")


if __name__=="__main__":
    for f in sys.argv[1:]:
        verify(Path(f))
