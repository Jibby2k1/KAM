"""Test exact cap, conditional separation, and old-only value stress on a dense small model."""
import numpy as np

from held import score
from native_count import MAX_ORDER, train
from native_tape import SPAN,TARGETS,make_bank
from signed import MODES,CAPS,key,newton,isotonic,choose
from strong_features import features


def run():
    rng=np.random.default_rng(802407)
    a=rng.integers(32,48,(32,SPAN+TARGETS),dtype=np.uint8)
    banks=np.stack([make_bank(r.tobytes()) for r in a])
    count=train(a[:,-MAX_ORDER-TARGETS:])
    base=features(a,banks,count,64,7)
    shifted=features(a,banks,count,64,7,shift=True)
    np.testing.assert_array_equal(base["p"],shifted["p"])
    np.testing.assert_array_equal(base["valid"],shifted["valid"])
    assert np.any(base["values"]!=shifted["values"])
    assert np.all(base["values"][~base["far"]]==shifted["values"][~base["far"]])
    base["docs"]=shifted["docs"]=np.repeat(np.arange(8),128)
    estimates={}
    for mode in MODES:
        model=isotonic(base) if mode=="isotonic" else newton(base,mode)
        estimates[mode]=dict(model=model,scales={key(b):choose(base,model,mode,b) for b in CAPS})
    prior=dict(rank=[.8,-.3,.5,.9,.1],beta=[.1,.3,.4,.6,.8,1.2])
    for data in (base,shifted):
        result=score(data,estimates,(prior,prior))
        assert result["affine/0.15"]["worst_miss"]<=.150000001
        assert result["preserve"]["worst_miss"]==0
        assert np.isfinite(result["product/0.15"]["groups"]).all()
    print("Cap, conditional read, dense count parity and causal value-shift fixtures passed")


if __name__=="__main__":
    run()
