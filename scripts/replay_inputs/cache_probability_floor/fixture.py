"""Dense audit and conditional verification checks on a small causal synthetic tape."""
import tempfile
from pathlib import Path

import numpy as np

from evaluate import dense_replay,pairs,stored_stats
from features import batch
from guard import prepare,repair,verify_vote
from native_count import MAX_ORDER,train
from native_tape import SPAN,TARGETS,make_bank,save,write
from verifier import select_pairs,pair_fit


def run():
    rng=np.random.default_rng(72692)
    a=rng.integers(30,49,(16,SPAN+TARGETS),dtype=np.uint8)
    b=np.stack([make_bank(r.tobytes()) for r in a])
    b[0]=0
    model=train(a[:,-MAX_ORDER-TARGETS:])
    raw,shift=[batch(a,b,model,64,7,o) for o in (0,1)]
    raw["docs"]=shift["docs"]=np.repeat(np.arange(len(a)),TARGETS)
    assert np.array_equal(raw["p"],shift["p"])
    assert (raw["values"][~raw["far"]]==shift["values"][~shift["far"]]).all()
    diff=select_pairs(raw,shift,np.ones(len(raw["p"]),dtype=bool))
    old=dict(rank=[.1,.2,.3,.4,.5],beta=[.4,.5,.6,.2,.3,.1])
    for n in (4,6):
        coef=pair_fit(diff,n)
        w,g,q=prepare(shift,old,old)
        current=verify_vote(shift,w,coef,.5)
        metrics=stored_stats(shift,raw["gold"].any(1),current,g,q)
        assert metrics["worst_all_byte"]<=.150000001
        assert sum(r[0] for r in pairs(raw,shift,coef))>0
        p=repair(shift,current,g,q,.15)
        np.testing.assert_array_equal(p["repair"][:TARGETS],shift["p"][:TARGETS])
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)
        manifest=save(path,"demo",list(zip(range(len(a)),map(bytes,a),strict=True)))
        write(path/"receipt.json",dict(roles={"demo":manifest}))
        # Rebuild the tape's actual banks. The p probabilities and input
        # rows are identical, including for the target coordinates.
        checks=dense_replay(model,dict(strength=64,order=7),path,path,"fresh","demo",shift,current,g,q,p)
        assert checks==4*TARGETS
    print("Dense/sparse vocabulary agreement, empty cache, signed verification and value edits passed.")


if __name__=="__main__":
    run()
