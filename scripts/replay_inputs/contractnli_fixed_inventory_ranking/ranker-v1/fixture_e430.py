"""Isolated ContractNLI score controls, selection seal and deterministic rank replay."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import contract_ranker_e430 as model
import contract_stage_e430 as stage
from e424_features import Corpus, Scope
from e424_io import Stop
from e424_model import Schedule, stable_ranks


def unit(arr):
    return (arr / np.linalg.norm(arr,axis=-1,keepdims=True)).astype(np.float32)


def make_panel(role, variant, supports=True):
    D=8
    n=6
    keys=np.eye(D,dtype=np.float32)
    queries=np.asarray([[.9,.3,.2,.2,.1,.3,.1,0], [.2,.9,.1,.1,.2,.1,.2,.2],
                        [.3,.2,.9,.2,.1,.1,.2,.1]],dtype=np.float32)
    if variant==1:
        keys=keys[[0,2,1,3,4,5,6,7]]
    qref=np.tile(np.arange(3,dtype=np.int32),2)
    kref=np.tile(np.arange(D,dtype=np.int32),n)
    gold=((0,4),(1,5),(2,6),(0,5),(1,6),(2,7))
    lexical=np.asarray([4. if j in g else 1.+float(j%3) for g in gold for j in range(D)],dtype=np.float64)
    scope=Scope(role,"0"*64,"9"*64,n,n if supports else None,dimension=D,candidates=n*D)
    p=Corpus(scope,unit(queries),unit(keys),qref,kref,np.zeros(n*D,dtype=np.uint8),
             np.arange(0,D*n+1,D,dtype=np.int64),tuple(f"{role}:{i}" for i in range(n)) if supports else None,
             gold if supports else None, {"fixture":strict_hex(variant+1)})
    return p, ("a"*64,"b"*64,"c"*64), lexical


def strict_hex(n):
    return f"{n:064x}"


def main(device):
    cfg=Schedule(dimension=8,rank=2,seeds=(430013,430031),rates=(.003,.01),ages=(2,5),batch=3)
    fit,tune,test=(make_panel("fit",0),make_panel("tuning",1),make_panel("official-test",2,False))
    p=fit[0]
    values, receipt=model.permuted_support(p,430013)
    assert receipt["annotations"]==sum(map(len,p.supports))
    for lo,hi,x,y in zip(p.offsets[:-1],p.offsets[1:],p.supports,values,strict=True):
        bins=model.split_position(np.arange(hi-lo),hi-lo)
        assert sorted(bins[list(x)])==sorted(bins[list(y)])
    with tempfile.TemporaryDirectory() as path:
        base=Path(path).resolve()
        src=strict_hex(5)
        one,tmp=base/"one",base/"tmp"
        a=stage.save_selection(one,fit,tune,src,device,cfg)
        b=stage.save_selection(tmp,fit,tune,src,device,cfg)
        ra,sa=stage.authenticate_selection(one,a,src,cfg)
        rb,sb=stage.authenticate_selection(tmp,b,src,cfg)
        assert ra["choices"]==rb["choices"] and ra["checkpoints"]==rb["checkpoints"]
        assert ra["choices"]["true"]==ra["choices"]["permuted"] and len(ra["tuning_grid"])==24
        order, s1, r1=model.score_suite(test,ra,sa,cfg,device)
        _,s2,r2=model.score_suite(test,rb,sb,cfg,device)
        assert s1.dtype==np.float64 and r1.dtype==np.int32 and np.array_equal(s1,s2) and np.array_equal(r1,r2)
        for idx,arm in enumerate(order):
            assert np.array_equal(r1[idx],stable_ranks(s1[idx],test[0].offsets))
            if arm["arm"]=="query_blind":
                assert np.array_equal(s1[idx,:8],s1[idx,8:16])
        grade=base/"blind"
        pin=stage.save_rank(grade,test,a,ra,sa,src,device,cfg)
        safe=stage.read_safe(grade/"rank.safe.json",pin)
        assert safe["rows"]==6 and safe["candidates"]==48 and safe["native_gold_opened"] is False
        checkpoint=next((one/"checkpoints").iterdir())
        data=checkpoint.read_bytes()
        checkpoint.write_bytes(data[:-1]+bytes([data[-1] ^ 1]))
        try:
            stage.authenticate_selection(one,a,src,cfg)
        except Stop:
            pass
        else:
            raise AssertionError("a bad checkpoint passed")
    print(json.dumps({"generated_only":True,"device":device,"full_candidate_arc":True,
                      "paired_seed_count":len(cfg.seeds),"ranking_replays_bit_exact":True,
                      "sealed_state_tamper_rejected":True,"null_position_arity_exact":True,
                      "query_blind_same_inventory_bits":True},sort_keys=True))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    main(args.device)
