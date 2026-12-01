"""Retrospective paired two-reader contextual contrast, preserving private score bytes."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

def read(path): return json.loads(path.read_bytes())
def digest(path): return sha256(path.read_bytes()).hexdigest()

def main(work, shared, output):
    local=read(shared)
    frozen=work/"input-seal.json"
    assert local["hp_input_sha256"]==digest(frozen)
    report=read(work/"aggregate.json")
    assert report["input_seal_sha256"]==digest(frozen) and report["naturally_scored"]
    score_seal=work/"score-seal.json"
    assert report["score_seal_sha256"]==digest(score_seal)
    actual=work/"private-scores.json"
    assert read(score_seal)["private_scores_sha256"]==digest(actual)
    label=work/"private-natural-gold.json"
    assert read(frozen)["files_sha256"][label.name]==digest(label)
    gold=read(label)
    predictions=read(actual)
    order=("creation","institution","place")
    assert set(gold)==set(predictions)==set(order)==set(local["flags"])
    arms=("literal","anonymized","identity_only")
    A,B={},{}
    for arm in arms:
        A[arm],B[arm]=[],[]
        for family in order:
            outcomes=np.asarray(predictions[family][arm]["signed_logits"])
            targets=np.asarray(gold[family],dtype=np.int8)
            assert outcomes.shape==(24,2,4) and targets.shape==(24,2)
            right=((outcomes.mean(axis=2)*targets)>0).all(axis=1)
            assert int(right.sum())==report["families"][family][arm]["correct_pooled_pairs"]
            foreign=local["flags"][family][arm]
            assert len(foreign)==24 and set(foreign)<= {0,1}
            A[arm].append(right.astype(np.int8))
            B[arm].append(np.asarray(foreign,dtype=np.int8))
        A[arm],B[arm]=np.asarray(A[arm]),np.asarray(B[arm])
    indices=np.random.default_rng(873140).integers(0,24,size=(8192,3,24))
    effects={f"llama_minus_smollm3_{arm}":A[arm]-B[arm] for arm in arms}
    effects["reader_difference_in_context_effect"]=(A["literal"]-A["identity_only"])-(B["literal"]-B["identity_only"])
    effects["reader_difference_in_name_removal_effect"]=(A["anonymized"]-A["literal"])-(B["anonymized"]-B["literal"])
    comparisons={}
    for key,value in effects.items():
        boot=np.take_along_axis(value[None,:,:],indices,axis=-1).mean((1,2))
        comparisons[key]={"point":float(value.mean()),"paired_95_pct":np.quantile(boot,(.025,.975)).tolist(),
                          "by_fixed_family":dict(zip(order,value.mean(axis=1).tolist(),strict=True))}
    outcome={"scope":"retrospective paired reader differences, frozen literal/anonymized/names-only payloads",
             "paired_primary_n":72,"hp_aggregate_sha256":digest(work/"aggregate.json"),
             "smollm3_aggregate_sha256":local["smollm3_aggregate_sha256"],"input_flag_sha256":digest(shared),
             "pretrained_backbone_effect_isolate":False,"comparisons":comparisons}
    with output.open("x") as stream:
        json.dump(outcome,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")

if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
