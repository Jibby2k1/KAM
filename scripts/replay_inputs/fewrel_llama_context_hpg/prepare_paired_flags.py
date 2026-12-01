"""Bind local frozen SmolLM3 decisions to the two-reader paired source order."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys

ARMS=("literal","anonymized","identity_only")

def read(path): return json.loads(path.read_bytes())
def digest(path): return sha256(path.read_bytes()).hexdigest()

def main(CASE, run, out):
    a=read(CASE/"aggregate.json")
    binding=read(CASE/"input-seal.json")
    seal=read(CASE/"score-seal.json")
    predictions=CASE/"private-scores.json"
    assert digest(predictions)==seal["private_scores_sha256"]
    assert digest(CASE/"score-seal.json")==a["score_seal_sha256"] and not seal["gold_loaded"]
    assert digest(CASE/"blind.json")==binding["blind_sha256"]
    hpg=read(run/"input-seal.json")
    assert hpg["prior_context_seal_sha256"]==digest(CASE/"input-seal.json")
    natural=run/"private-natural-gold.json"
    assert hpg["files_sha256"][natural.name]==digest(natural)
    gold=read(natural)
    data=read(predictions)
    flags={}
    for family,groups in data.items():
        assert len(groups)==len(gold[family])==24
        flags[family]={arm:[] for arm in ARMS}
        for scores,labels in zip(groups,gold[family],strict=True):
            assert sorted(labels)==[-1,1]
            for arm in ARMS:
                matched=[]
                for result,target in zip(scores,labels,strict=True):
                    margin=mean(r["a_minus_b"]*r["aligned_sign"] for r in result[arm]["rows"])
                    matched.append(margin*target>0)
                flags[family][arm].append(int(all(matched)))
        for arm in ARMS:
            assert sum(flags[family][arm])/24==a["family_metrics"][family][arm]["pooled_complete_pair_em"]
    payload={"hp_input_sha256":digest(run/"input-seal.json"),
             "smollm3_input_sha256":digest(CASE/"input-seal.json"),
             "smollm3_aggregate_sha256":digest(CASE/"aggregate.json"),"flags":flags}
    with out.open("x") as target:
        json.dump(payload,target,sort_keys=True)
        target.write("\n")
    out.chmod(0o600)

if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
