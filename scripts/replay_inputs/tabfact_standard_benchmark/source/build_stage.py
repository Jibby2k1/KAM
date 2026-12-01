"""Assemble exact label-free TabFact inputs and freeze the author-validation majority control."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import shutil
import sys

BASE=Path(__file__).resolve().parent
STAGE=BASE/"stage-v1"
sys.path.insert(0,str(STAGE))
from common import digest,private_roster,read,render,settings,token_fingerprint,tokenize,write
import qualify


def frozen_majority():
    vals=set(qualify.read(qualify.PRE/"metadata"/"val_id.json"))
    r2=qualify.data("collected_data/r2_training_all.json")
    r1=qualify.data("collected_data/r1_training_all.json")
    r2.update(r1)
    assert vals<=set(r2)
    labels=Counter(label for table in vals for claim,label in zip(*r2[table][:2],strict=True) if "=" not in claim)
    assert set(labels)=={0,1}
    return {"scope":"author-validation native filtered labels, whole author validation table roster",
            "tables":len(vals),"classes":dict(labels),"fixed_decision":int(labels[1]>labels[0]),"ties_to_refuted":True}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--stage",type=Path,default=STAGE)
    p.add_argument("--scorer-out",type=Path,required=True)
    args=p.parse_args()
    import transformers
    from transformers import AutoTokenizer
    config=settings()
    assert transformers.__version__==config["runtime"]["transformers"]
    aggregate=BASE/"aggregate.json"
    assert digest(aggregate)==config["qualification_sha256"]
    assert digest(BASE/"PROTOCOL.md")==config["source_protocol_sha256"]
    assert digest(BASE/"exact-author-loader.json")==config["loader_verification_sha256"]
    source=read(aggregate)
    assert source["whole_source_feasible"] and source["over_4096_in_either_order"]==0
    assert source["continuation_token_ids"]==config["label_token_ids"]
    assert all(digest(args.tokenizer/n)==v for n,v in source["tokenizer_pins"].items())
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    raw=BASE/"rosters-private"
    for n in ("tables.json","claims.json"):
        target=args.stage/n
        assert not target.exists()
        shutil.copyfile(raw/n,target)
    sealed={k:digest(args.stage/k) for k in ("tables.json","claims.json")}
    tables,claims=private_roster(args.stage,{"private_prompt_files":sealed})
    pins={}
    for ident,case in claims.items():
        pair=[]
        for o in (0,1):
            table=tables[case["table"]]
            assert qualify.render(table["grid"],table["caption"],case["claim"],o)==render(
                                 table["grid"],table["caption"],case["claim"],o)
            ids=tokenize(tok,table,case["claim"],o)
            assert len(ids)<=config["context"]
            pair.append({"width":len(ids),"sha256":token_fingerprint(ids)})
        assert pair[0]["width"]==pair[1]["width"]
        pins[ident]=pair
    assert max(x["width"] for row in pins.values() for x in row)==config["maximum_width"]
    write(args.stage/"token-pins.json",pins)
    sealed["token-pins.json"]=digest(args.stage/"token-pins.json")
    majority=frozen_majority()
    write(args.scorer_out,majority)
    write(args.stage/"source-seal.json",{"private_prompt_files":sealed,"tokenizer_sha256":source["tokenizer_pins"],
          "gold_sha256":digest(raw/"gold.json"),"qualification_sha256":config["qualification_sha256"],
          "majority_control_sha256":digest(args.scorer_out),"checkpoint_manifest_sha256":digest(STAGE/"checkpoints.json"),
          "held_counts":{"tables":298,"native_rows":1998,"legacy_rows":1997,"maximum_width":1768,
                         "all_source_prompts":3996,"timing_reserved_source_prompts":0},
          "official_challenge_opened":False,"labels_in_inference_wire":False,"main_gpu_scores":0})
    print("Verified exact renderer parity and froze label-free local stage.",flush=True)


if __name__=="__main__":
    main()
