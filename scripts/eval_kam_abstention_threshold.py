#!/usr/bin/env python3
"""Evaluate a fixed first-token abstention gate and a greedy alternate branch."""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from eval_kam_candidate_free_deletion import ABSTENTION, BATCH, causal_audit, project
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import answer_metrics
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_native_generation import CALIBRATION, CHUNKS, WIDTH

PROTOCOL="kam-native-protected-abstention-threshold-v1"
GROUNDED="answer_and_abstention"
POLICY="protected"
THRESHOLDS=(-2.,0.,1.,2.,4.,6.,8.,10.)


def alternate(model,tokens,mask,positions,stop,begin,abstention_id):
    logits=project(model,tokens,mask,positions,begin-1)
    abstain=logits[:,abstention_id].clone()
    logits[:,abstention_id]=-torch.inf
    first=logits.argmax(-1)
    gap=abstain-logits.gather(-1,first[:,None])[:,0]
    tokens[:,begin]=first
    eos=(first[:,None]==stop).any(dim=1)
    counts=(~eos).to(torch.long)
    for step in range(1,DECODE_CAP):
        if bool(eos.all()):
            break
        slot=begin+step
        choice=project(model,tokens,mask,positions,slot-1).argmax(-1)
        active=~eos
        finished=(choice[:,None]==stop).any(dim=1) & active
        tokens[:,slot]=torch.where(active,choice,0)
        counts+=active & ~finished
        eos|=finished
    return tokens[:,begin:].tolist(),counts.tolist(),eos.tolist(),gap.tolist()


def evaluate(model,stack,attention,tokenizer,rows):
    abstention_ids=tokenizer.encode("INSUFFICIENT",add_special_tokens=False)
    assert abstention_ids and abstention_ids[0] not in tokenizer.all_special_ids
    begin=WIDTH-DECODE_CAP
    mask=torch.ones((BATCH,WIDTH),device="cuda",dtype=torch.bool)
    pos=torch.arange(WIDTH,device="cuda").unsqueeze(0).expand(BATCH,-1).contiguous()
    stop=torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
    attention.mode=POLICY
    stack.context(mask,False)
    timings=[]
    result=[]
    exact=0
    for index in range(0,len(rows),BATCH):
        cells=rows[index:index+BATCH]
        assert len(cells)==BATCH and all(len(r["ids"])==begin for r in cells)
        tokens=torch.zeros((BATCH,WIDTH),device="cuda",dtype=torch.long)
        tokens[:,:begin]=torch.tensor([r["ids"] for r in cells],device="cuda")
        if index==0:
            exact=causal_audit(model,tokens,mask,pos,begin)
        torch.cuda.synchronize()
        stamp=perf_counter()
        output,counts,eos,gaps=alternate(model,tokens,mask,pos,stop,begin,abstention_ids[0])
        torch.cuda.synchronize()
        timings.append(perf_counter()-stamp)
        for row,seq,n,stopped,gap in zip(cells,output,counts,eos,gaps,strict=True):
            text=tokenizer.decode(seq[:n],skip_special_tokens=True).strip()
            string=text.casefold().strip(".!? \t\n\r")
            em,f1=answer_metrics(text,row["answers"])
            canonical_em,canonical_f1=answer_metrics("INSUFFICIENT",row["answers"])
            assert not canonical_em
            result.append({"id":row["id"],"status":row["status"],"abstention_lead":gap,
                "canonical_f1":canonical_f1,"canonical_tokens":len(abstention_ids),
                "alternate":{"answer_em":em,"answer_f1":f1,"abstain_exact":string==ABSTENTION[0],
                             "abstain_relaxed":string in ABSTENTION,"generated_tokens":n,
                             "eos":stopped,"cap":not stopped}})
    return {"records":result,"exact_future_mutation_logits":exact,"elapsed_seconds_by_batch":timings}


@torch.inference_mode()
def run(root,source,work,index,phase,shard):
    assert torch.cuda.get_device_name()==GPU and RUNS[index][1]==GROUNDED
    name,model,stack,attention,fit=load_trained(root,source,work,index)
    tokenizer,lock=load_locked_tokenizer(root)
    location={"dev":"abstention-calibration","exact":"candidate-free-deletion","native":"native-generation"}
    folder=work/location[phase]
    manifest=folder/"manifest.json"
    spec=read(manifest)
    assert spec["tokenizer_sha256"]==digest(lock) and spec["decode_cap"]==DECODE_CAP
    args={}
    if phase=="dev":
        assert spec["protocol"]==CALIBRATION and shard==0
        assert spec["fit_fixture_sha256"]==fit["fit_fixture_sha256"]
        assert len(spec["cases"])==48
        chosen, spans = None, ((0,96),)
    else:
        frozen=work/"abstention-threshold-choice.json"
        choices=read(frozen)
        assert choices["protocol"]==PROTOCOL and choices["threshold"] in THRESHOLDS
        assert choices["dev_fixture_sha256"]==digest(work/"abstention-calibration"/"manifest.json")
        chosen=choices["threshold"]
        args["calibration_sha256"]=digest(frozen)
        spans=CHUNKS if phase=="native" else ((0,40),(40,80),(80,120))
    file=folder/f"tokens-{WIDTH}.json"
    pinned=spec["input_sha256"]
    assert digest(file)==(pinned if isinstance(pinned,str) else pinned[str(WIDTH)])
    rows=read(file)
    assert [(r["id"],r["status"]) for r in rows]==[(r["id"],s) for r in spec["cases"] for s in ("present","missing")]
    first,last=spans[shard]
    with attention.installed():
        result=evaluate(model,stack,attention,tokenizer,rows[first:last])
    assert result["exact_future_mutation_logits"]==513024
    write_json(work/f"abstention-threshold-{phase}-{name}-{shard}.json",fit | {
        "protocol":PROTOCOL,"fit_protocol":fit["protocol"],"phase":phase,"shard":shard,"reader":POLICY,
        "test_fixture_sha256":digest(manifest),"threshold":chosen,"results":result} | args)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","work"):
        p.add_argument(k,type=Path)
    p.add_argument("index",type=int,choices=[i for i,r in enumerate(RUNS) if r[1]==GROUNDED])
    p.add_argument("phase",choices=("dev","exact","native"))
    p.add_argument("shard",type=int,choices=range(4))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index,a.phase,a.shard)
