"""Evaluate the locked history-feedback rules on independent House reports."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
import nasa_budgeted_feedback
from nasa_budgeted_feedback import BLOCKS, N, SEEDS, group_scores
from score_nasa_natural import nll, substitutions
from stronger_receiver import native_states
from trace_causal_order import batches


@torch.inference_mode()
def run(root,prepared,reference):
    source_path=prepared/"CRPT_SOURCE.json"
    tape=prepared/"CRPT_HELD.npz"
    source=read(source_path)
    proto=prepared/"CRPT_FEEDBACK_TRANSFER.md"
    assert source["protocol"]==sha(proto) and source["tape"]==sha(tape)
    pin=root/"CHECKPOINT_VERIFIED.json"
    certificate=read(pin)
    assert source["tokenizer"]==certificate["files"]["tokenizer.json"]
    assert all(sha(root/"checkpoint"/k)==value for k,value in certificate["files"].items())
    with np.load(tape,allow_pickle=False) as arrays:
        text=torch.as_tensor(arrays["tokens"].astype(np.int64),device="cuda")
        hosts=arrays["hosts"]
    halves=np.asarray([source["records"][h]["half"] for h in hosts])
    assert len(set(hosts))==24 and len(text)==96 and source["targets"]==len(text)*N
    _,assignment,groups=substitutions(hosts,halves)
    assert len(groups)==12 and all(len(group)==2 for group in groups)
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    random=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        mask=torch.as_tensor(rng.random((len(text),N))<.10,device="cuda")
        ids=torch.as_tensor(rng.integers(BLOCKS,size=(len(text),N)),device="cuda")
        random.append((mask,ids))
    ref=read(reference)
    assert ref["code"]==sha(Path(nasa_budgeted_feedback.__file__))
    report=defaultdict(lambda:defaultdict(float))
    for sl in batches(len(text)):
        x=text[sl]
        donor=text[assignment[sl]]
        fields=group_scores(model,x,donor,[(m[sl],i[sl]) for m,i in random])
        target=x[:,-N:]
        wrong=torch.cat((donor[:,:-257],x[:,-257:]),dim=1)
        fields["intact"]=nll(model,native_states(model,x,x.size(1)-1,N),target)
        fields["wrong"]=nll(model,native_states(model,wrong,wrong.size(1)-1,N),target)
        matrix=torch.stack([v.sum(-1) for v in fields.values()],dim=-1).tolist()
        for h,vals in zip(hosts[sl],matrix,strict=True):
            report[h]["n"]+=N
            for name,val in zip(fields,vals,strict=True):
                report[h][name]+=val
    assert sum(row["n"] for row in report.values())==source["targets"]
    write(prepared/"CRPT_FEEDBACK_RESULTS.json",dict(source=sha(source_path),protocol=sha(proto),
           checkpoint=sha(pin),baseline=sha(reference),code=sha(Path(__file__)),
           groups=groups,seeds=list(SEEDS),reports=report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","prepared","reference"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run(a.root,a.prepared,a.reference)
